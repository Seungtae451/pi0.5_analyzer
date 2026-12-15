"""Shared helpers for the workers. Workers run inside the user's own openpi virtualenv (cwd = openpi folder)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import sys
import time


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def progress(done: int, total: int, label: str = "") -> None:
    # The GUI parses lines that start with "PROGRESS".
    print(f"PROGRESS {done} {total} {label}", flush=True)


def load_train_config(spec: str):
    """`pi05_my_robot` -> openpi's registered config; `path/to/file.py:VAR` -> a TrainConfig defined in a file."""
    spec = spec.strip()
    if ".py:" in spec or spec.endswith(".py"):
        path, _, var = spec.partition(":")
        p = pathlib.Path(path).expanduser().resolve()
        mod_spec = importlib.util.spec_from_file_location(f"_pi05_cfg_{abs(hash(p))}", p)
        mod = importlib.util.module_from_spec(mod_spec)
        sys.path.insert(0, str(p.parent))
        mod_spec.loader.exec_module(mod)
        return getattr(mod, var or "CONFIG")
    from openpi.training import config as _config

    return _config.get_config(spec)


def find_norm_stats(checkpoint: pathlib.Path) -> tuple[str | None, dict | None]:
    """Returns (asset_id, {"actions": {...}, "state": {...}}) from <ckpt>/assets/**/norm_stats.json."""
    try:
        hits = sorted((checkpoint / "assets").glob("**/norm_stats.json"))
    except Exception:  # noqa: BLE001  (remote path without listing rights)
        hits = []
    if not hits:
        return None, None
    f = hits[0]
    data = json.loads(f.read_text())
    return str(f.parent.relative_to(checkpoint / "assets")), data.get("norm_stats", data)


def clean(o):
    """JSON-safe: NaN/Inf -> strings, numpy -> python."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if np is not None and isinstance(o, np.ndarray):
        return clean(o.tolist())
    if np is not None and isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return "NaN" if math.isnan(o) else ("Inf" if o > 0 else "-Inf")
    return o


def write_json(path: str | os.PathLike, obj) -> None:
    p = pathlib.Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(obj), ensure_ascii=False))
    tmp.replace(p)


TOKENIZER_URL = "gs://big_vision/paligemma_tokenizer.model"
# Copy shipped with this repository (Gemma Terms of Use, see third_party/paligemma/NOTICE).
BUNDLED_TOKENIZER = pathlib.Path(__file__).resolve().parents[2] / "third_party" / "paligemma" / "paligemma_tokenizer.model"


def find_tokenizer(extra_roots=()) -> pathlib.Path | None:
    """Looks for paligemma_tokenizer.model where openpi caches it, and near the given folders."""
    roots = [os.environ.get("OPENPI_DATA_HOME", ""), "~/.cache/openpi", *extra_roots, str(BUNDLED_TOKENIZER.parent)]
    for r in roots:
        if not r:
            continue
        base = pathlib.Path(r).expanduser()
        for cand in (base / "big_vision" / "paligemma_tokenizer.model", base / "paligemma_tokenizer.model"):
            if cand.is_file():
                return cand.resolve()
    return None


def install_offline_guard(tokenizer: str = "", search_roots=()) -> None:
    """Makes openpi work without internet (company network that blocks storage.googleapis.com).

    openpi's `download.maybe_download` fetches gs:// files when they are not in its cache (~/.cache/openpi or
    $OPENPI_DATA_HOME). Here:
      * the PaliGemma tokenizer comes from the file the user picked, or from the cache / nearby folders;
      * norm stats that a config would fetch from gs://openpi-assets are skipped (the policy uses the norm stats
        stored in the checkpoint anyway);
      * any other missing gs:// file stops with a clear message instead of a network error.
    """
    from openpi.shared import download

    orig = download.maybe_download
    tok = pathlib.Path(tokenizer).expanduser().resolve() if tokenizer else find_tokenizer(search_roots)

    def cached(url: str) -> pathlib.Path | None:
        from urllib.parse import urlparse

        u = urlparse(url)
        p = download.get_cache_dir() / u.netloc / u.path.strip("/")
        return p if p.exists() else None

    def guarded(url, *args, **kwargs):
        url_s = str(url)
        if not url_s.startswith(("gs://", "s3://", "http://", "https://")):
            return orig(url, *args, **kwargs)
        if url_s == TOKENIZER_URL:
            if tok is not None and tok.is_file():
                return tok
            hit = cached(url_s)
            if hit is not None:
                return hit
            raise SystemExit(
                "OFFLINE: PaliGemma 토크나이저 파일(paligemma_tokenizer.model)이 없습니다. 이 서버는 인터넷(storage.googleapis.com)에 "
                f"못 나가므로, 분석기 폴더에서 git pull 로 {BUNDLED_TOKENIZER} 를 받거나, 학습한 PC 의 "
                "~/.cache/openpi/big_vision/paligemma_tokenizer.model 을 복사해 GUI 의 '토크나이저 파일' 칸에서 고르세요.")
        hit = cached(url_s)
        if hit is not None:
            return hit
        if "/assets/" in url_s or url_s.rstrip("/").endswith("/assets"):
            log(f"(참고) config 가 가리키는 {url_s} 는 받지 않습니다. norm stats 는 체크포인트 안에서 찾습니다.")
            raise FileNotFoundError(url_s)
        raise SystemExit(f"OFFLINE: openpi 가 {url_s} 를 내려받으려 했지만 이 서버는 인터넷에 나갈 수 없습니다. "
                         f"다른 PC 에서 받아 {download.get_cache_dir()} 아래 같은 경로에 두세요.")

    download.maybe_download = guarded
    log(f"오프라인 모드: 토크나이저 = {tok if tok else '(openpi 캐시에서 찾음)' if cached(TOKENIZER_URL) else '없음'}")
