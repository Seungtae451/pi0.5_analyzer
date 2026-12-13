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
