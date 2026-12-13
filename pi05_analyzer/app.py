#!/usr/bin/env python3
"""Pi0.5 Analyzer GUI: inspect an openpi (JAX) pi0 / pi0.5 checkpoint.

  * Weight 탭: action projection 레이어(action_in_proj / action_out_proj / time MLP) 통계와 이상치를 먼저 보여 줌
  * Open-loop 탭: 내 LeRobot 데이터셋 프레임으로 정책을 돌려 예측 action 과 기록된 action 비교

Run:   bash scripts/run_gui.sh            -> http://127.0.0.1:7889/
The server binds 127.0.0.1 only, uses the Python standard library only and makes no network requests. Analysis
runs as a subprocess with *your* openpi virtualenv (cwd = your openpi folder), so your own configs and code are used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
WORKERS = Path(__file__).resolve().parent / "workers"
RUNS = ROOT / "runs"
SETTINGS = ROOT / "settings.json"
LOCK = threading.RLock()
PROCS: dict[str, subprocess.Popen] = {}
CONFIG_CACHE: dict[str, dict] = {}
DEFAULT_SETTINGS = {"openpi": "", "python": "", "config": "", "checkpoint": "", "dataset": "", "reference": "", "tokenizer": ""}


# ------------------------------------------------------------------------------------------------------- helpers
def slug(s, fallback="job"):
    s = re.sub(r"[^0-9A-Za-z가-힣._-]+", "_", (s or "").strip()).strip("_")[:48]
    return s or fallback


def safe_child(base: Path, rel: str) -> Path:
    p = (base / rel).resolve()
    if not str(p).startswith(str(base.resolve()) + os.sep):
        raise ValueError("잘못된 경로")
    return p


def expand(p: str) -> Path:
    return Path(os.path.expandvars(str(p or "").strip())).expanduser().resolve()


def load_settings() -> dict:
    try:
        return {**DEFAULT_SETTINGS, **json.loads(SETTINGS.read_text())}
    except (OSError, ValueError):
        return dict(DEFAULT_SETTINGS)


def save_settings(s: dict) -> dict:
    cur = load_settings()
    cur.update({k: str(v) for k, v in s.items() if k in DEFAULT_SETTINGS})
    SETTINGS.write_text(json.dumps(cur, indent=1, ensure_ascii=False))
    return cur


def python_for(settings: dict) -> str:
    if settings.get("python", "").strip():
        return str(expand(settings["python"]))
    op = expand(settings.get("openpi", ""))
    for c in (op / ".venv" / "bin" / "python", op / ".venv" / "Scripts" / "python.exe"):
        if c.exists():
            return str(c)
    raise ValueError("openpi 가상환경 python 을 찾지 못했습니다. openpi 폴더에 .venv 가 있는지 확인하거나 python 경로를 직접 넣으세요.")


def is_ckpt(p: Path) -> bool:
    return (p / "params").is_dir() or (p / "_METADATA").exists() and (p.name == "params")


def is_dataset(p: Path) -> bool:
    return (p / "meta" / "info.json").is_file()


def is_openpi(p: Path) -> bool:
    return (p / "src" / "openpi").is_dir() or (p / "pyproject.toml").is_file() and (p / "scripts" / "serve_policy.py").is_file()


def browse(path: str) -> dict:
    p = expand(path or "~")
    if p.is_file():
        p = p.parent
    while not p.exists() and p != p.parent:
        p = p.parent
    dirs = []
    try:
        entries = sorted(p.iterdir(), key=lambda e: (not e.name.isdigit(), int(e.name) if e.name.isdigit() else 0, e.name.lower()))
    except PermissionError:
        entries = []
    for e in entries:
        if e.name.startswith(".") or not e.is_dir():
            if e.is_file() and e.suffix == ".py":
                dirs.append({"name": e.name, "kind": "py", "file": True})
            elif e.is_file() and e.suffix == ".model":
                dirs.append({"name": e.name, "kind": "tok", "file": True})
            continue
        kind = "ckpt" if is_ckpt(e) else "dataset" if is_dataset(e) else "openpi" if is_openpi(e) else ""
        dirs.append({"name": e.name, "kind": kind})
        if len(dirs) > 600:
            break
    here = "ckpt" if is_ckpt(p) else "dataset" if is_dataset(p) else "openpi" if is_openpi(p) else ""
    return {"path": str(p), "parent": str(p.parent), "kind": here, "entries": dirs}


def checkpoint_info(path: str) -> dict:
    p = expand(path)
    if not p.exists():
        raise ValueError(f"폴더가 없습니다: {p}")
    if p.name == "params" and not (p / "params").exists():
        p = p.parent
    steps = [d.name for d in p.iterdir() if d.is_dir() and d.name.isdigit() and is_ckpt(d)] if p.is_dir() else []
    steps.sort(key=int)
    ns = sorted((p / "assets").glob("**/norm_stats.json")) if (p / "assets").is_dir() else []
    out = {"path": str(p), "is_ckpt": is_ckpt(p), "steps": steps,
           "asset_ids": [str(f.parent.relative_to(p / "assets")) for f in ns]}
    if ns:
        d = json.loads(ns[0].read_text())
        d = d.get("norm_stats", d)
        out["norm_dims"] = {k: len(v.get("mean", [])) for k, v in d.items()}
    return out


def dataset_info(path: str) -> dict:
    p = expand(path)
    info_f = p / "meta" / "info.json"
    if not info_f.is_file():
        raise ValueError(f"LeRobot 데이터셋이 아닙니다 (meta/info.json 없음): {p}")
    info = json.loads(info_f.read_text())
    episodes = []
    ej = p / "meta" / "episodes.jsonl"
    if ej.is_file():
        for line in ej.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                episodes.append({"index": e.get("episode_index"), "length": e.get("length"),
                                 "task": (e.get("tasks") or [""])[0]})
    feats = {k: {"dtype": v.get("dtype"), "shape": v.get("shape")} for k, v in info.get("features", {}).items()}
    return {"path": str(p), "version": info.get("codebase_version"), "fps": info.get("fps"),
            "robot_type": info.get("robot_type"), "total_episodes": info.get("total_episodes"),
            "total_frames": info.get("total_frames"), "features": feats, "episodes": episodes}


def tokenizer_status(path: str) -> dict:
    if path.strip():
        p = expand(path)
        return {"found": p.is_file(), "path": str(p), "picked": True}
    roots = [os.environ.get("OPENPI_DATA_HOME", ""), "~/.cache/openpi"]
    for r in roots:
        if r:
            c = expand(r) / "big_vision" / "paligemma_tokenizer.model"
            if c.is_file():
                return {"found": True, "path": str(c), "picked": False}
    bundled = ROOT / "third_party" / "paligemma" / "paligemma_tokenizer.model"
    if bundled.is_file():
        return {"found": True, "path": str(bundled), "picked": False, "bundled": True}
    return {"found": False, "path": str(expand("~/.cache/openpi/big_vision/paligemma_tokenizer.model")), "picked": False}


def list_configs(settings: dict, refresh=False) -> dict:
    py = python_for(settings)
    op = expand(settings.get("openpi", ""))
    key = f"{py}|{op}"
    if key in CONFIG_CACHE and not refresh:
        return CONFIG_CACHE[key]
    r = subprocess.run([py, str(WORKERS / "info.py")], cwd=str(op) if op.is_dir() else None, capture_output=True,
                       text=True, timeout=300, env=worker_env("cpu"))
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("JSON ")), None)
    if not line:
        raise ValueError("openpi config 목록을 읽지 못했습니다:\n" + (r.stderr or r.stdout)[-1500:])
    CONFIG_CACHE[key] = json.loads(line[5:])
    return CONFIG_CACHE[key]


def worker_env(device: str = "") -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONUNBUFFERED"] = "1"
    if device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    return env


# ---------------------------------------------------------------------------------------------------------- jobs
def job_dir(jid: str) -> Path:
    return safe_child(RUNS, jid)


def job_meta(d: Path) -> dict:
    try:
        m = json.loads((d / "job.json").read_text())
    except (OSError, ValueError):
        return {}
    with LOCK:
        proc = PROCS.get(d.name)
    if proc is not None and proc.poll() is None:
        m["status"] = "running"
    elif m.get("status") == "running":
        rc = proc.returncode if proc is not None else None
        m["status"] = "done" if rc == 0 and (d / "result.json").exists() else ("stopped" if m.get("stopping") else "failed")
        m["ended"] = m.get("ended") or time.time()
        (d / "job.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    return m


def list_jobs() -> list[dict]:
    RUNS.mkdir(exist_ok=True)
    out = []
    for d in sorted(RUNS.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if d.is_dir():
            m = job_meta(d)
            if m:
                out.append({k: m.get(k) for k in ("id", "kind", "name", "status", "created", "ended", "args")})
    return out


def start_job(req: dict) -> str:
    kind = req.get("kind")
    s = save_settings(req.get("settings", {}))
    py = python_for(s)
    op = expand(s["openpi"])
    if not op.is_dir():
        raise ValueError(f"openpi 폴더가 없습니다: {op}")
    ckpt = expand(s["checkpoint"])
    if not ckpt.exists():
        raise ValueError(f"체크포인트가 없습니다: {ckpt}")
    opts = req.get("options", {})
    step = ckpt.name if ckpt.name.isdigit() else ckpt.name
    tag = f"{ckpt.parent.name}_{step}" if ckpt.name.isdigit() else ckpt.name
    jid = time.strftime("%m%d-%H%M%S") + f"_{kind}_{slug(tag)}"
    d = RUNS / jid
    d.mkdir(parents=True)
    out = d / "result.json"
    if kind == "weights":
        cmd = [py, str(WORKERS / "weights.py"), "--checkpoint", str(ckpt), "--out", str(out),
               "--z", str(float(opts.get("z", 6))), "--spike", str(float(opts.get("spike", 10))),
               "--dim-z", str(float(opts.get("dim_z", 3.5)))]
        if s.get("reference", "").strip():
            cmd += ["--reference", str(expand(s["reference"]))]
        if opts.get("all"):
            cmd.append("--all")
        if str(opts.get("focus", "")).strip():
            cmd += ["--focus", str(opts["focus"]).strip()]
        env = worker_env("cpu")
    elif kind == "openloop":
        if not s.get("config", "").strip():
            raise ValueError("openpi config 이름을 고르세요.")
        ds = expand(s["dataset"])
        if not is_dataset(ds):
            raise ValueError(f"LeRobot 데이터셋 폴더가 아닙니다: {ds}")
        cmd = [py, str(WORKERS / "openloop.py"), "--config", s["config"].strip(), "--checkpoint", str(ckpt),
               "--dataset", str(ds), "--out", str(out), "--episodes", str(opts.get("episodes", "0")),
               "--stride", str(int(opts.get("stride") or 0)), "--max-frames", str(int(opts.get("max_frames") or 0)),
               "--seed", str(int(opts.get("seed") or 0))]
        if str(opts.get("repo_id", "")).strip():
            cmd += ["--repo-id", str(opts["repo_id"]).strip()]
        if opts.get("compute_norm_stats"):
            cmd.append("--compute-norm-stats")
        if s.get("tokenizer", "").strip():
            cmd += ["--tokenizer", str(expand(s["tokenizer"]))]
        if str(opts.get("prompt", "")).strip():
            cmd += ["--prompt", str(opts["prompt"]).strip()]
        env = worker_env(opts.get("device", ""))
        if opts.get("mem_fraction"):
            env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(float(opts["mem_fraction"]))
    else:
        raise ValueError("알 수 없는 작업")
    meta = {"id": jid, "kind": kind, "name": tag, "status": "running", "created": time.time(), "cmd": cmd,
            "args": {"settings": s, "options": opts}}
    (d / "job.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    logf = open(d / "log.txt", "w")
    logf.write("$ " + " ".join(cmd) + "\n\n")
    logf.flush()
    proc = subprocess.Popen(cmd, cwd=str(op), stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    with LOCK:
        PROCS[jid] = proc
    return jid


def stop_job(jid: str):
    d = job_dir(jid)
    with LOCK:
        proc = PROCS.get(jid)
    if proc is None or proc.poll() is not None:
        return
    m = json.loads((d / "job.json").read_text())
    m["stopping"] = True
    (d / "job.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))

    def kill():
        for sig, wait in ((signal.SIGINT, 5), (signal.SIGTERM, 5), (signal.SIGKILL, 2)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    threading.Thread(target=kill, daemon=True).start()


def job_detail(jid: str, with_result: bool) -> dict:
    d = job_dir(jid)
    m = job_meta(d)
    log = (d / "log.txt").read_text(errors="replace") if (d / "log.txt").exists() else ""
    prog = None
    for line in reversed(log.splitlines()):
        if line.startswith("PROGRESS "):
            parts = line.split(" ", 3)
            prog = {"done": int(parts[1]), "total": int(parts[2]), "label": parts[3] if len(parts) > 3 else ""}
            break
    lines = [ln for ln in log.splitlines() if not ln.startswith("PROGRESS ")]
    out = {"job": {k: v for k, v in m.items() if k != "cmd"}, "cmd": " ".join(m.get("cmd", [])),
           "log": "\n".join(lines[-300:]), "progress": prog}
    rf = d / "result.json"
    if with_result and rf.exists():
        out["result"] = json.loads(rf.read_text())
    out["has_result"] = rf.exists()
    out["result_mtime"] = rf.stat().st_mtime if rf.exists() else None
    return out


def delete_job(jid: str):
    d = job_dir(jid)
    with LOCK:
        proc = PROCS.get(jid)
    if proc is not None and proc.poll() is None:
        raise ValueError("실행 중인 작업은 먼저 멈추세요.")
    shutil.rmtree(d)


# ----------------------------------------------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body: bytes, ctype: str, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, data, status=200):
        self.send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def host_ok(self):
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send((Path(__file__).parent / "page.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self.reply({"settings": load_settings(), "jobs": list_jobs(), "root": str(ROOT)})
            elif url.path == "/api/job":
                self.reply(job_detail(q["id"], q.get("result") == "1"))
            else:
                self.reply({"error": "Not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply({"error": "Forbidden"}, 403)  # forces a CORS preflight for cross-site posts
        path = urlparse(self.path).path
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/api/settings":
                return self.reply({"settings": save_settings(req)})
            if path == "/api/browse":
                return self.reply(browse(req.get("path", "")))
            if path == "/api/checkpoint":
                return self.reply(checkpoint_info(req.get("path", "")))
            if path == "/api/dataset":
                return self.reply(dataset_info(req.get("path", "")))
            if path == "/api/tokenizer":
                return self.reply(tokenizer_status(req.get("path", "")))
            if path == "/api/configs":
                s = save_settings(req.get("settings", {}))
                return self.reply(list_configs(s, bool(req.get("refresh"))))
            if path == "/api/run":
                jid = start_job(req)
                return self.reply({"id": jid, "jobs": list_jobs()})
            if path == "/api/stop":
                stop_job(req["id"])
                return self.reply({"ok": True})
            if path == "/api/delete":
                delete_job(req["id"])
                return self.reply({"jobs": list_jobs()})
            self.reply({"error": "Not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            self.reply({"error": f"{exc}" if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"}, 400)


def selftest():
    """Checks the server pieces that need no openpi install."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "ds" / "meta").mkdir(parents=True)
        (t / "ds" / "meta" / "info.json").write_text(json.dumps({"fps": 10, "total_episodes": 1, "features": {}}))
        (t / "ds" / "meta" / "episodes.jsonl").write_text('{"episode_index":0,"length":5,"tasks":["t"]}\n')
        (t / "ck" / "1000" / "params").mkdir(parents=True)
        (t / "ck" / "1000" / "assets" / "x").mkdir(parents=True)
        (t / "ck" / "1000" / "assets" / "x" / "norm_stats.json").write_text('{"norm_stats":{"actions":{"mean":[0,0]}}}')
        assert dataset_info(str(t / "ds"))["episodes"][0]["length"] == 5
        assert checkpoint_info(str(t / "ck"))["steps"] == ["1000"]
        assert checkpoint_info(str(t / "ck" / "1000"))["norm_dims"] == {"actions": 2}
        kinds = {e["name"]: e["kind"] for e in browse(str(t))["entries"]}
        assert kinds == {"ck": "", "ds": "dataset"}, kinds
        assert browse(str(t / "ck"))["entries"][0]["kind"] == "ckpt"
        try:
            safe_child(RUNS, "../x")
            raise AssertionError("safe_child")
        except ValueError:
            pass
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7889)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    RUNS.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Pi0.5 Analyzer: {url}   (원격 서버라면: ssh -L {a.port}:127.0.0.1:{a.port} <서버>)", flush=True)
    if not a.no_browser and (os.environ.get("DISPLAY") or sys.platform == "darwin"):
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
