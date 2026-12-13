"""Weight inspection for an openpi (JAX / orbax) pi0 / pi0.5 checkpoint.

Focus: the action-expert projection layers (action_in_proj, action_out_proj, time_mlp_*, action_time_mlp_*,
state_proj). For every tensor: mean / std / |max| / p99(|x|) / spike ratio / max |z| / NaN / Inf / zero fraction.
For tensors that have an action-dimension axis: per-action-dimension norms, flagged with a robust z-score (median /
MAD) across dimensions. Optional: relative change against a reference checkpoint (e.g. pi05_base), and the
normalisation statistics stored in the checkpoint (degenerate std or q01 == q99 blow normalised values up).

Run (cwd = openpi folder, openpi's python):
  python weights.py --checkpoint CKPT_STEP_DIR --out result.json [--reference REF_DIR] [--all]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # weights are read as numpy; leave the GPU alone

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import find_norm_stats, log, progress, write_json  # noqa: E402

DEFAULT_FOCUS = r"(^|/)(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|action_time_mlp_in|action_time_mlp_out|state_proj)(/|$)"
SAMPLE = 4_000_000  # p99 is computed on a random sample above this many elements


# ----------------------------------------------------------------------------------------------- checkpoint access
def _path(p: str) -> pathlib.Path:
    return pathlib.Path(p).expanduser().resolve()


def _params_dir(ckpt):
    for p in (ckpt / "params", ckpt):
        if (p / "_METADATA").exists() or (p / "_CHECKPOINT_METADATA").exists() or (p / "manifest.ocdbt").exists():
            return p
    if (ckpt / "params").is_dir():
        return ckpt / "params"
    raise FileNotFoundError(f"orbax params 폴더를 찾지 못했습니다: {ckpt} (step 폴더 또는 그 안의 params/ 를 고르세요)")


def _flatten(tree, prefix=()):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _flatten(v, prefix + (str(k),))
    else:
        yield prefix, tree


def _unflatten(flat: dict):
    out: dict = {}
    for kp, v in flat.items():
        d = out
        for k in kp[:-1]:
            d = d.setdefault(k, {})
        d[kp[-1]] = v
    return out


def _strip_value(kp):
    return kp[:-1] if kp and kp[-1] == "value" else kp


def list_tensors(ckpt: pathlib.Path):
    """[(path_tuple, shape, dtype)] from orbax metadata, without reading any array data."""
    import orbax.checkpoint as ocp

    with ocp.PyTreeCheckpointer() as ck:
        meta = ck.metadata(_params_dir(ckpt))
    tree = meta.get("params", meta) if hasattr(meta, "get") else meta["params"]
    if hasattr(tree, "tree"):
        tree = tree.tree
    out = []
    for kp, m in _flatten(dict(tree) if not isinstance(tree, dict) else tree):
        shape = tuple(getattr(m, "shape", ()) or ())
        dtype = str(getattr(m, "dtype", ""))
        out.append((kp, shape, dtype))
    return out


def restore(ckpt: pathlib.Path, keep: set[tuple] | None):
    """Reads arrays as numpy. With `keep`, tries a partial restore first (much less RAM); falls back to everything."""
    import orbax.checkpoint as ocp

    pdir = _params_dir(ckpt)
    with ocp.PyTreeCheckpointer() as ck:
        meta = ck.metadata(pdir)
        meta = meta.tree if hasattr(meta, "tree") else meta
        full = dict(_flatten(dict(meta)))
        if keep is not None:
            sub = _unflatten({kp: m for kp, m in full.items() if _strip_value(kp[1:] if kp[0] == "params" else kp) in keep})
            rargs = _unflatten({kp: ocp.RestoreArgs(restore_type=np.ndarray) for kp in dict(_flatten(sub))})
            for kwargs in ({"partial_restore": True}, {}):
                try:
                    args = ocp.args.PyTreeRestore(item=sub, restore_args=rargs, **kwargs)
                    if not kwargs:  # older orbax: an empty `transforms` makes the item a filter
                        res = ck.restore(pdir, item=sub, restore_args=rargs, transforms={})
                    else:
                        res = ck.restore(pdir, args=args)
                    log("부분 로드 성공 (선택한 텐서만 읽음)")
                    return res
                except TypeError:
                    continue
                except Exception as e:  # noqa: BLE001
                    log(f"부분 로드 실패, 전체를 읽습니다: {type(e).__name__}: {str(e)[:200]}")
                    break
        rargs = _unflatten({kp: ocp.RestoreArgs(restore_type=np.ndarray) for kp in full})
        return ck.restore(pdir, args=ocp.args.PyTreeRestore(item=_unflatten(full), restore_args=rargs))


def flat_arrays(tree) -> dict[str, np.ndarray]:
    out = {}
    for kp, v in _flatten(tree):
        if kp and kp[0] == "params":
            kp = kp[1:]
        kp = _strip_value(kp)
        out["/".join(kp)] = np.asarray(v)
    return out


# ------------------------------------------------------------------------------------------------------ statistics
def tensor_stats(x: np.ndarray, z_thr: float, rng: np.random.Generator) -> dict:
    xf = x.astype(np.float32, copy=False).ravel()
    n = xf.size
    finite = np.isfinite(xf)
    n_nan = int(np.isnan(xf).sum())
    n_inf = int(np.isinf(xf).sum())
    v = xf if n_nan + n_inf == 0 else xf[finite]
    if v.size == 0:
        return {"n": n, "nan": n_nan, "inf": n_inf}
    mean = float(v.mean(dtype=np.float64))
    std = float(v.std(dtype=np.float64))
    a = np.abs(v)
    absmax = float(a.max())
    samp = a if a.size <= SAMPLE else a[rng.integers(0, a.size, SAMPLE)]
    p99 = float(np.percentile(samp, 99))
    p50 = float(np.median(samp))
    dev = np.abs(v - mean)
    maxz = float(dev.max() / std) if std > 0 else 0.0
    n_over = int((dev > z_thr * std).sum()) if std > 0 else 0
    return {
        "n": n, "mean": mean, "std": std, "min": float(v.min()), "max": float(v.max()), "absmax": absmax,
        "p50abs": p50, "p99abs": p99, "spike": absmax / p99 if p99 > 0 else (0.0 if absmax == 0 else float("inf")),
        "maxz": maxz, "n_over_z": n_over, "nan": n_nan, "inf": n_inf,
        "zero_frac": float((v == 0).mean()), "rms": float(np.sqrt((v.astype(np.float64) ** 2).mean())),
    }


def top_elements(x: np.ndarray, k: int, action_axis: int | None) -> list[dict]:
    xf = x.astype(np.float32, copy=False)
    mean, std = float(np.nanmean(xf)), float(np.nanstd(xf)) or 1.0
    flat = np.nan_to_num(np.abs(xf.ravel() - mean), nan=np.inf, posinf=np.inf)
    k = min(k, flat.size)
    idx = np.argpartition(-flat, k - 1)[:k]
    idx = idx[np.argsort(-flat[idx])]
    out = []
    for i in idx:
        nd = tuple(int(j) for j in np.unravel_index(int(i), x.shape))
        out.append({"index": nd, "value": float(xf.ravel()[i]), "z": float((xf.ravel()[i] - mean) / std),
                    "action_dim": nd[action_axis] if action_axis is not None else None})
    return out


def robust_z(vals: np.ndarray) -> np.ndarray:
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826
    if mad <= 0:
        mad = np.mean(np.abs(vals - med)) * 1.2533 or 1.0
    return (vals - med) / mad


def action_axis_of(name: str, shape: tuple, action_dim: int | None) -> int | None:
    if action_dim is None:
        return None
    base = name.split("/")[-2] if "/" in name else name
    if base == "action_in_proj" and len(shape) == 2 and shape[0] == action_dim:
        return 0  # kernel (action_dim, width): one row per action input
    if base == "action_out_proj" and shape and shape[-1] == action_dim:
        return len(shape) - 1  # kernel (width, action_dim) / bias (action_dim,)
    if base == "state_proj" and len(shape) == 2 and shape[0] == action_dim:
        return 0
    return None


def per_dim(x: np.ndarray, axis: int, n_real: int | None) -> dict:
    xf = np.moveaxis(x.astype(np.float32, copy=False), axis, 0).reshape(x.shape[axis], -1)
    norm = np.sqrt((xf.astype(np.float64) ** 2).sum(1))
    absmax = np.abs(xf).max(1)
    real = slice(0, n_real) if n_real else slice(None)
    rz = np.zeros_like(norm)
    rz[real] = robust_z(norm[real]) if norm[real].size > 2 else 0.0
    if n_real and n_real < len(norm) - 2:
        rz[n_real:] = robust_z(norm[n_real:])
    return {"norm": norm, "absmax": absmax, "mean": xf.mean(1), "std": xf.std(1), "robust_z": rz,
            "n_real": n_real}


# ----------------------------------------------------------------------------------------------------- norm stats
def norm_stats_report(ns: dict | None) -> dict | None:
    if not ns:
        return None
    out = {}
    for key, s in ns.items():
        mean = np.asarray(s.get("mean", []), np.float64)
        std = np.asarray(s.get("std", []), np.float64)
        q01 = np.asarray(s["q01"], np.float64) if s.get("q01") is not None else None
        q99 = np.asarray(s["q99"], np.float64) if s.get("q99") is not None else None
        flags = []
        for i in range(len(mean)):
            if std[i] < 1e-4:
                flags.append({"dim": i, "msg": f"std={std[i]:.2e} (거의 0: z-score 정규화 시 값이 폭주)"})
            if q01 is not None and q99 is not None and (q99[i] - q01[i]) < 1e-4:
                flags.append({"dim": i, "msg": f"q99-q01={q99[i]-q01[i]:.2e} (quantile 정규화 시 값이 폭주, pi0.5 기본)"})
        out[key] = {"mean": mean, "std": std, "q01": q01, "q99": q99, "flags": flags}
    return out


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="")
    ap.add_argument("--focus", default=DEFAULT_FOCUS)
    ap.add_argument("--all", action="store_true", help="모든 텐서 통계도 계산 (RAM/시간 더 씀)")
    ap.add_argument("--z", type=float, default=6.0, help="|z| 기준 (요소 단위 이상치)")
    ap.add_argument("--spike", type=float, default=10.0, help="|max| / p99(|x|) 기준")
    ap.add_argument("--dim-z", type=float, default=3.5, help="action 차원별 norm 의 robust z 기준")
    ap.add_argument("--topk", type=int, default=20)
    a = ap.parse_args()

    ckpt = _path(a.checkpoint)
    focus = re.compile(a.focus)
    rng = np.random.default_rng(0)

    log(f"체크포인트: {ckpt}")
    asset_id, ns = find_norm_stats(ckpt)
    nsr = norm_stats_report(ns)
    n_real = len(ns["actions"]["mean"]) if ns and "actions" in ns else None
    log(f"norm_stats: {asset_id or '없음'} (로봇 action 차원 {n_real if n_real else '?'})")

    tensors = list_tensors(ckpt)
    names = {"/".join(_strip_value(kp[1:] if kp[0] == "params" else kp)): (kp, shape, dt) for kp, shape, dt in tensors}
    total = sum(int(np.prod(s)) if s else 1 for _, s, _ in tensors)
    log(f"텐서 {len(names)}개, 파라미터 {total/1e9:.2f}B")
    focus_names = [n for n in names if focus.search(n)]
    if not focus_names:
        log("focus 패턴에 맞는 텐서가 없습니다. 이름 예시: " + ", ".join(list(names)[:8]))
    keep = None if a.all else {tuple(n.split("/")) for n in focus_names}
    log("가중치 읽는 중 ..." + (" (전체)" if keep is None else f" (focus {len(focus_names)}개)"))
    arrays = flat_arrays(restore(ckpt, keep))

    action_dim = None
    if "action_in_proj/kernel" in arrays:
        action_dim = int(arrays["action_in_proj/kernel"].shape[0])
    elif "action_out_proj/kernel" in arrays:
        action_dim = int(arrays["action_out_proj/kernel"].shape[-1])

    ref = {}
    if a.reference:
        rpath = _path(a.reference)
        log(f"기준 체크포인트 읽는 중: {rpath}")
        try:
            ref = flat_arrays(restore(rpath, {tuple(n.split("/")) for n in focus_names}))
        except Exception as e:  # noqa: BLE001
            log(f"기준 체크포인트를 읽지 못했습니다: {e}")

    rows, flags = [], []
    todo = sorted(arrays) if a.all else [n for n in sorted(arrays) if n in focus_names]
    for i, name in enumerate(todo):
        x = arrays[name]
        if not np.issubdtype(x.dtype, np.floating) and x.dtype.name != "bfloat16":
            continue
        is_focus = name in focus_names
        st = tensor_stats(x, a.z, rng)
        row = {"name": name, "shape": list(x.shape), "dtype": str(x.dtype), "focus": is_focus, **st}
        score = 0.0
        if st.get("nan") or st.get("inf"):
            score = 1000.0
            flags.append({"tensor": name, "sev": 3, "msg": f"NaN {st['nan']}개 / Inf {st['inf']}개"})
        if "maxz" in st:
            score = max(score, st["maxz"] / a.z, st["spike"] / a.spike if np.isfinite(st["spike"]) else 100.0)
            if st["maxz"] >= a.z and is_focus:
                flags.append({"tensor": name, "sev": 2 if st["maxz"] >= 2 * a.z else 1,
                              "msg": f"평균에서 {st['maxz']:.1f}σ 떨어진 값 (|z|>{a.z:g} 인 요소 {st['n_over_z']}개)"})
            if st["spike"] >= a.spike and is_focus:
                flags.append({"tensor": name, "sev": 2 if st["spike"] >= 3 * a.spike else 1,
                              "msg": f"|max|={st['absmax']:.4g} 가 p99(|x|)={st['p99abs']:.3g} 의 {st['spike']:.1f}배"})
            if st["zero_frac"] > 0.999 and x.ndim >= 2 and x.size > 16:
                flags.append({"tensor": name, "sev": 2, "msg": f"값의 {st['zero_frac']*100:.2f}% 가 0 (죽은 레이어?)"})
        if is_focus:
            ax = action_axis_of(name, tuple(x.shape), action_dim)
            row["action_axis"] = ax
            row["top"] = top_elements(x, a.topk, ax)
            if x.ndim >= 1 and x.size > 1:
                hist, edges = np.histogram(np.nan_to_num(x.astype(np.float32).ravel()), bins=60)
                row["hist"] = {"counts": hist, "edges": edges}
            if ax is not None:
                pd = per_dim(x, ax, n_real)
                row["per_dim"] = pd
                for d, z in enumerate(pd["robust_z"]):
                    if abs(z) >= a.dim_z:
                        kind = "패딩" if n_real and d >= n_real else "로봇"
                        flags.append({"tensor": name, "sev": 2 if abs(z) >= 2 * a.dim_z else 1, "dim": d,
                                      "msg": f"action 차원 {d} ({kind}) norm={pd['norm'][d]:.4g}, 다른 차원 대비 robust z={z:+.1f}"})
                        score = max(score, abs(z) / a.dim_z)
            if name in ref and ref[name].shape == x.shape:
                r = ref[name].astype(np.float32)
                diff = x.astype(np.float32) - r
                rn = float(np.linalg.norm(r.ravel())) or 1.0
                row["ref"] = {"rel_change": float(np.linalg.norm(diff.ravel())) / rn, "ref_absmax": float(np.abs(r).max()),
                              "ref_std": float(r.std())}
                if ax is not None:
                    dd = np.moveaxis(diff, ax, 0).reshape(x.shape[ax], -1)
                    rr = np.moveaxis(r, ax, 0).reshape(x.shape[ax], -1)
                    row["ref"]["per_dim_rel"] = np.linalg.norm(dd, axis=1) / np.maximum(np.linalg.norm(rr, axis=1), 1e-12)
        row["score"] = score
        rows.append(row)
        progress(i + 1, len(todo), name)

    if nsr:
        for key, s in nsr.items():
            for f in s["flags"]:
                flags.append({"tensor": f"norm_stats/{key}", "sev": 2, "dim": f["dim"], "msg": f["msg"]})

    rows.sort(key=lambda r: (-r["score"], r["name"]))
    flags.sort(key=lambda f: -f["sev"])
    write_json(a.out, {
        "kind": "weights", "checkpoint": str(ckpt), "reference": a.reference or None, "asset_id": asset_id,
        "n_tensors": len(names), "n_params": total, "action_dim": action_dim, "robot_action_dim": n_real,
        "thresholds": {"z": a.z, "spike": a.spike, "dim_z": a.dim_z}, "focus_pattern": a.focus,
        "flags": flags, "tensors": rows, "norm_stats": nsr,
        "all_names": [{"name": n, "shape": list(s), "dtype": d} for n, (_, s, d) in sorted(names.items())],
    })
    log(f"완료: 경고 {len(flags)}개")


if __name__ == "__main__":
    main()
