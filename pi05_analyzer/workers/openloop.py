"""Open-loop test: run a trained openpi policy on frames of a LeRobot dataset and compare to the recorded actions.

The policy is built exactly like openpi's serve_policy (policy_config.create_trained_policy: norm stats from the
checkpoint, the config's data + model transforms). Dataset frames go through the config's repack transform (as in
training), the recorded action chunk is taken out, and the policy predicts a chunk from the observation alone.
Predicted and recorded actions are both in the dataset's action space (the policy's output transforms undo
normalisation / delta actions), so they are compared directly.

Run (cwd = openpi folder, openpi's python):
  python openloop.py --config pi05_xxx --checkpoint CKPT_STEP_DIR --dataset LEROBOT_DIR --episodes 0,3-5 --out r.json
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import install_offline_guard, load_train_config, log, progress, write_json  # noqa: E402


def parse_episodes(spec: str, total: int) -> list[int]:
    out: list[int] = []
    for part in (spec or "0").replace(" ", "").split(","):
        if not part:
            continue
        if part == "all":
            return list(range(total))
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [e for e in dict.fromkeys(out) if 0 <= e < total]


def lerobot_classes():
    try:  # lerobot pinned by openpi (v2.1 datasets)
        from lerobot.common.datasets import lerobot_dataset as m
    except ImportError:  # newer lerobot
        from lerobot.datasets import lerobot_dataset as m
    return m.LeRobotDataset, m.LeRobotDatasetMetadata


def to_numpy(tree):
    if isinstance(tree, dict):
        return {k: to_numpy(v) for k, v in tree.items()}
    if hasattr(tree, "detach"):
        return tree.detach().cpu().numpy()
    return tree


def resolve_norm_stats(cfg, data_config, ckpt: pathlib.Path, ds, meta, a):
    """Norm stats used in training, in the order openpi itself would find them, plus fallbacks.

    1. <ckpt>/assets/<asset_id>/norm_stats.json   (what openpi's serve_policy uses; saved by training)
    2. the only norm_stats.json anywhere under <ckpt>/assets/   (asset_id in the config differs from training)
    3. the config's own assets (openpi/assets/<config>/<asset_id>, written by scripts/compute_norm_stats.py)
    4. --compute-norm-stats: computed here from the dataset, with the config's repack + data transforms
    """
    from openpi.shared import normalize

    asset_id = data_config.asset_id
    tried = []
    if asset_id:
        p = ckpt / "assets" / asset_id
        tried.append(str(p / "norm_stats.json"))
        if (p / "norm_stats.json").is_file():
            log(f"norm stats: 체크포인트 {p}/norm_stats.json")
            return normalize.load(p), f"checkpoint:{asset_id}"
    found = sorted((ckpt / "assets").glob("**/norm_stats.json")) if (ckpt / "assets").is_dir() else []
    if len(found) == 1:
        rel = found[0].parent.relative_to(ckpt / "assets")
        log(f"norm stats: 체크포인트 assets/{rel} 사용 (config 의 asset_id '{asset_id}' 와 이름이 다름)")
        return normalize.load(found[0].parent), f"checkpoint:{rel}"
    if len(found) > 1:
        names = ", ".join(str(f.parent.relative_to(ckpt / "assets")) for f in found)
        raise SystemExit(f"NORMSTATS: 체크포인트 assets/ 에 norm stats 가 여러 개({names})인데 config 의 asset_id '{asset_id}' 와 "
                         "맞는 것이 없습니다. config 를 확인하세요.")
    if data_config.norm_stats:
        src = pathlib.Path(cfg.assets_dirs) / (asset_id or "")
        log(f"norm stats: 체크포인트에 없어서 openpi assets 폴더의 것을 씁니다 ({src})")
        return data_config.norm_stats, f"openpi-assets:{src}"
    tried.append(str(pathlib.Path(cfg.assets_dirs) / (asset_id or "?") / "norm_stats.json"))
    if not a.compute_norm_stats:
        raise SystemExit("NORMSTATS: norm stats 를 찾지 못했습니다. 찾아본 곳: " + " , ".join(tried) +
                         " . 학습한 PC 의 체크포인트 assets/ 폴더를 같이 복사했는지 확인하거나, "
                         "'norm stats 없으면 데이터셋으로 계산' 을 켜고 다시 돌리세요.")
    return compute_norm_stats(data_config, ds, meta, a), "computed-from-dataset"


def compute_norm_stats(data_config, ds, meta, a):
    """Same as openpi scripts/compute_norm_stats.py (repack + data input transforms, RunningStats on state/actions),
    on up to --norm-stats-frames evenly spaced frames of the selected dataset."""
    from openpi import transforms as _transforms
    from openpi.shared import normalize

    tf = _transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])
    prompt_tf = _transforms.PromptFromLeRobotTask(meta.tasks) if data_config.prompt_from_task else None
    n = len(ds)
    idx = np.unique(np.linspace(0, n - 1, min(n, a.norm_stats_frames)).astype(int))
    log(f"norm stats 계산 중: {len(idx)} / {n} 프레임 (학습 때 값과 조금 다를 수 있음)")
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    buf = {k: [] for k in stats}
    for i, j in enumerate(idx):
        item = to_numpy(ds[int(j)])
        if prompt_tf is not None:
            item = prompt_tf(item)
        item = tf(item)
        for k in stats:
            buf[k].append(np.asarray(item[k], np.float32))
        if len(buf["state"]) >= 256 or i == len(idx) - 1:
            for k in stats:
                stats[k].update(np.stack(buf[k]))
                buf[k] = []
        if i % 200 == 0:
            progress(i, len(idx), "norm stats")
    ns = {k: s.get_statistics() for k, s in stats.items()}
    out = pathlib.Path(a.out).parent / "norm_stats"
    normalize.save(out, ns)
    log(f"계산한 norm stats 저장: {out}/norm_stats.json")
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True, help="LeRobot 데이터셋 폴더 (meta/info.json 이 있는 곳)")
    ap.add_argument("--repo-id", default="", help="비우면 config 의 repo_id")
    ap.add_argument("--episodes", default="0")
    ap.add_argument("--stride", type=int, default=0, help="몇 프레임마다 추론할지 (0 = action_horizon 의 절반)")
    ap.add_argument("--max-frames", type=int, default=0, help="에피소드당 최대 추론 횟수 (0 = 제한 없음)")
    ap.add_argument("--prompt", default="", help="비우면 데이터셋 task 문장 (config 가 prompt_from_task 일 때)")
    ap.add_argument("--seed", type=int, default=0, help="flow matching 초기 noise seed (프레임마다 같은 seed)")
    ap.add_argument("--tokenizer", default="", help="paligemma_tokenizer.model 경로 (비우면 openpi 캐시에서 찾음)")
    ap.add_argument("--compute-norm-stats", action="store_true",
                    help="체크포인트/openpi assets 어디에도 norm stats 가 없으면 이 데이터셋으로 계산해서 씀")
    ap.add_argument("--norm-stats-frames", type=int, default=20000, help="norm stats 계산에 쓸 최대 프레임 수")
    ap.add_argument("--online", action="store_true", help="openpi 가 인터넷에서 파일을 받도록 둠")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from openpi.policies import policy_config
    from openpi import transforms as _transforms

    ckpt = pathlib.Path(a.checkpoint).expanduser().resolve()
    if not a.online:
        install_offline_guard(a.tokenizer, [str(ckpt), str(ckpt.parent), str(ckpt.parent.parent), str(pathlib.Path.cwd())])
    cfg = load_train_config(a.config)
    root = pathlib.Path(a.dataset).expanduser().resolve()
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    repo_id = a.repo_id or data_config.repo_id or root.name
    H = int(cfg.model.action_horizon)
    model_adim = int(cfg.model.action_dim)
    stride = a.stride or max(1, H // 2)
    keys = list(data_config.action_sequence_keys)
    log(f"config={cfg.name}  model={type(cfg.model).__name__} pi05={getattr(cfg.model, 'pi05', '?')}  H={H}  stride={stride}")
    log(f"repo_id={repo_id}  dataset={root}  action keys={keys}")

    LeRobotDataset, LeRobotDatasetMetadata = lerobot_classes()
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    fps = meta.fps
    episodes = parse_episodes(a.episodes, meta.total_episodes)
    if not episodes:
        raise SystemExit(f"에피소드 번호가 범위를 벗어났습니다 (총 {meta.total_episodes}개)")

    # One dataset for all episodes: lerobot's `episodes=[...]` filter mis-indexes episodes > 0 in some versions.
    ds = LeRobotDataset(repo_id, root=root, delta_timestamps={k: [t / fps for t in range(H)] for k in keys})

    norm_stats, ns_source = resolve_norm_stats(cfg, data_config, ckpt, ds, meta, a)

    log("정책 로드 중 (처음 추론에서 JIT 컴파일로 1~2분 걸릴 수 있음) ...")
    t0 = time.time()
    policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=norm_stats)
    log(f"정책 로드 {time.time()-t0:.1f}s")

    repack = _transforms.compose(data_config.repack_transforms.inputs)
    prompt_tf = _transforms.PromptFromLeRobotTask(meta.tasks) if data_config.prompt_from_task else None

    results = []
    total_inf = 0
    def ep_len(ep):
        try:
            return int(meta.episodes[ep]["length"])
        except Exception:  # noqa: BLE001  (lerobot v3 metadata layout)
            return 0
    n_steps = sum(min(len(range(0, ep_len(ep), stride)), a.max_frames or 10**9) for ep in episodes) or len(episodes)
    done = 0
    raw_key = keys[0]
    col = ds.hf_dataset.with_format("numpy")

    def ep_range(ep):
        if getattr(ds, "episode_data_index", None) is not None:
            return int(ds.episode_data_index["from"][ep]), int(ds.episode_data_index["to"][ep])
        e = ds.meta.episodes[ep]  # lerobot v3
        return int(e["dataset_from_index"]), int(e["dataset_to_index"])

    for ep in episodes:
        start, stop = ep_range(ep)
        N = stop - start
        gt_full = np.asarray(col[start:stop][raw_key], np.float32)
        if gt_full.ndim == 1:
            gt_full = gt_full[:, None]
        frames = list(range(0, N, stride))
        if a.max_frames:
            frames = frames[: a.max_frames]
        log(f"에피소드 {ep}: {N} 프레임, 추론 {len(frames)}회")
        preds, gts, pads, times, prompt = [], [], [], [], None
        for t in frames:
            item = to_numpy(ds[start + t])
            pad_mask = None
            for k in keys:
                if f"{k}_is_pad" in item:
                    pad_mask = np.asarray(item[f"{k}_is_pad"], bool)
            if prompt_tf is not None:
                item = prompt_tf(item)
            item = repack(item)
            gt = np.asarray(item.pop("actions"), np.float32)
            if a.prompt:
                item["prompt"] = a.prompt
            prompt = item.get("prompt", prompt)
            if isinstance(prompt, bytes):
                prompt = prompt.decode()
            noise = np.random.default_rng(a.seed).standard_normal((H, model_adim)).astype(np.float32)
            t1 = time.time()
            out = policy.infer(item, noise=noise)
            times.append((time.time() - t1) * 1000)
            pred = np.asarray(out["actions"], np.float32)
            preds.append(pred)
            gts.append(gt)
            pads.append(pad_mask if pad_mask is not None else np.zeros(len(gt), bool))
            done += 1
            total_inf += 1
            progress(done, n_steps, f"ep{ep} t={t}")

        D = min(preds[0].shape[-1], gts[0].shape[-1], gt_full.shape[-1])
        P = np.stack([p[:, :D] for p in preds])  # (F, H, D)
        G = np.stack([g[:, :D] for g in gts])
        M = ~np.stack(pads)[:, : P.shape[1]]  # valid steps
        err = P - G
        w = M[..., None].astype(np.float64)
        cnt = np.maximum(w.sum((0, 1)), 1)
        mae = (np.abs(err) * w).sum((0, 1)) / cnt
        mse = ((err**2) * w).sum((0, 1)) / cnt
        first_mae = np.abs(err[:, 0]).mean(0)
        h_cnt = np.maximum(M.sum(0), 1)
        mae_by_h = (np.abs(err).mean(-1) * M).sum(0) / h_cnt
        frame_mae = (np.abs(err).mean(-1) * M).sum(1) / np.maximum(M.sum(1), 1)
        gt_range = gt_full[:, :D].max(0) - gt_full[:, :D].min(0)
        # Stitched trajectory: the first `stride` predicted steps of each chunk (what a robot replanning every
        # `stride` steps would execute, if it followed the recorded states).
        stitched = np.full((N, D), np.nan, np.float32)
        for fi, t in enumerate(frames):
            k = min(stride, P.shape[1], N - t)
            stitched[t : t + k] = P[fi, :k]
        results.append({
            "episode": ep, "length": N, "frames": frames, "prompt": prompt, "dims": D,
            "pred_dims": int(preds[0].shape[-1]), "gt_dims": int(gts[0].shape[-1]),
            "gt": gt_full[:, :D], "stitched": stitched, "pred_chunks": P, "gt_chunks": G,
            "mae": mae, "mse": mse, "first_mae": first_mae, "nmae": mae / np.maximum(gt_range, 1e-8),
            "mae_by_h": mae_by_h, "frame_mae": frame_mae, "infer_ms": times,
        })
        write_json(a.out, {"kind": "openloop", "config": cfg.name, "checkpoint": str(ckpt), "dataset": str(root),
                           "repo_id": repo_id, "fps": fps, "norm_stats_source": ns_source, "action_horizon": H, "stride": stride, "seed": a.seed,
                           "episodes": results, "partial": ep != episodes[-1]})
    log(f"완료: 추론 {total_inf}회, 평균 {np.mean([np.mean(r['infer_ms'][1:] or r['infer_ms']) for r in results]):.0f} ms")


if __name__ == "__main__":
    main()
