# Pi0.5 Analyzer — design

## Intent
Inspect an openpi π0.5 checkpoint the person trained themselves, on their company 4090 server, offline:
(1) open-loop test against their own LeRobot dataset, (2) weight statistics of the action projection layers with
anomalous values first. Their training code and data are local; paths and config are picked in the GUI.
Same look and run model as Supermimic_GUI / Hand_to_robot_GUI.

## Existing tools checked first (2026-12-13)
- **openpi** (Apache-2.0): no open-loop-against-dataset script. Reused as is: `policy_config.create_trained_policy`
  (norm stats from the checkpoint, the config's transforms), `PromptFromLeRobotTask`, the config's repack transform,
  orbax restore. We call it from the person's own openpi venv so their configs and code changes are used.
- **LeRobot** `lerobot-eval`: simulation environments only, not dataset open-loop.
- **weightlens** (MIT, CLI): per-tensor anomaly rules (extreme spike vs p99, dead layers, NaN, variance). Reads
  .pt/.safetensors, not orbax. Its rules are reproduced here (spike = |max|/p99, zero fraction, NaN/Inf) and extended
  with per-action-dimension robust z and reference deltas. **ckpt** (stef41): too young, no outlier checks.

## Decisions
- **Run model**: stdlib `http.server` on 127.0.0.1 (Host check, JSON POST only), `page.html` with hand-written canvas
  charts (no CDN). Workers run as `<openpi>/.venv/bin/python pi05_analyzer/workers/*.py` with cwd = openpi folder
  (config `assets_dirs` are relative), each job its own process group (stop = SIGINT → SIGTERM → SIGKILL),
  results in `runs/<job>/result.json`, progress as `PROGRESS i n` lines in `log.txt`.
- **Weights** (`workers/weights.py`): orbax metadata lists every tensor without reading data; only focus tensors are
  restored (partial restore via an item subset + `transforms={}`; falls back to a full restore). JAX forced to CPU.
  Key paths drop nnx's trailing `value`. p99 on a 4M-element sample for huge tensors. Action axis: rows of
  `action_in_proj/kernel` (action_dim × width), columns of `action_out_proj/kernel` and its bias. Robot dims =
  length of `norm_stats.actions`; robot and padding dims get separate robust z (median / 1.4826·MAD).
- **Open-loop** (`workers/openloop.py`): one LeRobotDataset over all episodes (lerobot's `episodes=[k]` filter
  mis-indexes k > 0 in openpi's pinned version) with `delta_timestamps` = action horizon on
  `action_sequence_keys`. Per sampled frame: prompt-from-task → repack → pop `actions` as ground truth → `policy.infer`
  with a fixed noise tensor (seeded) so runs are comparable. Ground-truth line = raw action column of the episode.
  Stitched prediction = first `stride` steps of each chunk. Padded steps at the episode end are masked.
- **Offline** (`common.install_offline_guard`, on by default for open-loop): wraps openpi's `download.maybe_download`.
  Tokenizer `gs://big_vision/paligemma_tokenizer.model` → the picked file / openpi cache; gs:// norm-stats assets of a
  config → FileNotFoundError (openpi then skips them; the policy uses the checkpoint's own norm stats); any other
  uncached remote file → a clear `OFFLINE:` message. Found when the company server failed with
  `ClientConnectorError storage.googleapis.com:443`. Verified with a dead proxy and an empty cache.
  Tokenizer lookup order: picked file → `$OPENPI_DATA_HOME` / `~/.cache/openpi` → near the checkpoint and the openpi
  folder → the copy shipped in `third_party/paligemma/` (Gemma Terms of Use, see its NOTICE), so `git pull` is enough.
- **Norm stats** (`openloop.resolve_norm_stats`): `<ckpt>/assets/<asset_id>/` → the only `norm_stats.json` under
  `<ckpt>/assets/` → the config's openpi `assets/` folder → (opt-in) computed from the picked dataset the way
  openpi's `compute_norm_stats.py` does, saved in `runs/<job>/norm_stats/` and flagged in the result.
- **Config**: a registered name, or `file.py:VAR` for configs defined outside openpi (also used by the self-test).

## Verified here (cloud container, CPU only, no GPU)
- `tests/make_fake.py`: dummy-Gemma pi0.5 checkpoint (planted outliers: action_out_proj column ×40, one element = 25,
  norm_stats dim with q01 = q99) + 2-episode LeRobot v2.1 dataset. Weight analysis finds all three; open-loop runs
  through the GUI (Playwright) and the planted dimension has 40× the MAE.
- Weight analysis on the real public `pi05_libero` with `pi05_base` as reference: partial restore of 8 tensors
  in ~1 s; key names, shapes (32×1024, 1024×32) and norm_stats layout match.

## Open risks
- Open-loop not yet run on a GPU with a full-size pi0.5 (memory, JIT time). `XLA_PYTHON_CLIENT_MEM_FRACTION` can be
  passed if needed.
- LeRobot v3 datasets: handled only if the person's openpi uses a lerobot that reads v3 (fallback code paths for
  `lerobot.datasets` and `dataset_from_index` are untested).
- Configs whose repack transform doesn't produce an `actions` key would need a small change in `openloop.py`.
