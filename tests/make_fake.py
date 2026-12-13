"""Builds a tiny fake pi0.5 checkpoint + LeRobot dataset for testing the analyzer without a GPU.

Run with the openpi venv:  <openpi>/.venv/bin/python tests/make_fake.py OUT_DIR
Creates OUT_DIR/checkpoint/{params,assets/local/pi05_fake/norm_stats.json} and OUT_DIR/dataset (LeRobot v2.1).
Planted anomalies (the analyzer must find them):
  * action_out_proj/kernel column 3 scaled x40, one element of action_in_proj/kernel set to 25
  * norm_stats actions dim 5 has q01 == q99 (degenerate normalisation)
"""
import pathlib
import shutil
import sys

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fake_config  # noqa: E402
from openpi.shared import normalize  # noqa: E402

out = pathlib.Path(sys.argv[1]).resolve()
shutil.rmtree(out, ignore_errors=True)
cfg = fake_config.CONFIG

model = cfg.model.create(jax.random.key(0))
params = nnx.state(model).to_pure_dict()
params = jax.tree.map(lambda x: np.array(x, dtype=np.float32), params)
params["action_out_proj"]["kernel"][:, 3] *= 40.0
params["action_in_proj"]["kernel"][2, 17] = 25.0
with ocp.PyTreeCheckpointer() as ck:
    ck.save(out / "checkpoint" / "params", {"params": params})

rng = np.random.default_rng(0)
mean = rng.normal(size=7).astype(np.float32)
std = np.abs(rng.normal(size=7)).astype(np.float32) + 0.1
q01, q99 = mean - 2 * std, mean + 2 * std
q01[5] = q99[5] = 0.3
smean = rng.normal(size=8).astype(np.float32)
sstd = np.ones(8, np.float32)
normalize.save(
    out / "checkpoint" / "assets" / "local" / "pi05_fake",
    {
        "actions": normalize.NormStats(mean=mean, std=std, q01=q01, q99=q99),
        "state": normalize.NormStats(mean=smean, std=sstd, q01=smean - 2, q99=smean + 2),
    },
)

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ds = LeRobotDataset.create(
    repo_id="local/pi05_fake",
    root=out / "dataset",
    robot_type="panda",
    fps=10,
    features={
        "image": {"dtype": "image", "shape": (64, 64, 3), "names": ["height", "width", "channel"]},
        "wrist_image": {"dtype": "image", "shape": (64, 64, 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
    },
    image_writer_threads=2,
)
for ep, n in enumerate((40, 30)):
    t = np.arange(n) / 10.0
    for i in range(n):
        img = np.full((64, 64, 3), (i * 6) % 255, np.uint8)
        act = np.array([np.sin(t[i] + k) for k in range(7)], np.float32)
        ds.add_frame({"image": img, "wrist_image": img[::-1], "state": np.r_[act, 0.0].astype(np.float32),
                      "actions": act, "task": f"fake task {ep}"})
    ds.save_episode()
print("ok", out)
