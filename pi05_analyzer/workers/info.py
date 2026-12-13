"""Prints JSON facts about the user's openpi install: registered TrainConfig names (+ model / repo_id / horizon)."""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main():
    from openpi.training import config as _config

    out = []
    for name, c in getattr(_config, "_CONFIGS_DICT", {}).items():
        m = c.model
        repo = getattr(c.data, "repo_id", None)
        out.append({"name": name, "model": type(m).__name__, "pi05": bool(getattr(m, "pi05", False)),
                    "action_horizon": getattr(m, "action_horizon", None), "action_dim": getattr(m, "action_dim", None),
                    "repo_id": repo if isinstance(repo, str) else None})
    print("JSON " + json.dumps({"python": sys.executable, "configs": out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
