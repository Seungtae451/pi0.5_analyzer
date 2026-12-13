"""A tiny pi0.5 TrainConfig for the self-test (dummy Gemma, LIBERO-style keys).

Select it in the GUI as  `tests/fake_config.py:CONFIG`  (a .py file instead of a config name).
"""
from openpi.models import pi0_config
from openpi.training import config as _config

CONFIG = _config.TrainConfig(
    name="pi05_fake",
    model=pi0_config.Pi0Config(
        pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=10, max_token_len=48
    ),
    data=_config.LeRobotLiberoDataConfig(
        repo_id="local/pi05_fake",
        base_config=_config.DataConfig(prompt_from_task=True),
    ),
)

# Same, but the config points its assets at gs:// like many openpi configs do (offline test: must not hit the network).
import dataclasses  # noqa: E402

CONFIG_GS_ASSETS = dataclasses.replace(
    CONFIG,
    data=_config.LeRobotLiberoDataConfig(
        repo_id="local/pi05_fake",
        base_config=_config.DataConfig(prompt_from_task=True),
        assets=_config.AssetsConfig(assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets", asset_id="local/pi05_fake"),
    ),
)
