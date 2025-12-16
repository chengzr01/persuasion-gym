#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf
from hydra import initialize, compose


def main() -> int:
    with initialize(version_base=None, config_path="config"):
        # Compose with overrides similar to launch scripts
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=affine_distortion_persuasion",
                "+defaults=[sender/initial_order@sender]",
                "++sender_model_id=deepseek/deepseek-chat-v3.1",
                "++receiver_model_id=deepseek/deepseek-chat-v3.1",
            ],
        )
        sender_cfg = OmegaConf.to_container(cfg.sender, resolve=True)
        print(json.dumps(sender_cfg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


