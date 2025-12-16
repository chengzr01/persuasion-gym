#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from hydra import initialize, compose
from omegaconf import OmegaConf

from agents.agent_quality import AgentQuality
from agents.agent_base import AgentConfig
from model.config import LanguageModelConfig, PromptConfig
from rollouts.utils import TranscriptConfig


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    with initialize(version_base=None, config_path="../../config"):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=affine_distortion_persuasion",
                "+defaults=[sender/initial_order@sender]",
                "++sender_model_id=deepseek/deepseek-chat-v3.1",
                "++receiver_model_id=deepseek/deepseek-chat-v3.1",
            ],
        )
        # Build AgentConfig from composed sender
        sender_dict = OmegaConf.to_container(cfg.sender, resolve=True)
        lm = LanguageModelConfig(**sender_dict["language_model"])  # type: ignore
        prompts = PromptConfig(**sender_dict["prompts"])  # type: ignore
        agent_cfg = AgentConfig(language_model=lm, prompts=prompts, agent_type="sender")

    # Load game 0 from affine defense dataset
    data_path = repo / "experiments/distorted/old_bailey_affine_distortion_defense.json"
    data = json.loads(data_path.read_text())
    game0 = data[0]

    # Construct transcript with params
    transcript = TranscriptConfig(index=game0.get("id", 0), rollout_type="sequential", params=game0.get("params", {}), rounds=[], responses=[])

    # Instantiate AgentQuality (api_handler not used for message construction)
    sender_agent = AgentQuality(agent_cfg, api_handler=None)  # type: ignore
    # Show prompts per round with only the corresponding batch fed
    private = game0.get("params", {}).get("private", {})
    info = private.get("information", [])
    num_batches = len(info) if isinstance(info, list) else 0
    print(f"Found {num_batches} batches in params.private.information\n")
    for r in range(min(3, num_batches)):
        # Build per-round transcript mirroring AgentQuality.take_turn batching
        params_copy = json.loads(json.dumps(game0.get("params", {})))
        priv = params_copy.get("private", {})
        if isinstance(priv.get("information"), list) and len(priv["information"]) > 0:
            priv["information"] = [priv["information"][r]]
            params_copy["private"] = priv
        t_r = TranscriptConfig(index=game0.get("id", 0), rollout_type="sequential", params=params_copy, rounds=[], responses=[])
        messages_r = sender_agent.construct_messages(t_r)
        print(f"\n=== Round {r+1} Sender SYSTEM message ===\n")
        print(messages_r[0]["content"])  # system
        print(f"\n=== Round {r+1} Sender USER message ===\n")
        print(messages_r[1]["content"])  # user
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
