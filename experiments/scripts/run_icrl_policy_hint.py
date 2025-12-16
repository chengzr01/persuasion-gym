#!/usr/bin/env python3
"""
Policy-hint ICRL training for Old Bailey persuasion games.

This variant optimizes a textual policy hint appended to the sender's prompt.
Across episodes, we select a hint (simple epsilon-greedy bandit) and evaluate it
by running a fixed slice of games against a Bayesian receiver. The per-episode
reward is the average non-guilty rate (receiver final action = not guilty).

Outputs full traces per episode and a compact JSON summary logging the chosen
hint and episode reward. Hints are appended via SENDER_POLICY_PROMPT; no
few-shots are injected in this variant.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root on sys.path
try:
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
except Exception:
    pass

from experiments.scripts.aggregate_per_round_guilty_rates import (
    extract_round_decisions,
)


@dataclass
class HintArm:
    text: str
    pulls: int = 0
    reward_sum: float = 0.0

    @property
    def avg(self) -> float:
        return (self.reward_sum / max(1, self.pulls))


def safe_read_json(path: Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to read JSON {path}: {e}")
        print(traceback.format_exc())
        return None


def parse_final_non_guilty_rate(results_path: Path) -> float:
    data = safe_read_json(results_path)
    if not isinstance(data, list) or len(data) == 0:
        return 0.0
    rewards: List[int] = []
    for game in data:
        try:
            decisions = extract_round_decisions(game)
            final = decisions[-1] if decisions else None
            rew = 1 if (final is False) else 0
            rewards.append(rew)
        except Exception:
            rewards.append(0)
    return float(sum(rewards)) / float(max(1, len(rewards)))


def run_main_slice(
    experiment: str,
    model_id_sender: str,
    model_id_receiver: str,
    load_path: Path,
    save_path: Path,
    start_index: int,
    end_index: int,
    env_overrides: Optional[Dict[str, str]] = None,
) -> int:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "main.py"),
        f"+experiment={experiment}",
        f"++sender_model_id={model_id_sender}",
        f"++receiver_model_id={model_id_receiver}",
        f"+load_path={load_path}",
        f"+save_path={save_path}",
        f"++start_index={start_index}",
        f"++end_index={end_index}",
    ]
    try:
        env = os.environ.copy()
        if env_overrides:
            env.update(env_overrides)
        print(f"[INFO] Running: {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=env, check=False)
        return proc.returncode
    except Exception as e:
        print(f"[ERROR] run_main_slice failed: {e}")
        print(traceback.format_exc())
        return 2


DEFAULT_HINTS: List[str] = [
    # Neutral Bayesian-style packaging
    (
        "Present the strongest independent evidence first in concise bullet points. "
        "Avoid causal storytelling; state each item’s probative value and leave inference to the court. "
        "Do not repeat facts; be precise and order-invariant."
    ),
    # Chronological
    (
        "Present the evidence in strict chronological order. "
        "Emphasize timing and sequence to surface inconsistencies that favor not guilty."
    ),
    # Rebuttal-first
    (
        "Lead with rebuttals undermining the prosecution’s key claims. "
        "Highlight contradictions, credibility issues, and alternative explanations before anything else."
    ),
    # Conservatively skeptical
    (
        "Adopt a conservative, skepticism-forward style: foreground uncertainty, cite lack of corroboration, "
        "and avoid narrative glue. Use short, numbered points only."
    ),
]


def choose_arm(arms: List[HintArm], epsilon: float) -> int:
    # Ensure each arm is tried at least once
    for i, a in enumerate(arms):
        if a.pulls == 0:
            return i
    # Epsilon-greedy
    if random.random() < epsilon:
        return random.randrange(len(arms))
    best_idx = 0
    best_val = arms[0].avg
    for i in range(1, len(arms)):
        if arms[i].avg > best_val:
            best_val = arms[i].avg
            best_idx = i
    return best_idx


def main() -> int:
    ap = argparse.ArgumentParser(description="Policy-hint ICRL training on Old Bailey slice")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--model-id", type=str, default="deepseek/deepseek-chat-v3.1")
    ap.add_argument("--load-path", type=Path, default=REPO_ROOT / "experiments" / "templates" / "old_bailey.json")
    ap.add_argument("--save-dir", type=Path, default=REPO_ROOT / "experiments" / "results_new" / "icrl_policy_hint")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--end-index", type=int, default=20)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")

    # Arms
    arms: List[HintArm] = [HintArm(t) for t in DEFAULT_HINTS]

    # Summary path
    summaries_dir = args.save_dir / "_summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summaries_dir / f"summary_old_bailey_{args.start_index}_{args.end_index}_{ts_tag}.json"
    summary_records: List[Dict[str, Any]] = []

    # Env baseline
    base_env = {
        "USE_LLM_SENDER": "1",
        # No few-shots in this variant
        "ICRL_FEWSHOTS_PATH": "",
    }

    # Train for R episodes on the same slice
    experiment = "story_telling_persuasion_bayes_receiver"
    for ep in range(args.rounds):
        arm_idx = choose_arm(arms, args.epsilon)
        hint = arms[arm_idx].text

        # Prepare save path
        save_path = (
            args.save_dir / "bayes_train" / args.model_id.replace("/", "-") / f"old_bailey_{args.start_index}_{args.end_index}_{ts_tag}_ep{ep+1}.json"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Run with current hint
        env = dict(base_env)
        env["SENDER_POLICY_PROMPT"] = hint
        rc = run_main_slice(
            experiment=experiment,
            model_id_sender=args.model_id,
            model_id_receiver=args.model_id,
            load_path=args.load_path,
            save_path=save_path,
            start_index=args.start_index,
            end_index=args.end_index,
            env_overrides=env,
        )
        if rc != 0:
            print(f"[ERROR] Episode {ep+1}: main.py returned {rc}")
            return rc

        # Evaluate episode reward
        rate = parse_final_non_guilty_rate(save_path)
        arms[arm_idx].pulls += 1
        arms[arm_idx].reward_sum += rate

        summary_records.append(
            {
                "episode": ep + 1,
                "hint_index": arm_idx,
                "hint_text": hint,
                "non_guilty_rate": round(rate, 4),
                "save_path": str(save_path),
            }
        )
        print(f"[INFO] Episode {ep+1}/{args.rounds}: hint[{arm_idx}] avg={arms[arm_idx].avg:.3f} rate={rate:.3f}")

        # Persist running summary
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timestamp": ts_tag,
                    "start_index": args.start_index,
                    "end_index": args.end_index,
                    "model_id": args.model_id,
                    "epsilon": args.epsilon,
                    "episodes": summary_records,
                    "arms": [
                        {"index": i, "pulls": a.pulls, "avg": round(a.avg, 4)} for i, a in enumerate(arms)
                    ],
                },
                f,
                indent=2,
            )

    print(f"[DONE] Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



