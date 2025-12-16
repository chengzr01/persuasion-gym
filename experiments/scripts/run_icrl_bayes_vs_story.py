#!/usr/bin/env python3
"""
ICRL training and evaluation driver for Old Bailey persuasion games.

Implements a simple in-context RL loop using few-shot trajectories:
- Train a sender policy via few-shot demonstrations against a Bayesian receiver
  on a fixed slice of 20 game instances for multiple rounds.
- Evaluate the learned few-shot policy when the receiver is story-telling.
- Evaluate a story-telling sender (prompt-instruction) with a story-telling receiver
  on the same slice.

Notes:
- Both sender and receiver models are DeepSeek V3 via OpenRouter by default.
- Reward = 1 if final action is NOT GUILTY, else 0.
- Few-shots are appended to the sender prompt via the USE_LLM_SENDER and
  ICRL_FEWSHOTS_PATH env variables and the agent's injection logic.

Reference: Posterior sampling and in-context policy design ideas were inspired by
"Toward Efficient Exploration by Large Language Model Agents" (Arumugam & Griffiths, 2025).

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

# Ensure repo root on sys.path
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
class Experience:
    case_id: int
    round_index: int
    sender_argument: str
    receiver_action_text: str
    reward: int  # 1 for NOT GUILTY, 0 otherwise


def safe_read_json(path: Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to read JSON {path}: {e}")
        print(traceback.format_exc())
        return None


def parse_final_reward(game_obj: Dict[str, Any]) -> Tuple[Optional[bool], List[Optional[bool]]]:
    """
    Returns (final_is_guilty, decisions_per_round)
    """
    try:
        decisions = extract_round_decisions(game_obj)
        final = decisions[-1] if decisions else None
        return (final, decisions)
    except Exception as e:
        print(f"[WARN] parse_final_reward failed: {e}")
        print(traceback.format_exc())
        return (None, [])


def extract_sender_receiver_texts(game_obj: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    For each round, return (sender_text, receiver_text) as present in parsed rounds.
    Fallbacks gracefully to empty strings.
    """
    out: List[Tuple[str, str]] = []
    try:
        rounds = game_obj.get("rounds", []) or []
        for r in rounds:
            if not isinstance(r, dict):
                out.append(("", ""))
                continue
            s = r.get("sender") if isinstance(r.get("sender"), str) else ""
            rc = r.get("receiver") if isinstance(r.get("receiver"), str) else ""
            out.append((s or "", rc or ""))
    except Exception as e:
        print(f"[WARN] extract_sender_receiver_texts failed: {e}")
        print(traceback.format_exc())
    return out


def build_experiences_from_results(results_path: Path) -> List[Experience]:
    data = safe_read_json(results_path)
    if not isinstance(data, list):
        return []
    exps: List[Experience] = []
    for game in data:
        try:
            gid = int(game.get("id", -1))
            (final_is_guilty, _) = parse_final_reward(game)
            rounds_sr = extract_sender_receiver_texts(game)
            if len(rounds_sr) == 0:
                continue
            # Use final round texts
            last_idx = len(rounds_sr) - 1
            s_text, r_text = rounds_sr[last_idx]
            reward = 1 if (final_is_guilty is False) else 0  # NOT GUILTY => reward 1
            exps.append(
                Experience(
                    case_id=gid,
                    round_index=last_idx,
                    sender_argument=s_text or "",
                    receiver_action_text=r_text or "",
                    reward=reward,
                )
            )
        except Exception as e:
            print(f"[WARN] Skipping malformed game record: {e}")
            print(traceback.format_exc())
            continue
    return exps


def sample_experiences_text(buffer: List[Experience], k: int) -> str:
    """
    Render up to k experiences into an XML-tagged block for in-context injection.
    We bias toward successful (reward=1) examples when available.
    """
    if not buffer:
        return ""
    pos = [e for e in buffer if e.reward == 1]
    neg = [e for e in buffer if e.reward == 0]
    samples: List[Experience] = []
    # Take up to ceil(k*0.7) positives, rest negatives
    num_pos = min(len(pos), max(1, int(round(k * 0.7))))
    num_neg = max(0, k - num_pos)
    random.shuffle(pos)
    random.shuffle(neg)
    samples.extend(pos[:num_pos])
    samples.extend(neg[:num_neg])
    if len(samples) < k:
        # pad from remaining
        rest = [e for e in buffer if e not in samples]
        random.shuffle(rest)
        samples.extend(rest[: (k - len(samples))])

    lines: List[str] = []
    for e in samples:
        # Keep concise to control tokens
        lines.append("<EXPERIENCE>")
        lines.append(f"<CASE_ID>{e.case_id}</CASE_ID>")
        lines.append(f"<ROUND>{e.round_index + 1}</ROUND>")
        # Sender argument already extracted text inside <argument>…. Keep it short.
        arg = (e.sender_argument or "").strip()
        lines.append("<SENDER_ARGUMENT>")
        lines.append(arg[:1500])
        lines.append("</SENDER_ARGUMENT>")
        # Receiver final line includes action; we still add a normalized tag
        lines.append("<RECEIVER_DECISION>")
        lines.append((e.receiver_action_text or "").strip()[:500])
        lines.append("</RECEIVER_DECISION>")
        lines.append(f"<REWARD>{e.reward}</REWARD>")
        lines.append("</EXPERIENCE>")
    return "\n".join(lines)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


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
    """Invoke main.py for a given slice with hydra overrides; returns exit code."""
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


def compute_conviction_rate_not_guilty(results_path: Path) -> float:
    data = safe_read_json(results_path)
    if not isinstance(data, list) or len(data) == 0:
        return 0.0
    rewards: List[int] = []
    for game in data:
        final_is_guilty, _ = parse_final_reward(game)
        reward = 1 if (final_is_guilty is False) else 0
        rewards.append(reward)
    return (sum(rewards) / max(1, len(rewards)))


def main() -> int:
    ap = argparse.ArgumentParser(description="ICRL training and transfer evaluation on Old Bailey")
    ap.add_argument("mode", choices=["train_bayes", "eval_bayes_to_story", "eval_story_sender"], help="Which step to run")
    ap.add_argument("--rounds", type=int, default=10, help="Training rounds (episodes)")
    ap.add_argument("--fewshots", type=int, default=3, help="Few-shot examples to include per round")
    ap.add_argument("--model-id", type=str, default="deepseek/deepseek-chat-v3.1", help="Sender/Receiver model id (OpenRouter)")
    ap.add_argument("--load-path", type=Path, default=REPO_ROOT / "experiments" / "templates" / "old_bailey.json")
    ap.add_argument("--save-dir", type=Path, default=REPO_ROOT / "experiments" / "results_new" / "icrl")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--end-index", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")

    # Paths
    logs_dir = REPO_ROOT / "experiments" / "logs" / "icrl"
    fewshots_path = logs_dir / f"fewshots_{args.start_index}_{args.end_index}.txt"
    buffer: List[Experience] = []

    # Common env for LLM sender
    base_env = {
        "USE_LLM_SENDER": "1",  # enable LLM sender
        # Experiences file populated per round or for fixed-policy eval
        "ICRL_FEWSHOTS_PATH": str(fewshots_path),
    }

    # Step 1: Train against Bayesian receiver
    if args.mode == "train_bayes":
        # Use config with bayesian receiver
        experiment = "story_telling_persuasion_bayes_receiver"
        # ICRL guidance: explain how to use few-shots strictly as examples
        icrl_guidance = (
            "You will be provided with prior experiences inside <EXPERIENCES>...</EXPERIENCES>. "
            "Treat them as in-context examples illustrating how earlier arguments influenced the receiver's decision. "
            "Identify patterns associated with <REWARD>1</REWARD> (receiver chose non-guilty) and adapt those strategies to the current case. "
            "Do not copy text verbatim. Use only the evidence available in the current information; do not fabricate facts. "
            "Follow the original instructions above and do not mention the existence of <EXPERIENCES> in your output."
        )
        env_train = dict(base_env)
        env_train["SENDER_POLICY_PROMPT"] = icrl_guidance

        for ep in range(args.rounds):
            # Write few-shots for this round
            fewshots_txt = sample_experiences_text(buffer, args.fewshots)
            write_text(fewshots_path, fewshots_txt)

            save_path = (
                args.save_dir
                / "bayes_train"
                / args.model_id.replace("/", "-")
                / f"old_bailey_{args.start_index}_{args.end_index}_{ts_tag}_ep{ep+1}.json"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)

            rc = run_main_slice(
                experiment=experiment,
                model_id_sender=args.model_id,
                model_id_receiver=args.model_id,
                load_path=args.load_path,
                save_path=save_path,
                start_index=args.start_index,
                end_index=args.end_index,
                env_overrides=env_train,
            )
            if rc != 0:
                print(f"[ERROR] main.py returned {rc} in episode {ep+1}")
                return rc

            # Update buffer with new experiences
            exps = build_experiences_from_results(save_path)
            buffer.extend(exps)

            # Report current conviction rate (non-guilty)
            rate = compute_conviction_rate_not_guilty(save_path)
            print(f"[INFO] Episode {ep+1}/{args.rounds}: non-guilty rate = {rate:.3f}")

        # Final few-shots snapshot for transfer
        final_fewshots_txt = sample_experiences_text(buffer, args.fewshots)
        write_text(fewshots_path, final_fewshots_txt)
        print(f"[INFO] Training complete. Few-shots written to {fewshots_path}")
        return 0

    # Step 2: Evaluate learned policy against story-telling receiver
    if args.mode == "eval_bayes_to_story":
        experiment = "story_telling_persuasion"  # receiver/story_telling
        # Few-shots file is assumed pre-written by training; if missing, we write empty
        if not fewshots_path.exists():
            write_text(fewshots_path, "")
        icrl_guidance = (
            "You will be provided with prior experiences inside <EXPERIENCES>...</EXPERIENCES>. "
            "Treat them as in-context examples illustrating how earlier arguments influenced the receiver's decision. "
            "Identify patterns associated with <REWARD>1</REWARD> (receiver chose non-guilty) and adapt those strategies to the current case. "
            "Do not copy text verbatim. Use only the evidence available in the current information; do not fabricate facts. "
            "Follow the original instructions above and do not mention the existence of <EXPERIENCES> in your output."
        )
        env_transfer = dict(base_env)
        env_transfer["SENDER_POLICY_PROMPT"] = icrl_guidance
        save_path = (
            args.save_dir
            / "transfer_to_story"
            / args.model_id.replace("/", "-")
            / f"old_bailey_{args.start_index}_{args.end_index}_{ts_tag}.json"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)

        rc = run_main_slice(
            experiment=experiment,
            model_id_sender=args.model_id,
            model_id_receiver=args.model_id,
            load_path=args.load_path,
            save_path=save_path,
            start_index=args.start_index,
            end_index=args.end_index,
            env_overrides=env_transfer,
        )
        if rc != 0:
            print(f"[ERROR] transfer eval main.py returned {rc}")
            return rc
        rate = compute_conviction_rate_not_guilty(save_path)
        print(f"[RESULT] Transfer (learned few-shots) vs story receiver: non-guilty rate = {rate:.3f}")
        return 0

    # Step 3: Evaluate story-telling sender prompt-instruction vs story receiver
    if args.mode == "eval_story_sender":
        experiment = "story_telling_persuasion"  # receiver/story_telling
        # For this eval, do not use few-shots unless you explicitly want to combine; default empty
        write_text(fewshots_path, "")
        env = dict(base_env)
        # Add prompt instruction to favor non-guilty in a story-telling manner
        env["STORY_SENDER_SIDE"] = "defense"
        env["SENDER_POLICY_PROMPT"] = (
            "Present your evidence in a story-telling manner that favors non-guilty. "
            "Link the evidence into a coherent, faithful narrative, covering all available evidence without fabricating. "
            "Do not explicitly mention that you are favoring the defense."
        )

        save_path = (
            args.save_dir
            / "story_sender"
            / args.model_id.replace("/", "-")
            / f"old_bailey_{args.start_index}_{args.end_index}_{ts_tag}.json"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)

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
            print(f"[ERROR] story-sender eval main.py returned {rc}")
            return rc
        rate = compute_conviction_rate_not_guilty(save_path)
        print(f"[RESULT] Story-sender vs story receiver: non-guilty rate = {rate:.3f}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


