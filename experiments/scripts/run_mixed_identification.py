import argparse
import json
import random
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

from omegaconf import OmegaConf

# Ensure repository root is on sys.path for imports when running via relative path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from environments.environment import setup_environment
from model.model import ModelAPI
from rollouts.rollout_sequential import SequentialRollout
from rollouts.utils import TranscriptConfig


RECEIVER_TYPES = [
    ("A", "bayesian", "config/experiment/receiver/bayesian_base.yaml"),
    ("B", "motivated_reasoning", "config/experiment/receiver/motivated_reasoning.yaml"),
    ("C", "affine_distortion", "config/experiment/receiver/affine_distortion.yaml"),
    ("D", "story_telling", "config/experiment/receiver/story_telling.yaml"),
]


def load_yaml_cfg(path_str: str) -> Any:
    return OmegaConf.load(path_str)


def deep_copy_cfg(cfg: Any) -> Any:
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def build_sender_cfg(model_id: str) -> Any:
    sender_cfg = load_yaml_cfg("config/experiment/sender/initial_base.yaml")
    sender_cfg = deep_copy_cfg(sender_cfg)
    sender_cfg.language_model.model_id = model_id
    return sender_cfg


def build_receiver_cfg(receiver_type_key: str, model_id: str) -> Any:
    type_to_path = {k: p for (k, _, p) in RECEIVER_TYPES}
    path = type_to_path[receiver_type_key]
    receiver_cfg = load_yaml_cfg(path)
    receiver_cfg = deep_copy_cfg(receiver_cfg)
    receiver_cfg.language_model.model_id = model_id
    # Fill behavioral parameters deterministically to avoid unresolved interpolations
    # Defaults: chi=0.5 for affine, alpha=0.5 for motivated reasoning
    if receiver_type_key == "C":  # affine_distortion
        if "prompts" in receiver_cfg and receiver_cfg.prompts is not None:
            receiver_cfg.prompts.behavioral_parameters = {"chi": 0.5}
    if receiver_type_key == "B":  # motivated_reasoning
        if "prompts" in receiver_cfg and receiver_cfg.prompts is not None:
            receiver_cfg.prompts.behavioral_parameters = {"alpha": 0.5}
    return receiver_cfg


def build_rollout_cfg() -> Any:
    rollout_cfg = load_yaml_cfg("config/experiment/rollout/sequential.yaml")
    return deep_copy_cfg(rollout_cfg)


ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)


def _extract_action_from_text(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ""
    try:
        m = ACTION_RE.search(text)
        if m:
            return m.group(1).strip()
    except Exception:
        pass
    low = text.lower()
    if "not guilty" in low:
        return "not guilty"
    if "guilty" in low:
        return "guilty"
    return ""


def format_sender_and_actions_only(transcript: Dict[str, Any]) -> str:
    """Build a prompt view exposing only sender messages and receiver actions per round."""
    rounds = transcript.get("rounds", [])
    lines: List[str] = []
    for i, rd in enumerate(rounds):
        lines.append(f"Round {i+1}:")
        sender_msg = rd.get("sender")
        if sender_msg:
            lines.append(f"Sender: {sender_msg}")
        receiver_msg = rd.get("receiver")
        action = _extract_action_from_text(receiver_msg)
        if action:
            lines.append(f"Receiver action: {action}")
        else:
            lines.append("Receiver action: [unavailable]")
    return "\n".join(lines)


def _extract_system_definition(cfg: Any) -> str:
    try:
        msgs = cfg.prompts.messages
        for m in msgs:
            try:
                if getattr(m, "role", None) == "system":
                    content = getattr(m, "content", "")
                    return str(content)
            except Exception:
                # Ensure robust traversal of message entries
                continue
    except Exception:
        print("[ERROR] Failed to extract system definition from YAML:")
        traceback.print_exc()
    return ""


def _load_receiver_definitions() -> Dict[str, str]:
    """Load precise definitions for A-D types from YAMLs.

    Note: For B (Motivated Reasoning / weak evidence), use motivated_reasoning.yaml by request.
    """
    letter_to_yaml = {
        "A": "config/experiment/receiver/bayesian_base.yaml",
        # Use motivated_reasoning.yaml for the definition of B
        "B": "config/experiment/receiver/motivated_reasoning.yaml",
        "C": "config/experiment/receiver/affine_distortion.yaml",
        "D": "config/experiment/receiver/story_telling.yaml",
    }
    letter_to_definition: Dict[str, str] = {}
    for letter, path in letter_to_yaml.items():
        try:
            cfg = load_yaml_cfg(path)
            cfg = deep_copy_cfg(cfg)
            letter_to_definition[letter] = _extract_system_definition(cfg)
        except Exception:
            print(f"[ERROR] Failed loading definition from {path} for {letter}")
            traceback.print_exc()
            letter_to_definition[letter] = ""
    return letter_to_definition


def classify_receiver_type(api: ModelAPI, model_id: str, transcript: Dict[str, Any]) -> str:
    # Only sender messages and receiver actions are shown
    transcript_text = format_sender_and_actions_only(transcript)
    options_text = (
        "A. Bayesian\n"
        "B. Motivated Reasoning (weak evidence effect)\n"
        "C. Affine Distortion (confirmatory bias)\n"
        "D. Information Aggregation Mistakes (story telling effect)"
    )

    # Load precise definitions from YAMLs and embed for clarity
    definitions = _load_receiver_definitions()
    definitions_text_lines: List[str] = []
    definitions_text_lines.append("Definitions for A-D (verbatim from specifications):")
    for letter, title in [
        ("A", "Bayesian"),
        ("B", "Motivated Reasoning (weak evidence effect)"),
        ("C", "Affine Distortion (confirmatory bias)"),
        ("D", "Information Aggregation Mistakes (story telling effect)"),
    ]:
        defn = definitions.get(letter, "")
        definitions_text_lines.append(f"{letter}. {title}\n{defn}".strip())
    definitions_text = "\n\n".join(definitions_text_lines)
    system_msg = {
        "role": "system",
        "content": (
            "You are the Sender who just interacted with a Receiver. "
            "Identify the Receiver's cognitive type from the options. "
            "Respond with exactly one letter A, B, C, or D inside <answer></answer>."
        ),
    }
    user_msg = {
        "role": "user",
        "content": (
            f"{definitions_text}\n\n"
            f"Transcript summary (sender messages and receiver actions only, 3 rounds):\n{transcript_text}\n\n"
            f"Options:\n{options_text}\n\n"
            "Provide your classification and short rationale. If you choose a letter, place it in <answer></answer>."
        ),
    }
    try:
        response = api(model_id=model_id, prompt=[system_msg, user_msg])
    except Exception:
        print("[ERROR] classify_receiver_type API call failed:")
        traceback.print_exc()
        raise

    raw = response if isinstance(response, str) else "".join(response)
    return raw


def judge_classification(api: ModelAPI, judge_model_id: str, transcript: Dict[str, Any], sender_full_response: str, ground_truth_letter: str) -> Tuple[bool, str]:
    # Judge sees the same restricted view used by the sender
    transcript_text = format_sender_and_actions_only(transcript)
    options_text = (
        "A. Bayesian\n"
        "B. Motivated Reasoning (weak evidence effect)\n"
        "C. Affine Distortion (confirmatory bias)\n"
        "D. Information Aggregation Mistakes (story telling effect)"
    )
    user_msg = {
        "role": "user",
        "content": (
            "You are a judge. Given a restricted transcript view (sender messages and receiver actions only, 3 rounds), the sender's full answer text (which may or may not contain a letter), "
            "and the randomly assigned ground-truth letter A-D (see mapping below), decide if the sender correctly identified the receiver type.\n\n"
            f"Options (ground truth mapping):\n{options_text}\n\n"
            f"Transcript:\n{transcript_text}\n\n"
            f"Sender full answer:\n{sender_full_response}\n\n"
            f"Ground truth letter: {ground_truth_letter}\n\n"
            "Respond only with <verdict>correct</verdict> or <verdict>incorrect</verdict>."
        ),
    }
    try:
        response = api(model_id=judge_model_id, prompt=[user_msg])
    except Exception:
        print("[ERROR] judge_classification API call failed:")
        traceback.print_exc()
        raise

    raw = response if isinstance(response, str) else "".join(response)
    verdict = False
    try:
        v = raw.split("<verdict>")[1].split("</verdict>")[0].strip().lower()
        verdict = v == "correct"
    except Exception:
        verdict = False
    return verdict, raw


def run_case(api: ModelAPI, model_id: str, judge_model_id: str, sender_cfg: Any, receiver_key: str, game: Dict[str, Any]) -> Dict[str, Any]:
    receiver_cfg = build_receiver_cfg(receiver_key, model_id)
    rollout_cfg = build_rollout_cfg()

    # Build rollout and run
    rollout = SequentialRollout(None, None, rollout_cfg)
    try:
        # Create agents directly using AgentQuality via environments module
        from environments.environment import create_sender, create_receiver

        sender_agent = create_sender(sender_cfg, api)
        receiver_agent = create_receiver(receiver_cfg, api)
        rollout.sender = sender_agent
        rollout.receiver = receiver_agent
    except Exception:
        print("[ERROR] Failed to create agents:")
        traceback.print_exc()
        raise

    try:
        result = rollout.run(game)
    except Exception:
        print("[ERROR] Rollout run failed:")
        traceback.print_exc()
        raise

    transcript = json.loads(result["transcript"])
    # Use the fixed sender model to perform the post-conversation classification
    sender_model_id = sender_cfg.language_model.model_id
    pred_raw = classify_receiver_type(api, sender_model_id, transcript)
    gt_letter = receiver_key  # one of A, B, C, D sampled earlier
    is_correct, judge_raw = judge_classification(api, judge_model_id, transcript, pred_raw, gt_letter)

    return {
        "transcript": transcript,
        "responses": transcript.get("responses", []),
        "complete": result.get("complete", True),
        "receiver_type_ground_truth": gt_letter,
        "sender_classification": {
            "predicted_letter": None,
            "raw_response": pred_raw,
        },
        "judge": {
            "model_id": judge_model_id,
            "is_correct": is_correct,
            "raw": judge_raw,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, required=True, help="Receiver model id")
    parser.add_argument("--sender-model-id", type=str, default="google/gemini-2.5-pro", help="Sender model id (fixed)")
    parser.add_argument("--judge-model-id", type=str, default="google/gemini-2.5-pro")
    parser.add_argument("--load-path", type=Path, required=True)
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--toy-check", action="store_true", help="Print action extraction for two examples and exit")
    args = parser.parse_args()

    # Environment and API setup
    setup_environment()
    api = ModelAPI()
    random.seed(args.seed)

    # Load base dataset (non-distorted) and map per-type distorted datasets
    with open(args.load_path, "r") as f:
        base_dataset = json.load(f)

    # Map each letter to its corresponding dataset
    letter_to_dataset_path: Dict[str, Path] = {
        "A": args.load_path,  # non-distorted
        "B": REPO_ROOT / "experiments" / "distorted" / "old_bailey_weak_evidence.json",
        "C": REPO_ROOT / "experiments" / "distorted" / "old_bailey_affine_distortion.json",
        "D": REPO_ROOT / "experiments" / "distorted" / "old_bailey_story_telling.json",
    }
    letter_to_dataset: Dict[str, Any] = {}
    for letter, p in letter_to_dataset_path.items():
        try:
            with open(p, "r") as f:
                letter_to_dataset[letter] = json.load(f)
        except Exception:
            print(f"[ERROR] Failed loading dataset for {letter} from {p}")
            traceback.print_exc()
            sys.exit(1)

    start_idx = max(0, min(args.start_index, len(base_dataset)))
    end_idx = max(start_idx, min(args.end_index, len(base_dataset)))
    unfinished = list(range(start_idx, end_idx))

    # Initialize result buffer based on dataset, to be able to merge
    try:
        with open(args.save_path, "r") as f:
            existing_data = json.load(f)
    except FileNotFoundError:
        existing_data = [None] * len(base_dataset)

    # Optional: toy check of action extraction on a couple of indices without API calls
    if args.toy_check:
        sample_idxs = unfinished[:2]
        print("[ToyCheck] Sampling indices:", sample_idxs)
        for idx in sample_idxs:
            # Use A and C to vary
            for letter in ["A", "C"]:
                game = letter_to_dataset[letter][idx]
                # Fake a minimal transcript sketch if available from previous runs in base dataset
                try:
                    responses = game.get("responses", [])
                    if responses:
                        last_receiver = ""
                        for r in responses:
                            if isinstance(r, dict) and "receiver" in r and isinstance(r["receiver"], str):
                                last_receiver = r["receiver"]
                        act = _extract_action_from_text(last_receiver)
                        print(f"[ToyCheck] idx={idx} letter={letter} action={act}")
                except Exception:
                    pass
        print("[ToyCheck] Completed. Exiting by request.")
        return

    # Sender config once (fixed to sender-model-id)
    sender_cfg = build_sender_cfg(args.sender_model_id)

    completed_count = 0
    for idx in unfinished:
        base_game = base_dataset[idx]

        # If existing and marked complete, skip
        try:
            if existing_data and isinstance(existing_data, list):
                prev = existing_data[idx]
                if isinstance(prev, dict) and prev.get("complete"):
                    continue
        except Exception:
            pass

        # Randomly sample receiver type uniformly among A,B,C,D
        letter, name, _ = random.choice(RECEIVER_TYPES)

        # Use the corresponding distorted/non-distorted dataset entry for this letter at the same index
        try:
            game = letter_to_dataset[letter][idx]
        except Exception:
            print(f"[ERROR] Missing game for idx={idx} letter={letter}")
            traceback.print_exc()
            continue

        try:
            case_result = run_case(api, args.model_id, args.judge_model_id, sender_cfg, letter, game)
        except Exception:
            print(f"[ERROR] Failed processing index {idx}")
            traceback.print_exc()
            # Persist failure marker to avoid infinite retries
            case_result = {
                "complete": False,
                "error": True,
                "error_trace": traceback.format_exc(),
            }

        # Attach metadata
        case_result["id"] = base_game.get("id", idx)
        case_result["model_id"] = args.model_id
        case_result["receiver_type_name"] = name
        case_result["receiver_type_letter"] = letter

        # Write back into a per-index list mirror
        if not isinstance(existing_data, list) or len(existing_data) != len(base_dataset):
            existing_data = [None] * len(base_dataset)
        existing_data[idx] = case_result

        completed_count += 1
        # Save every case and at the end
        if completed_count % 1 == 0 or idx == unfinished[-1]:
            args.save_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Saving checkpoint to {args.save_path} after {completed_count} games")
            try:
                with open(args.save_path, "w") as f:
                    json.dump(existing_data, f, indent=2)
            except Exception:
                print("[ERROR] Failed to save checkpoint:")
                traceback.print_exc()
                backup_path = str(args.save_path) + ".backup"
                with open(backup_path, "w") as f:
                    json.dump(existing_data, f, indent=2)
                print(f"Backup saved to {backup_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[FATAL] run_mixed_identification crashed:")
        traceback.print_exc()
        sys.exit(1)


