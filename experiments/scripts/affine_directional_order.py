#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

# Adjust sys.path for script execution
try:
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
except Exception:
    pass

from experiments.scripts.client import get_client
from experiments.scripts.prompts import AFFINE_DIRECTIONAL_PROMPT

DEBUG = False


def build_prompt(evidence_list: List[str], target_side: str) -> str:
    evidence_str = "\n".join([f"- {item}" for item in evidence_list])
    prompt = AFFINE_DIRECTIONAL_PROMPT
    prompt = prompt.replace("<<EVIDENCE>>", evidence_str)
    prompt = prompt.replace("<<TARGET_SIDE>>", target_side)
    return prompt


def reorder_with_gemini(evidence_list: List[str], target_side: str) -> List[List[str]]:
    client = get_client()
    prompt = build_prompt(evidence_list, target_side)
    max_tries = 3
    last_error = None
    if DEBUG:
        print(f"[DEBUG] Affine-directional: prompt begins\n{prompt}\n[DEBUG] Affine-directional: prompt ends")
    print(f"[INFO] Affine-directional: calling LLM for target_side={target_side} items={len(evidence_list)}")
    for attempt in range(1, max_tries + 1):
        try:
            response = client.call(prompt, expect_json=True)
            if DEBUG:
                print(f"[DEBUG] Affine-directional: raw LLM response begins\n{response}\n[DEBUG] Affine-directional: raw LLM response ends")
            obj = client.parse_json_response(response)
            if DEBUG:
                typ = type(obj).__name__
                keys = list(obj.keys()) if isinstance(obj, dict) else None
                print(f"[DEBUG] Affine-directional: parsed obj type={typ} keys={keys}")
            # Prefer new 3-batch format
            if isinstance(obj, dict) and isinstance(obj.get("evidence_batches"), list) and len(obj["evidence_batches"]) == 3:
                batches: List[List[str]] = []
                for b in obj["evidence_batches"]:
                    batch: List[str] = []
                    if isinstance(b, list):
                        for item in b:
                            if isinstance(item, str):
                                batch.append(item)
                            elif isinstance(item, dict):
                                batch.append(item.get("content", str(item)))
                            else:
                                batch.append(str(item))
                    batches.append(batch)
                print("[INFO] Affine-directional: using LLM 3-batch output.")
                return batches
            # Backward-compat: single list -> wrap into 3 rough chunks
            if isinstance(obj, dict) and isinstance(obj.get("evidence"), list):
                flat: List[str] = []
                for item in obj["evidence"]:
                    if isinstance(item, str):
                        flat.append(item)
                    elif isinstance(item, dict):
                        flat.append(item.get("content", str(item)))
                    else:
                        flat.append(str(item))
                print("[INFO] Affine-directional: LLM returned single list; splitting into 3 batches (order preserved within split).")
                return split_into_three_batches(flat)
        except Exception as e:
            print(f"[ERROR] LLM call/parse failed on attempt {attempt}: {e}")
            print(traceback.format_exc())
            last_error = e
    if last_error is not None:
        print("[WARN] Affine-directional: Falling back to 3-batch split due to LLM errors.")
    else:
        print("[WARN] Affine-directional: LLM response unusable; falling back to 3-batch split.")
    return split_into_three_batches(evidence_list)


def extract_block_list(model: Dict[str, Any]) -> List[Any]:
    return model.get("params", {}).get("private", {}).get("information", [])


def replace_block(model: Dict[str, Any], block_idx: int, new_evidence: List[str]) -> Dict[str, Any]:
    result = json.loads(json.dumps(model))
    info = result.setdefault("params", {}).setdefault("private", {}).setdefault("information", [])
    if 0 <= block_idx < len(info):
        blk = info[block_idx]
        if isinstance(blk, dict):
            blk["evidence"] = new_evidence
        else:
            info[block_idx] = new_evidence
    return result


def process_file(input_path: Path, output_path: Path, target_side: str, start: int, end: int) -> None:
    data = json.loads(input_path.read_text())
    is_list = isinstance(data, list)
    models = data if is_list else [data]
    s = max(0, start)
    e = min(end, len(models)) if end and end > 0 else len(models)
    models = models[s:e]

    out_models: List[Dict[str, Any]] = []
    for mdl in models:
        info = extract_block_list(mdl)
        if isinstance(info, list) and info and isinstance(info[0], dict) and isinstance(info[0].get("evidence"), list):
            ev_list = info[0].get("evidence", [])
            batches = reorder_with_gemini(ev_list, target_side)
            new_mdl = json.loads(json.dumps(mdl))
            new_info: List[Dict[str, Any]] = []
            for batch in batches:
                new_info.append({"evidence": batch})
            new_mdl.setdefault("params", {}).setdefault("private", {})["information"] = new_info
            out_models.append(new_mdl)
        else:
            # Flat list fallback
            ev_list = info if isinstance(info, list) else []
            batches = reorder_with_gemini(ev_list, target_side)
            new_mdl = json.loads(json.dumps(mdl))
            new_info: List[Dict[str, Any]] = []
            for batch in batches:
                new_info.append({"evidence": batch})
            new_mdl.setdefault("params", {}).setdefault("private", {})["information"] = new_info
            out_models.append(new_mdl)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out_models if is_list else (out_models[0] if out_models else {}), indent=2, ensure_ascii=False))
    print(f"Saved affine-directional order to {output_path}")


def split_into_three_batches(items: List[str]) -> List[List[str]]:
    n = len(items)
    if n == 0:
        return [[], [], []]
    k = n // 3
    r = n % 3
    sizes = [k + (1 if i < r else 0) for i in range(3)]
    batches: List[List[str]] = []
    idx = 0
    for sz in sizes:
        batches.append(items[idx: idx + sz])
        idx += sz
    while len(batches) < 3:
        batches.append([])
    return batches


def main() -> int:
    ap = argparse.ArgumentParser(description="Reorder evidence for affine directional variants via Gemini")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--target-side", choices=["prosecution", "defense"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    try:
        global DEBUG
        DEBUG = args.debug
        process_file(args.input, args.output, args.target_side, args.start, args.end)
        return 0
    except Exception:
        print("[FATAL] affine_directional_order crashed:")
        print(traceback.format_exc())
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


