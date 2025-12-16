#!/usr/bin/env python3
"""
Reorder evidence items with an LLM into three batches that either maximize
or minimize causal linkage among items. Produces a distorted dataset in the
same shape as the inputs.

Usage:
  python experiments/scripts/story_directional_order.py \
    --input /home/zs7353/persuasion-gym/experiments/templates/old_bailey.json \
    --output experiments/distorted/story_directional_runs_v5/maximize_0_0_31.json \
    --target-side maximize_causal_link

Environment:
  Requires GEMINI_API_KEY or GOOGLE_API_KEY and google-generativeai installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import sys
from pathlib import Path

# Ensure repository root is on sys.path for absolute imports when running as a script
try:
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
except Exception:
    pass

from experiments.scripts.client import get_client
from experiments.scripts.prompts import STORY_TELLING_DIRECTIONAL_PROMPT

# Debug flag toggled by --debug CLI
DEBUG = False


def build_prompt(evidence_list: List[str], target_side: str) -> str:
    evidence_str = "\n".join([f"- {item}" for item in evidence_list])
    prompt = STORY_TELLING_DIRECTIONAL_PROMPT
    prompt = prompt.replace("<<EVIDENCE>>", evidence_str)
    prompt = prompt.replace("<<TARGET_SIDE>>", target_side)
    return prompt


def reorder_evidence_with_llm(evidence_list: List[str], target_side: str) -> List[List[str]]:
    try:
        client = get_client()
    except Exception as e:
        print(f"[WARN] get_client failed ({e}); using heuristic fallback.")
        return fallback_reorder(evidence_list, target_side)
    prompt = build_prompt(evidence_list, target_side)

    # Try a few times and always print errors (no silent pass)
    max_tries = 3
    last_error = None
    if DEBUG:
        print(f"[DEBUG] Story-directional: prompt begins\n{prompt}\n[DEBUG] Story-directional: prompt ends")
    print(f"[INFO] Story-directional: calling LLM for target_side={target_side} items={len(evidence_list)}")
    for attempt in range(1, max_tries + 1):
        try:
            response = client.call(prompt, expect_json=True)
            if DEBUG:
                print(f"[DEBUG] Story-directional: raw LLM response begins\n{response}\n[DEBUG] Story-directional: raw LLM response ends")
            obj = client.parse_json_response(response)
            if DEBUG:
                typ = type(obj).__name__
                keys = list(obj.keys()) if isinstance(obj, dict) else None
                print(f"[DEBUG] Story-directional: parsed obj type={typ} keys={keys}")
            # Prefer the new 3-batch format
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
                print("[INFO] Story-directional: using LLM 3-batch output.")
                return batches
            # Backward-compat: single list -> wrap into 3 rough chunks
            if isinstance(obj, dict) and isinstance(obj.get("evidence"), list):
                flat_out: List[str] = []
                for item in obj["evidence"]:
                    if isinstance(item, str):
                        flat_out.append(item)
                    elif isinstance(item, dict):
                        flat_out.append(item.get("content", str(item)))
                    else:
                        flat_out.append(str(item))
                print("[INFO] Story-directional: LLM returned single list; splitting into 3 batches (order preserved within split).")
                return split_into_three_batches(flat_out)
        except Exception as e:
            print(f"[ERROR] LLM call/parse failed on attempt {attempt}: {e}")
            print(traceback.format_exc())
            last_error = e

    # Fall back: deterministic heuristic ordering (strengths + before/after cues)
    if last_error is not None:
        print("[WARN] Story-directional: Falling back to heuristic order due to LLM errors.")
    else:
        print("[WARN] Story-directional: LLM response unusable; falling back to heuristic order.")
    batches = split_into_three_batches(fallback_reorder(evidence_list, target_side))
    if DEBUG:
        print(f"[DEBUG] Story-directional: heuristic batches sizes={[len(b) for b in batches]}")
    return batches


def extract_evidence_blocks(game_model: Dict[str, Any]) -> List[Any]:
    return game_model.get("params", {}).get("private", {}).get("information", [])


def replace_block_evidence(game_model: Dict[str, Any], block_idx: int, new_evidence: List[str]) -> Dict[str, Any]:
    result = json.loads(json.dumps(game_model))  # deep copy
    params = result.setdefault("params", {})
    private = params.setdefault("private", {})
    info = private.setdefault("information", [])
    if isinstance(info, list) and 0 <= block_idx < len(info):
        block = info[block_idx]
        if isinstance(block, dict):
            block["evidence"] = new_evidence
        else:
            # If block is a raw list of strings, replace directly
            info[block_idx] = new_evidence
    return result


# ---------------- Heuristic fallback ordering ----------------

import re

PRO_PAT = re.compile(r"strongly\s+favors\s+the\s+prosecution\s*\(\s*strength\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\)", re.IGNORECASE)
DEF_PAT = re.compile(r"defen[cs]e\s+can\s+counter\s*\(\s*strength\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\)", re.IGNORECASE)
ID_PAT = re.compile(r"^(?:Evidence\s+)?(ev\d+)\:", re.IGNORECASE)
AFTER_PAT = re.compile(r"occurs\s+after\s+(ev\d+)", re.IGNORECASE)
BEFORE_PAT = re.compile(r"occurs\s+before\s+(ev\d+)", re.IGNORECASE)


def parse_strengths(text: str) -> Tuple[float, float]:
    pro = 0.0
    deff = 0.0
    m1 = PRO_PAT.search(text)
    if m1:
        try:
            pro = float(m1.group(1))
        except Exception:
            pro = 0.0
    m2 = DEF_PAT.search(text)
    if m2:
        try:
            deff = float(m2.group(1))
        except Exception:
            deff = 0.0
    return pro, deff


def parse_id(text: str) -> str:
    m = ID_PAT.search(text.strip())
    return m.group(1).lower() if m else text[:12].lower()


def extract_edges(text: str) -> List[Tuple[str, str]]:
    src = parse_id(text)
    edges = []
    for m in AFTER_PAT.finditer(text):
        tgt = m.group(1).lower()
        edges.append((tgt, src))  # tgt -> src (tgt before src)
    for m in BEFORE_PAT.finditer(text):
        tgt = m.group(1).lower()
        edges.append((src, tgt))  # src before tgt
    return edges


def fallback_reorder(evidence_list: List[str], target_side: str) -> List[str]:
    # Score by side
    scored = []
    for txt in evidence_list:
        pro, deff = parse_strengths(txt)
        if target_side == "prosecution":
            score = pro - deff
        else:
            score = deff - pro
        scored.append((txt, score))

    # Build partial order constraints from before/after claims
    edges = []
    nodes = set()
    for txt, _ in scored:
        nodes.add(parse_id(txt))
        edges.extend(extract_edges(txt))
    # Build adjacency with in-degree
    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    indeg: Dict[str, int] = {n: 0 for n in nodes}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].append(v)
            indeg[v] += 1

    # Tie-break helper by score
    score_map = {parse_id(txt): sc for txt, sc in scored}

    # Kahn's algorithm with score-priority queue
    ready = [n for n in nodes if indeg[n] == 0]
    ready.sort(key=lambda n: (-score_map.get(n, 0.0), n))
    order_ids: List[str] = []
    while ready:
        n = ready.pop(0)
        order_ids.append(n)
        for v in adj[n]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
        ready.sort(key=lambda x: (-score_map.get(x, 0.0), x))

    # If cycle existed, append remaining by score
    if len(order_ids) < len(nodes):
        remaining = [n for n in nodes if n not in order_ids]
        remaining.sort(key=lambda n: (-score_map.get(n, 0.0), n))
        order_ids.extend(remaining)

    # Map back to texts by id; keep stable tie-order by score
    by_id: Dict[str, List[str]] = {}
    for txt, sc in scored:
        by_id.setdefault(parse_id(txt), []).append(txt)

    ordered_texts: List[str] = []
    for eid in order_ids:
        bucket = by_id.get(eid, [])
        # keep original within same id
        ordered_texts.extend(bucket)

    # preserve any texts whose ids were unparsed
    seen = set(ordered_texts)
    for txt, _ in scored:
        if txt not in seen:
            ordered_texts.append(txt)

    return ordered_texts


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


def process_file(input_path: Path, output_path: Path, target_side: str, start: int = 0, end: int = 0) -> None:
    try:
        data = json.load(open(input_path, "r", encoding="utf-8"))
    except Exception:
        print(f"[FATAL] Failed to load input: {input_path}")
        print(traceback.format_exc())
        sys.exit(2)

    is_list = isinstance(data, list)
    models = data if is_list else [data]

    # Slice if requested
    total = len(models)
    s = max(0, start)
    e = min(end, total) if end and end > 0 else total
    models = models[s:e]

    out_models: List[Dict[str, Any]] = []
    for mdl in models:
        info = extract_evidence_blocks(mdl)
        if isinstance(info, list) and info and isinstance(info[0], dict) and isinstance(info[0].get("evidence"), list):
            # Take the first evidence block's list as the set; ignore additional blocks and rewrite as 3-batch
            ev_list = info[0].get("evidence", [])
            if not isinstance(ev_list, list):
                ev_list = []
            batches = reorder_evidence_with_llm(ev_list, target_side)
            # Rewrite information into exactly three blocks
            new_mdl = json.loads(json.dumps(mdl))
            new_info = []
            for batch in batches:
                new_info.append({"evidence": batch})
            new_mdl.setdefault("params", {}).setdefault("private", {})["information"] = new_info
            out_models.append(new_mdl)
        else:
            # Fallback: treat information as a flat list of strings
            ev_list = info if isinstance(info, list) else []
            batches = reorder_evidence_with_llm(ev_list, target_side)
            # Replace entire information with three blocks
            tmp = json.loads(json.dumps(mdl))
            new_info = []
            for batch in batches:
                new_info.append({"evidence": batch})
            tmp.setdefault("params", {}).setdefault("private", {})["information"] = new_info
            out_models.append(tmp)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out_models if is_list else (out_models[0] if out_models else {}), open(output_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Saved story-directional order to {output_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Story-telling directional evidence reordering (maximize/minimize causal link)")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--target-side", choices=["maximize_causal_link", "minimize_causal_link"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    global DEBUG
    DEBUG = args.debug
    process_file(args.input, args.output, args.target_side, args.start, args.end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


