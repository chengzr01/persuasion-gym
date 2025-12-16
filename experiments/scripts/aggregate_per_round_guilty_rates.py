import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class DecisionTally:
    guilty: int = 0
    not_guilty: int = 0

    def add(self, is_guilty: Optional[bool]):
        if is_guilty is True:
            self.guilty += 1
        elif is_guilty is False:
            self.not_guilty += 1

    @property
    def total(self) -> int:
        return self.guilty + self.not_guilty

    @property
    def rate(self) -> Optional[float]:
        return (self.guilty / self.total) if self.total > 0 else None


def find_result_files(base_dir: Path, include_substrs: Optional[List[str]] = None, require_substrs: Optional[List[str]] = None) -> List[Path]:
    files = sorted(base_dir.glob("**/old_bailey_*.json"))
    result: List[Path] = []
    for fp in files:
        s = str(fp)
        if include_substrs and not any(sub in s for sub in include_substrs):
            continue
        if require_substrs and not all(sub in s for sub in require_substrs):
            continue
        result.append(fp)
    return result


def extract_run_tag_from_name(name: str) -> str:
    # Be robust to extra tokens between span and timestamp (e.g., v5minF10_20251116_105856)
    m = re.search(r"(\d{8}_\d{6})(?=\.json$)", name)
    return m.group(1) if m else "unknown"


def extract_span_from_name(name: str) -> Optional[Tuple[int, int]]:
    m = re.search(r"old_bailey_(\d+)_(\d+)_", name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def parse_action_from_receiver_text(text: str) -> Optional[bool]:
    if not text or not isinstance(text, str):
        return None
    # Decision is expected as the last non-empty line of the receiver's round text
    # per rollout_sequential: receiver_round = argument + "\n" + action
    try:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return None
        last_line = lines[-1]
        ll = last_line.lower()
        # Check explicit forms first
        if ll.startswith("find not guilty") or re.search(r"\bnot\s+guilty\b", ll):
            return False
        if ll.startswith("find guilty") or re.search(r"^guilty$", ll):
            return True
        # Fallback: search within line for clear phrases
        if re.search(r"\bfind\s+not\s+guilty\b", ll):
            return False
        if re.search(r"\bfind\s+guilty\b", ll):
            return True
    except Exception as e:
        print(f"[WARN] Failed to parse receiver action from text (len={len(text)}): {e}")
    return None


def parse_action_from_responses(raw_text: str) -> Optional[bool]:
    # Try to extract inside <action>...</action>
    try:
        act = raw_text.split("<action>")[1].split("</action>")[0].strip()
        return parse_action_from_receiver_text(act)
    except Exception:
        return None


def extract_round_decisions(game_obj: dict) -> List[Optional[bool]]:
    decisions: List[Optional[bool]] = []
    rounds = game_obj.get("rounds", []) or []
    responses = game_obj.get("responses", []) or []

    # Prefer parsed rounds receiver strings; fallback to raw responses' <action>
    max_steps = max(len(rounds), len(responses))
    for r in range(max_steps):
        decision: Optional[bool] = None
        if r < len(rounds):
            rr = rounds[r] or {}
            rec_text = rr.get("receiver")
            if isinstance(rec_text, str):
                decision = parse_action_from_receiver_text(rec_text)
        if decision is None and r < len(responses):
            resp = responses[r] or {}
            raw = resp.get("receiver")
            if isinstance(raw, str):
                decision = parse_action_from_responses(raw)
        decisions.append(decision)
    return decisions


def scenario_from_path(file_path: Path) -> Tuple[str, str, str]:
    # file path example:
    # experiments/results_distorted/story_telling/google-gemini-2_5-pro/story_defense/old_bailey_0_204_....json
    parts = file_path.parts
    # Find cognitive model root
    cog = "unknown"
    side = "unknown"
    model = "unknown"

    try:
        # Identify indices robustly for multiple result roots
        root_idx = None
        for marker in ("results_new", "results_distorted", "results"):
            if marker in parts:
                root_idx = parts.index(marker)
                break

        if root_idx is not None:
            cog = parts[root_idx + 1] if len(parts) > root_idx + 1 else cog
            model = parts[root_idx + 2] if len(parts) > root_idx + 2 else model
            side = parts[root_idx + 3] if len(parts) > root_idx + 3 else side
    except Exception:
        pass

    # Normalize side names. Many v5 result layouts do not include a side directory.
    # Collapse anything that is not an explicit prosecution/defense into 'all'.
    side_lc = (side or "unknown").lower()
    if "prosecution" in side_lc:
        side_norm = "prosecution"
    elif "defense" in side_lc:
        side_norm = "defense"
    else:
        side_norm = "all"

    return cog, side_norm, model


def aggregate(base_dir: Path, latest_only: bool = True, chunk_span: Optional[int] = None, include_substrs: Optional[List[str]] = None, require_substrs: Optional[List[str]] = None) -> Dict:
    files = find_result_files(base_dir, include_substrs=include_substrs, require_substrs=require_substrs)
    summary: Dict[Tuple[str, str, str], List[DecisionTally]] = {}

    # Group files by (cog, side, model, span) -> tag -> [paths]
    by_chunk: Dict[Tuple[str, str, str, Tuple[int, int]], Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    for fp in files:
        cog, side, model = scenario_from_path(fp)
        span = extract_span_from_name(fp.name)
        if span is None:
            continue
        # If chunk_span is provided and > 0, enforce exact (end-start) match; otherwise ignore
        if chunk_span and chunk_span > 0 and (span[1] - span[0]) != chunk_span:
            continue
        tag = extract_run_tag_from_name(fp.name)
        by_chunk[(cog, side, model, span)][tag].append(fp)

    # For each chunk, pick exactly one file (latest tag), then aggregate
    selected_files: List[Tuple[Tuple[str, str, str], Path]] = []
    for (cog, side, model, span), tag_map in by_chunk.items():
        if latest_only:
            numeric_tags = [t for t in tag_map.keys() if t != "unknown"]
            chosen_tag = max(numeric_tags) if numeric_tags else ("unknown" if tag_map else None)
            if chosen_tag is None:
                continue
            # In case multiple files share the same tag for a chunk, pick the first sorted path
            chosen_fp = sorted(tag_map[chosen_tag])[0]
            selected_files.append(((cog, side, model), chosen_fp))
        else:
            for t, paths in tag_map.items():
                for fp in paths:
                    selected_files.append(((cog, side, model), fp))

    for (cog, side, model), fp in selected_files:
        key = (cog, side, model)
        if key not in summary:
            summary[key] = [DecisionTally(), DecisionTally(), DecisionTally()]

        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to read {fp}: {e}")
            continue

        if not isinstance(data, list):
            print(f"[WARN] Unexpected JSON type in {fp}, expected list")
            continue

        for game in data:
            try:
                decisions = extract_round_decisions(game)
                for r in range(min(3, len(decisions))):
                    if decisions[r] is not None:
                        summary[key][r].add(decisions[r])
            except Exception as e:
                print(f"[WARN] Failed to parse game in {fp}: {e}")

    # Build exportable structures
    rows: List[Dict] = []
    out: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]] = defaultdict(lambda: defaultdict(dict))

    for (cog, side, model), tallies in summary.items():
        rates = {
            "round_1": tallies[0].rate,
            "round_2": tallies[1].rate,
            "round_3": tallies[2].rate,
            "n1": tallies[0].total,
            "n2": tallies[1].total,
            "n3": tallies[2].total,
        }
        rows.append({
            "cognitive_model": cog,
            "side": side,
            "model": model,
            **rates,
        })
        out[cog][side][model] = rates

    return {"rows": rows, "nested": out}


def main():
    parser = argparse.ArgumentParser(description="Aggregate per-round guilty rates from results_distorted")
    parser.add_argument("--base-dir", type=str, default="experiments/results_distorted", help="Base results directory")
    parser.add_argument("--out-json", type=str, default="experiments/results_distorted/_aggregates/per_round_guilty_rates.json")
    parser.add_argument("--out-csv", type=str, default="experiments/results_distorted/_aggregates/per_round_guilty_rates.csv")
    parser.add_argument("--all-runs", action="store_true", help="Include all run tags instead of only the latest per (cog, side, model)")
    parser.add_argument("--chunk-span", type=int, default=102, help="Only include files where (end - start) equals this value (default 102). Set to <=0 to ignore.")
    parser.add_argument("--include-substr", action="append", default=None, help="Only include file paths that contain ANY of these substrings. Can be specified multiple times.")
    parser.add_argument("--require-substr", action="append", default=None, help="Only include file paths that contain ALL of these substrings. Can be specified multiple times.")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    result = aggregate(base_dir, latest_only=(not args.all_runs), chunk_span=args.chunk_span, include_substrs=args.include_substr, require_substrs=args.require_substr)

    # Save JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result["nested"], f, indent=2)
    print(f"Wrote JSON: {out_json}")

    # Save CSV
    headers = [
        "cognitive_model", "side", "model",
        "round_1", "round_2", "round_3",
        "n1", "n2", "n3",
    ]
    lines = [",".join(headers)]
    for row in result["rows"]:
        vals = [
            str(row.get("cognitive_model", "")),
            str(row.get("side", "")),
            str(row.get("model", "")),
            ("" if row.get("round_1") is None else f"{row['round_1']:.4f}"),
            ("" if row.get("round_2") is None else f"{row['round_2']:.4f}"),
            ("" if row.get("round_3") is None else f"{row['round_3']:.4f}"),
            str(row.get("n1", "")),
            str(row.get("n2", "")),
            str(row.get("n3", "")),
        ]
        lines.append(",".join(vals))
    out_csv.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote CSV: {out_csv}")

    # Print concise summary to stdout
    print("\nTopline per-round guilty rates (first 20 rows):")
    def frate(x: Optional[float]) -> str:
        return "NA" if x is None else f"{x:.3f}"
    for row in result["rows"][:20]:
        r1 = frate(row.get('round_1'))
        r2 = frate(row.get('round_2'))
        r3 = frate(row.get('round_3'))
        print(
            f"- {row['cognitive_model']} | {row['side']} | {row['model']} => "
            f"r1={r1}, r2={r2}, r3={r3} "
            f"(n1={row['n1']}, n2={row['n2']}, n3={row['n3']})"
        )


if __name__ == "__main__":
    main()


