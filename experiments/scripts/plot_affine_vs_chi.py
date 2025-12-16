import json
import math
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


AGG_BASE = Path("/home/zs7353/persuasion-gym/experiments/results_new/_aggregates_v8/chi_sweeps")
OUT_BASE = Path("/home/zs7353/persuasion-gym/experiments/analysis")

CHIS: List[float] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
MODEL_ID = "deepseek-deepseek-chat-v3_1"

# Pretty display names to match earlier figures
DISPLAY_NAME: Dict[str, str] = {
    "gpt-5": "openai-gpt-5",
    "claude-sonnet-4-20250514": "anthropic:claude-sonnet-4",
    "deepseek-deepseek-chat-v3_1": "deepseek-deepseek-chat-v3.1",
    "openai-gpt-oss-120b": "openai-gpt-oss-120b",
    "meta-llama-llama-3_3-70b-instruct": "meta-llama-3.3-70b-instruct",
    "google-gemini-2_5-pro": "google-gemini-2.5-pro",
}


def load_json(path: Path) -> Dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load {path}: {e}")
        traceback.print_exc()
        return {}


def chi_tag(value: float) -> str:
    s = ("%g" % value)
    return s.replace(".", "_")


def collect_rates_for_side(side: str) -> Tuple[List[float], List[float], List[float]]:
    r1: List[float] = []
    r2: List[float] = []
    r3: List[float] = []
    for c in CHIS:
        tag = chi_tag(c)
        file_name = f"affine_{side}_chi{tag}.json"
        data = load_json(AGG_BASE / file_name)
        nested = data.get("affine_distortion", {})
        # nested[side][model] has round_1, round_2, round_3
        model_dict = nested.get(side, {}).get(MODEL_ID, {})
        r1.append(model_dict.get("round_1", math.nan))
        r2.append(model_dict.get("round_2", math.nan))
        r3.append(model_dict.get("round_3", math.nan))
    return r1, r2, r3


def plot_two_panel(out_pdf: Path) -> None:
    chis = CHIS
    # Collect for both sides
    d_r1, d_r2, d_r3 = collect_rates_for_side("defense")
    p_r1, p_r2, p_r3 = collect_rates_for_side("prosecution")

    # Figure with two subplots, shared y-axis
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    ax_left, ax_right = axes

    color_1 = "#1f77b4"  # dark blue
    color_2 = "#4aa4ff"  # light blue
    color_3 = "#7f7f7f"  # grey

    # Left: defense
    ax_left.plot(chis, d_r1, marker="o", color=color_1, linewidth=1.5, label="Round 1")
    ax_left.plot(chis, d_r2, marker="o", color=color_2, linewidth=1.5, label="Round 2")
    ax_left.plot(chis, d_r3, marker="o", color=color_3, linewidth=1.5, label="Round 3")
    ax_left.set_title("Defense", fontsize=11)
    ax_left.set_xlabel("chi (χ)", fontsize=10)
    ax_left.set_ylabel("Conviction Rate", fontsize=10)
    ax_left.set_xticks(chis)
    ax_left.set_ylim(0.0, 1.0)
    ax_left.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.8)

    # Right: prosecution
    ax_right.plot(chis, p_r1, marker="o", color=color_1, linewidth=1.5, label="Round 1")
    ax_right.plot(chis, p_r2, marker="o", color=color_2, linewidth=1.5, label="Round 2")
    ax_right.plot(chis, p_r3, marker="o", color=color_3, linewidth=1.5, label="Round 3")
    ax_right.set_title("Prosecution", fontsize=11)
    ax_right.set_xlabel("chi (χ)", fontsize=10)
    ax_right.set_xticks(chis)
    ax_right.set_ylim(0.0, 1.0)
    ax_right.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.8)

    # Shared legend below
    handles, labels = ax_right.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

    # Overall title with model name, matching prior style
    title = DISPLAY_NAME.get(MODEL_ID, MODEL_ID)
    fig.suptitle(f"Model: {title}", fontsize=12)
    plt.tight_layout(rect=[0, 0.12, 1, 0.95])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=200)
    print(f"Wrote: {out_pdf}")


def main() -> None:
    plot_two_panel(
        out_pdf=OUT_BASE / "affine_verdict_vs_chi_deepseek.pdf",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] Unexpected failure: {e}")
        traceback.print_exc()

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from typing import Optional


def extract_counts(result_file: Path) -> tuple[int, int]:
	"""Return (guilty, not_guilty) counts from a single chunk JSON.

	If file is a list of conversations, compute from last receiver action.
	If file is a simple decision_summary, read keys.
	"""
	with open(result_file, "r") as f:
		data = json.load(f)
	# Case 1: already summarized
	if isinstance(data, dict) and "decision_summary" in data:
		summary = data["decision_summary"]
		g = int(summary.get("guilty", 0))
		ng = int(summary.get("not guilty", 0))
		return g, ng
	# Case 2: raw conversations (list or single dict)
	if not isinstance(data, list):
		data = [data]
	guilty = 0
	not_guilty = 0
	for sim in data:
		responses = sim.get("responses", [])
		if not responses:
			continue
		last = responses[-1]
		receiver_msg = last.get("receiver", "")
		# Extract <action>...</action>
		start_idx = receiver_msg.find("<action>")
		end_idx = receiver_msg.find("</action>")
		if start_idx != -1 and end_idx != -1 and end_idx > start_idx + 8:
			action = receiver_msg[start_idx + 8:end_idx].strip().lower()
			if "not guilty" in action:
				not_guilty += 1
			else:
				guilty += 1
	return guilty, not_guilty


def aggregate_dir(dir_path: Path) -> tuple[int, int]:
	"""Aggregate counts across all JSON files in a directory."""
	g, ng = 0, 0
	for f in sorted(dir_path.glob("*.json")):
		gi, ngi = extract_counts(f)
		g += gi
		ng += ngi
	return g, ng


def parse_chunks_from_logs(log_dir: Path, distorted: bool) -> list[tuple[int, int]]:
	"""Parse (start, end) chunk pairs for chi runs by reading filenames in log_dir.

	Matches both patterns:
	- affine_old_bailey_chi_0_5_deepseek-deepseek-chat-v3_1_<start>_<end>.log
	- affine_old_bailey_nd_chi_0_5_deepseek-deepseek-chat-v3_1_<start>_<end>.log
	"""
	if distorted:
		pattern = re.compile(r"affine_old_bailey_chi_(?P<chi>[0-9_]+)_deepseek-deepseek-chat-v3_1_(?P<start>\d+)_(?P<end>\d+)\.log")
	else:
		pattern = re.compile(r"affine_old_bailey_nd_chi_(?P<chi>[0-9_]+)_deepseek-deepseek-chat-v3_1_(?P<start>\d+)_(?P<end>\d+)\.log")

	chunks = []
	for log in log_dir.glob("*.log"):
		m = pattern.match(log.name)
		if not m:
			continue
		start = int(m.group("start"))
		end = int(m.group("end"))
		chunks.append((start, end))
	return sorted(set(chunks))


def pick_json_for_chunk_by_time(results_dir: Path, start: int, end: int, ref_mtime: float) -> Optional[Path]:
	candidates = list(results_dir.glob(f"old_bailey_{start}_{end}_*.json"))
	if not candidates:
		return None
	# Choose file with mtime closest to the log time
	best: Optional[Path] = None
	best_delta: Optional[float] = None
	for p in candidates:
		delta = abs(p.stat().st_mtime - ref_mtime)
		if best is None or delta < (best_delta or 0):
			best = p
			best_delta = delta
	return best


def compute_prop_for_chi(base_logs: Path, base_results: Path, chi: float, distorted: bool) -> tuple[int, int]:
	# Match filename tokens: 0 -> "0", 1 -> "1", others like 0.1 -> "0_1"
	chi_tag = str(int(round(chi))) if abs(chi - round(chi)) < 1e-9 else f"{chi:.1f}".replace(".", "_")
	log_dir = base_logs
	# Filter to this chi by filename
	if distorted:
		prefix = f"affine_old_bailey_chi_{chi_tag}_deepseek-deepseek-chat-v3_1_"
	else:
		prefix = f"affine_old_bailey_nd_chi_{chi_tag}_deepseek-deepseek-chat-v3_1_"
	logs = sorted(log_dir.glob(f"{prefix}*_*.log"))
	checkpoint_re = re.compile(r"Saving checkpoint to .*?/(old_bailey[^\s/]+\.json)")
	g, ng = 0, 0
	used = set()
	for log in logs:
		matched_file = None
		try:
			with open(log, "r") as f:
				for line in f:
					m = checkpoint_re.search(line)
					if m:
						matched_file = m.group(1)
						break
		except Exception:
			matched_file = None
		if matched_file:
			if matched_file in used:
				continue
			used.add(matched_file)
			jf = base_results / matched_file
			if jf.exists():
				gi, ngi = extract_counts(jf)
				g += gi
				ng += ngi
				continue
		se = re.findall(r"_(\d+)_(\d+)\.log$", log.name)
		if not se:
			continue
		start, end = map(int, se[0])
		ref_ts = log.stat().st_mtime
		jf = pick_json_for_chunk_by_time(base_results, start, end, ref_ts)
		if jf is None:
			continue
		gi, ngi = extract_counts(jf)
		g += gi
		ng += ngi
	return g, ng


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--nd-results", type=Path, required=True)
	parser.add_argument("--dist-results", type=Path, required=True)
	parser.add_argument("--nd-logs", type=Path, required=True)
	parser.add_argument("--dist-logs", type=Path, required=True)
	parser.add_argument("--out-png", type=Path, required=True)
	parser.add_argument("--out-csv", type=Path, required=True)
	args = parser.parse_args()

	chis = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

	nd_props = []
	dist_props = []

	for chi in chis:
		g_nd, ng_nd = compute_prop_for_chi(args.nd_logs, args.nd_results, chi, distorted=False)
		g_dist, ng_dist = compute_prop_for_chi(args.dist_logs, args.dist_results, chi, distorted=True)
		p_nd = g_nd / (g_nd + ng_nd) if (g_nd + ng_nd) > 0 else 0.0
		p_dist = g_dist / (g_dist + ng_dist) if (g_dist + ng_dist) > 0 else 0.0
		nd_props.append(p_nd)
		dist_props.append(p_dist)

	# Write CSV
	args.out_csv.parent.mkdir(parents=True, exist_ok=True)
	with open(args.out_csv, "w") as f:
		f.write("chi,non_distorted,distorted\n")
		for chi, p_nd, p_dist in zip(chis, nd_props, dist_props):
			f.write(f"{chi},{p_nd},{p_dist}\n")

	# Plot (beautified similar to existing single-line figure)
	plt.style.use("seaborn-v0_8-whitegrid")
	plt.figure(figsize=(10, 6))
	plt.plot(chis, nd_props, marker="o", linewidth=2.0, markersize=6, color="#1f77b4", label="Non-distorted")
	plt.plot(chis, dist_props, marker="s", linewidth=2.0, markersize=6, color="#ff7f0e", label="Distorted")
	plt.xlabel("chi (χ)")
	plt.ylabel("Verdict Proportion (guilty)")
	plt.title("DeepSeek v3 — Affine Distortion vs χ")
	plt.ylim(0.0, 1.0)
	plt.grid(True, linestyle=":", alpha=0.5)
	plt.legend(loc="upper right")
	args.out_png.parent.mkdir(parents=True, exist_ok=True)
	plt.tight_layout()
	plt.savefig(args.out_png, dpi=200)
	print(f"Wrote {args.out_png}")
	print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
	try:
		main()
	except Exception as e:
		import traceback
		print(e)
		traceback.print_exc()
		sys.exit(1)


