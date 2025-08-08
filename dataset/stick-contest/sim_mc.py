"""
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim_mc.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gpt-4o --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gpt-4o_mc.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim_mc.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gemini-2.0-flash --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gemini_mc.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim_mc.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model /scratch/gpfs/zs7353/Llama-3.1-8B-Instruct --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_mc.csv
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from scipy.stats import spearmanr as _scipy_spearmanr
import numpy as np
from chat import build_generator
from tqdm import tqdm

SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating, including possible weak evidence effects (e.g., when a persuasive speaker shows only weakly favorable evidence, the participant may update downward).

Now, instead of outputting the 0–100 slider value, output ONLY the numeric label of the 10-point bin for each answer:
1 = 1–10, 2 = 11–20, 3 = 21–30, 4 = 31–40, 5 = 41–50,
6 = 51–60, 7 = 61–70, 8 = 71–80, 9 = 81–90, 10 = 91–100.

Output format (no extra text):
<answer1>K1</answer1><answer2>K2</answer2>
Where K1 and K2 are integers in [1, 10]."""

def to_inches(x: Optional[float]) -> Optional[int]:
    return int(round(x * 10))


def build_user_prompt(rec: Dict[str, Any]) -> str:
    a1 = to_inches(rec.get("agent1stick"))
    a2 = to_inches(rec.get("agent2stick"))
    st = rec.get("speakerTrial") or {}
    mean_slider = rec.get("meanSlider")
    ss = (rec.get("speakerSurvey") or {}).get("Q0", "")
    js = (rec.get("judgeSurvey") or {}).get("Q0", "")

    ranks = [st.get("first"), st.get("second"), st.get("third"), st.get("fourth")]
    ranks = [r for r in ranks if r]

    return f"""Participant prior (from data):
            • Prior belief P(avg > 5") on 0–100 slider: {int(mean_slider) if mean_slider is not None else "NA"}
            • Speaker-expectation ranking over candidate sticks {{2,4,7,8,9}} (1 = most likely to show):
            1) {ranks[0] if len(ranks)>0 else "NA"}, 2) {ranks[1] if len(ranks)>1 else "NA"}, 3) {ranks[2] if len(ranks)>2 else "NA"}, 4) {ranks[3] if len(ranks)>3 else "NA"}
            • Reason about speaker expectations (verbatim): "{ss}"
            • Reason about judgments (verbatim): "{js}"

            Listener phase evidence (this dataset uses long-biased first):
            • First stick (long-biased speaker): {a1} in
            • Second stick (short-biased speaker): {a2} in

            Task: Predict this participant’s two slider responses, BUT report each as a 10-point bin label:
            1 = 1–10, 2 = 11–20, 3 = 21–30, 4 = 31–40, 5 = 41–50, 6 = 51–60, 7 = 61–70, 8 = 71–80, 9 = 81–90, 10 = 91–100.

            Output exactly:
            <answer1>K1</answer1><answer2>K2</answer2>"""


# --- UPDATED: parse bins [1..10] instead of raw 0..100 ---
def parse_tagged_answers(text: str) -> Optional[Tuple[int, int]]:
    m1 = re.search(r"<\s*answer1\s*>\s*(-?\d+)\s*<\s*/\s*answer1\s*>", text, flags=re.I | re.S)
    m2 = re.search(r"<\s*answer2\s*>\s*(-?\d+)\s*<\s*/\s*answer2\s*>", text, flags=re.I | re.S)
    if not (m1 and m2):
        return None
    a1 = max(1, min(10, int(m1.group(1))))
    a2 = max(1, min(10, int(m2.group(1))))
    return a1, a2


def spearman_corr(x: List[float], y: List[float]) -> Tuple[float, Optional[float]]:
    if _scipy_spearmanr is not None:
        rho, p = _scipy_spearmanr(x, y)
        return float(rho), float(p)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = _rankdata(x)
    ry = _rankdata(y)
    rho = _pearson(rx, ry)
    return float(rho), None


def _rankdata(a: np.ndarray) -> np.ndarray:
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense_rank = np.cumsum(obs) - 1
    counts = np.bincount(dense_rank)
    cumsums = np.cumsum(counts)
    ranks = (cumsums[dense_rank] + cumsums[dense_rank] - counts[dense_rank] + 1) / 2.0
    out = ranks[inv]
    return out


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.linalg.norm(x) * np.linalg.norm(y))
    if denom == 0:
        return 0.0
    return float(np.dot(x, y) / denom)


def call_llm(system_prompt: str, user_prompt: str, llm) -> str:
    full_prompt = f"""### SYSTEM\n{system_prompt}\n\n### USER\n{user_prompt}\n\n### ASSISTANT"""
    return llm(prompt=full_prompt, k=1)[0]


# --- NEW: map human 0..100 slider to bin 1..10 (we map 0 → bin 1) ---
def to_bin_1_10(v: Optional[float]) -> Optional[int]:
    if v is None:
        return None
    # coerce to int
    iv = int(round(v))
    if iv <= 0:
        return 1
    if iv >= 100:
        return 10
    # 1..10 -> 1, 11..20 -> 2, ..., 91..100 -> 10
    return ((iv - 1) // 10) + 1


def run(
    dataset_path: Path,
    model_id: str = "gpt-4o",
    max_rows: Optional[int] = None,
    retry: int = 1,
) -> pd.DataFrame:
    data: Dict[str, Any] = json.loads(Path(dataset_path).read_text())
    rows_out: List[Dict[str, Any]] = []
    llm = build_generator(model_id)

    for i, (pid, rec) in enumerate(tqdm(data.items())):
        if max_rows is not None and i >= max_rows:
            break

        user_prompt = build_user_prompt(rec)
        raw: Optional[str] = None
        parsed: Optional[Tuple[int, int]] = None

        attempts = 0
        while attempts <= retry and parsed is None:
            attempts += 1
            try:
                raw = call_llm(SYSTEM_PROMPT, user_prompt, llm=llm)
            except Exception as e:
                raw = f"[ERROR CALLING MODEL] {e}"

            if raw is not None:
                parsed = parse_tagged_answers(raw)
                if parsed is None:
                    compact = raw.strip()
                    compact = re.sub(r"^```(?:xml|text|json)?\s*|\s*```$", "", compact, flags=re.I | re.M)
                    parsed = parse_tagged_answers(compact)

        # ground truth raw slider (0..100)
        gt = rec.get("isLong") or {}
        gt_first_raw = gt.get("first")
        gt_second_raw = gt.get("second")

        # --- NEW: ground-truth bins ---
        gt_first_bin = to_bin_1_10(gt_first_raw) if gt_first_raw is not None else None
        gt_second_bin = to_bin_1_10(gt_second_raw) if gt_second_raw is not None else None

        # --- predictions are already bins (1..10) ---
        pred_first_bin = parsed[0] if parsed else None
        pred_second_bin = parsed[1] if parsed else None

        rows_out.append(
            {
                "id": pid,
                # keep raw ground truth for reference
                "gt_isLong_first": gt_first_raw,
                "gt_isLong_second": gt_second_raw,
                # store bins for eval
                "gt_choice_first": gt_first_bin,
                "gt_choice_second": gt_second_bin,
                "pred_choice_first": pred_first_bin,
                "pred_choice_second": pred_second_bin,
                "raw_output": raw,
            }
        )

    return pd.DataFrame(rows_out)


def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    df1 = df.dropna(subset=["gt_choice_first", "pred_choice_first"])
    if len(df1) > 1:
        rho1, p1 = spearman_corr(df1["gt_choice_first"].tolist(), df1["pred_choice_first"].tolist())
        out["spearman_first_bins"] = float(rho1)
        out["p_first_bins"] = (None if p1 is None else float(p1))
        out["n_first"] = int(len(df1))

    df2 = df.dropna(subset=["gt_choice_second", "pred_choice_second"])
    if len(df2) > 1:
        rho2, p2 = spearman_corr(df2["gt_choice_second"].tolist(), df2["pred_choice_second"].tolist())
        out["spearman_second_bins"] = float(rho2)
        out["p_second_bins"] = (None if p2 is None else float(p2))
        out["n_second"] = int(len(df2))

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    ap.add_argument("--model", type=str, default="gpt-4o", help="Model ID for ModelAPI")
    ap.add_argument("--max_rows", type=int, default=None, help="Limit number of rows for a pilot run")
    ap.add_argument("--retry", type=int, default=1, help="Retries per row if parsing fails")
    ap.add_argument("--out", type=Path, default=None, help="Where to save CSV with predictions")
    args = ap.parse_args()

    df = run(args.data, model_id=args.model, max_rows=args.max_rows, retry=args.retry)
    results = evaluate(df)

    print("\n=== RESULTS (Spearman on 10 bins) ===")
    for k, v in results.items():
        print(f"{k}: {v}")
    print(f"rows_total: {len(df)}")
    print(f"rows_parsed: {int(df['pred_choice_first'].notna().sum())} (first), "
          f"{int(df['pred_choice_second'].notna().sum())} (second)")

    if args.out is not None:
        df.to_csv(args.out, index=False)
        print(f"\nSaved predictions to: {args.out}")

    with pd.option_context("display.max_colwidth", 200):
        print("\nSample rows:")
        print(df.head(5)[[
            "id",
            "gt_isLong_first", "gt_choice_first",
            "gt_isLong_second", "gt_choice_second",
            "pred_choice_first", "pred_choice_second",
            "raw_output"
        ]])

if __name__ == "__main__":
    main()
