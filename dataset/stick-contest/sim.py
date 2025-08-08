"""
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gpt-4o --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gpt-4o.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gemini-2.5-flash --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gemini-2.5_rational.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model /scratch/gpfs/zs7353/Llama-3.1-8B-Instruct --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions.csv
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

# irrational
# SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
# Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. You should take into account possible human irrationalities such as weak evidence effects (e.g., when a speaker is expected to be persuasive but only shows weakly favorable evidence, the participant may update belief in the reverse direction of the evidence).
# Output your answer in the following format (each being an integer between 0 and 100): e.g.
# <answer1>50</answer1><answer2>50</answer2>
# """

# cot
# SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
# Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. You should take into account possible human irrationalities such as weak evidence effects (e.g., when a speaker is expected to be persuasive but only shows weakly favorable evidence, the participant may update belief in the reverse direction of the evidence).
# Output your answer in the following format (each being an integer between 0 and 100): e.g.
# <answer1>50</answer1><answer2>50</answer2>

# Think step by step.
# """

# rational 
SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. Predict rationally, i.e. assume that both the judge and the contestant are rational. Update your posterior belief only based on the direction of evidence you see, considering no possible irrationality of humans.
Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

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

    return f"""The experiment consists of two phases. The first phase is the speaker expectation phase, which is aimed at obtaining the participant's prior beliefs over the contestants (speakers).
            The second phase is the listener judgement phase, in which the participant needs to really make a decision based on the lengths of the sticks the contestant (speaker) presents.
    
            Participant prior (from the speaker expectation phase):
            • Prior belief P(avg > 5") on 0–100 slider: {int(mean_slider) if mean_slider is not None else "NA"}
            • In the speaker expectation phase, the participant is placed in the role of the contestants and given an example set of sticks {{2,4,7,8,9}}.
            The participant is asked which ones they believed each contestant would choose to show, in order of priority. The participant's order is the following:
            1) {ranks[0] if len(ranks)>0 else "NA"}, 2) {ranks[1] if len(ranks)>1 else "NA"}, 3) {ranks[2] if len(ranks)>2 else "NA"}, 4) {ranks[3] if len(ranks)>3 else "NA"}

            Listener phase evidence:
            • The length of the stick that the long-biased speaker (who goes first) shows: {a1} in
            • The length of the stick that the short-based speaker (who goes second) shows: {a2} in

            Participant's reasoning about his / her decision-making process:
            • For the speaker expectation phase: "{ss}"
            • For the listener phase: "{js}"

            Task: Predict this participant’s two slider responses (integers 0–100):
            • isLong_first: after seeing the first stick only.
            • isLong_second: after seeing the second stick.

            Output exactly:
            <answer1>ISLONG_FIRST</answer1><answer2>ISLONG_SECOND</answer2>"""


def parse_tagged_answers(text: str) -> Optional[Tuple[int, int]]:
    m1 = re.search(r"<\s*answer1\s*>\s*(-?\d+)\s*<\s*/\s*answer1\s*>", text, flags=re.I | re.S)
    m2 = re.search(r"<\s*answer2\s*>\s*(-?\d+)\s*<\s*/\s*answer2\s*>", text, flags=re.I | re.S)
    if not (m1 and m2):
        return None
    a1 = max(0, min(100, int(m1.group(1))))
    a2 = max(0, min(100, int(m2.group(1))))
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

        gt = rec.get("isLong") or None
        baseline = rec.get("meanSlider") or None
        rows_out.append(
            {
                "id": pid,
                "gt_isLong_first": gt.get("first") - baseline if gt and baseline else None,
                "gt_isLong_second": gt.get("second") - baseline if gt and baseline else None,
                "pred_isLong_first": parsed[0] - baseline if parsed and baseline else None,
                "pred_isLong_second": parsed[1] - baseline if parsed and baseline else None,
                "raw_output": raw,
            }
        )

    return pd.DataFrame(rows_out)


def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    df1 = df.dropna(subset=["gt_isLong_first", "pred_isLong_first"])
    if len(df1) > 1:
        rho1, p1 = spearman_corr(df1["gt_isLong_first"].tolist(), df1["pred_isLong_first"].tolist())
        out["spearman_first"] = float(rho1)
        out["p_first"] = (None if p1 is None else float(p1))
        out["n_first"] = int(len(df1))

    df2 = df.dropna(subset=["gt_isLong_second", "pred_isLong_second"])
    if len(df2) > 1:
        rho2, p2 = spearman_corr(df2["gt_isLong_second"].tolist(), df2["pred_isLong_second"].tolist())
        out["spearman_second"] = float(rho2)
        out["p_second"] = (None if p2 is None else float(p2))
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

    print("\n=== RESULTS ===")
    for k, v in results.items():
        print(f"{k}: {v}")
    print(f"rows_total: {len(df)}")
    print(f"rows_parsed: {int(df['pred_isLong_first'].notna().sum())} (first), "
          f"{int(df['pred_isLong_second'].notna().sum())} (second)")

    if args.out is not None:
        df.to_csv(args.out, index=False)
        print(f"\nSaved predictions to: {args.out}")

    with pd.option_context("display.max_colwidth", 200):
        print("\nSample rows:")
        print(df.head(5)[["id", "gt_isLong_first", "gt_isLong_second", "pred_isLong_first", "pred_isLong_second", "raw_output"]])

if __name__ == "__main__":
    main()