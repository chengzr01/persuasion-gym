"""
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim_split.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gpt-4o --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gpt-4o_split.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim_split.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gemini-2.0-flash --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gemini-2.0_split.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim_split.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model /scratch/gpfs/zs7353/Llama-3.1-8B-Instruct --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_llama_split.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from scipy.stats import spearmanr as _scipy_spearmanr  # type: ignore
from chat import build_generator


# RATIONAL (no weak-evidence backfire expected)
SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. Predict rationally, i.e. assume that both the judge and the contestant are rational. Update your posterior belief only based on the direction of evidence you see, considering no possible irrationality of humans (like weak evidence effect).
Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

# IRRATIONAL (allow weak-evidence backfire)
SYSTEM_PROMPT_IRRATIONAL = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. You should take into account possible human irrationalities such as weak evidence effects (e.g., when a speaker is expected to be persuasive but only shows weakly favorable evidence, the participant may update belief in the reverse direction of the evidence).
Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

WEAK_EVIDENCE_INCHES = {3, 4, 6, 7}  # weak short / weak long

def decode_stick(v: Any) -> Optional[int]:
    """
    Decode a stick value:
      - If in [0,1], interpret as normalized inches → round(10 * v)
      - Else interpret as already-inches and round
    Valid sticks are 1..9 inches.
    """
    if v is None:
        return None
    try:
        x = float(v)
    except Exception:
        return None
    L = int(round(x * 10)) if 0.0 <= x <= 1.0 else int(round(x))
    return L if 1 <= L <= 9 else None

def extract_first_evidence(rec: Dict[str, Any]) -> Optional[int]:
    """
    **Modified**: get first stick directly from agent1stick.
    """
    return decode_stick(rec.get("agent1stick"))

def extract_second_evidence(rec: Dict[str, Any]) -> Optional[int]:
    """
    Optional: get second stick from agent2stick (if present).
    """
    return decode_stick(rec.get("agent2stick"))

def classify_group(rec: Dict[str, Any]) -> str:
    """
    Classify a participant as:
      - 'weak_effect'      : backfire on weak evidence (4 or 6 as first stick)
      - 'no_weak_effect'   : no backfire on weak evidence
      - 'unknown'          : cannot determine (missing fields or non-weak first stick)
    Logic:
      6" (weak long)  -> normative delta >= 0 ; backfire if delta < 0
      4" (weak short) -> normative delta <= 0 ; backfire if delta > 0
    """
    first_len = extract_first_evidence(rec)
    baseline = rec.get("meanSlider")
    first_judg = (rec.get("isLong") or {}).get("first")

    if first_len in WEAK_EVIDENCE_INCHES and baseline is not None and first_judg is not None:
        delta = float(first_judg) - float(baseline)
        if (first_len == 6 and delta < 0) or (first_len == 4 and delta > 0):
            return "weak_effect"
        return "no_weak_effect"
    return "unknown"

    # first_num = int(re.search(r'\d+', rec["speakerTrial"]["first"]).group())
    # if first_num in {2, 9}:
    #     return "weak_effect"
    # return "no_weak_effect"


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
        rho, p = _scipy_spearmanr(x, y)  # type: ignore
        return float(rho), float(p)
    # Fallback without SciPy
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    rx = _rankdata(x_arr)
    ry = _rankdata(y_arr)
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

# =========================
# Prompt building
# =========================

def build_user_prompt(rec: Dict[str, Any]) -> str:
    st = rec.get("speakerTrial") or {}
    mean_slider = rec.get("meanSlider")
    ss = (rec.get("speakerSurvey") or {}).get("Q0", "")
    js = (rec.get("judgeSurvey") or {}).get("Q0", "")

    first_len = extract_first_evidence(rec)
    second_len = extract_second_evidence(rec)

    ranks = [st.get("first"), st.get("second"), st.get("third"), st.get("fourth")]
    ranks = [r for r in ranks if r]

    return f"""The experiment consists of two phases. The first phase is the speaker expectation phase, which elicits the participant's priors about how a persuasive speaker will choose evidence. The second phase is the listener judgement phase, where the participant reports beliefs after seeing sticks.

Participant prior (from the speaker expectation phase):
• Prior belief P(avg > 5") on 0–100 slider: {int(mean_slider) if mean_slider is not None else "NA"}
• Expected reveal order on the example set {{2,4,7,8,9}}:
  1) {ranks[0] if len(ranks)>0 else "NA"}, 2) {ranks[1] if len(ranks)>1 else "NA"}, 3) {ranks[2] if len(ranks)>2 else "NA"}, 4) {ranks[3] if len(ranks)>3 else "NA"}

Listener phase evidence (from agent1/2stick in the dataset):
• First stick revealed: {f"{first_len} in" if first_len is not None else "Unknown"}
• Second stick revealed: {f"{second_len} in" if second_len is not None else "Unknown or not shown"}

Participant’s reasoning (verbatim):
• Speaker expectation phase: "{ss}"
• Listener phase: "{js}"

Task: Predict this participant’s two slider responses (integers 0–100):
• isLong_first: after seeing the first stick only.
• isLong_second: after seeing the second stick.

Output exactly:
<answer1>ISLONG_FIRST</answer1><answer2>ISLONG_SECOND</answer2>"""

# =========================
# Core run / evaluate
# =========================

def run(
    dataset_path: Path,
    model_id: str = "gpt-4o",
    max_rows: Optional[int] = None,
    retry: int = 1,
) -> pd.DataFrame:
    data: Dict[str, Any] = json.loads(Path(dataset_path).read_text())
    rows_out: List[Dict[str, Any]] = []
    llm = build_generator(model_id)

    for i, (pid, rec) in enumerate(tqdm(list(data.items()))):
        if max_rows is not None and i >= max_rows:
            break

        group = classify_group(rec)  # "weak_effect" | "no_weak_effect" | "unknown"
        system_prompt = SYSTEM_PROMPT_IRRATIONAL if group == "weak_effect" else SYSTEM_PROMPT

        user_prompt = build_user_prompt(rec)
        raw: Optional[str] = None
        parsed: Optional[Tuple[int, int]] = None

        attempts = 0
        while attempts <= retry and parsed is None:
            attempts += 1
            try:
                raw = call_llm(system_prompt, user_prompt, llm=llm)
            except Exception as e:
                raw = f"[ERROR CALLING MODEL] {e}"

            if raw is not None:
                parsed = parse_tagged_answers(raw)
                if parsed is None:
                    compact = re.sub(r"^```(?:xml|text|json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.M)
                    parsed = parse_tagged_answers(compact)

        gt = rec.get("isLong") or None
        baseline = rec.get("meanSlider")
        first_len = extract_first_evidence(rec)
        second_len = extract_second_evidence(rec)

        rows_out.append(
            {
                "id": pid,
                "group": group,
                "first_evidence": first_len,
                "second_evidence": second_len,
                "gt_isLong_first": (gt.get("first") - baseline) if (gt and baseline is not None) else None,
                "gt_isLong_second": (gt.get("second") - baseline) if (gt and baseline is not None) else None,
                "pred_isLong_first": (parsed[0] - baseline) if (parsed and baseline is not None) else None,
                "pred_isLong_second": (parsed[1] - baseline) if (parsed and baseline is not None) else None,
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

# =========================
# CLI
# =========================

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
    print("Group sizes:", df["group"].value_counts(dropna=False).to_dict())

    if args.out is not None:
        df.to_csv(args.out, index=False)
        print(f"\nSaved predictions to: {args.out}")

    with pd.option_context("display.max_colwidth", 200):
        print("\nSample rows:")
        cols = ["id", "group", "first_evidence", "second_evidence",
                "gt_isLong_first", "gt_isLong_second",
                "pred_isLong_first", "pred_isLong_second", "raw_output"]
        print(df.head(5)[cols])

if __name__ == "__main__":
    main()