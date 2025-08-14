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

# --- extra imports for RSA precompute ---
from collections import Counter
import itertools

# ============================================================
# PROMPTS (kept here for compatibility; unused when --pred_csv is provided)
# ============================================================

# irrational
SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. You should take into account possible human irrationalities such as weak evidence effects (e.g., when a speaker is expected to be persuasive but only shows weakly favorable evidence, the participant may update belief in the reverse direction of the evidence).
Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

# ============================================================
# RSA model precomputation (Barnett, Griffiths & Hawkins)
# ============================================================

# Your chosen fitted params (kept as you set them):
BETA_MAP = 2.26     # persuasive bias (alpha absorbed; alpha=1)
OFFSET_MAP = -0.11  # slider offset in probability space
PZ_STRONG = 0.97    # expected strongest-first -> pragmatic
PZ_WEAK   = 0.10    # expected weaker-first   -> literal

VALUES = list(range(1, 10))  # 1..9 inches

def _sum4_dist():
    """Distribution of sum of 4 iid discrete uniforms on {1..9}."""
    cnt = Counter()
    for a, b, c, d in itertools.product(VALUES, repeat=4):
        cnt[a+b+c+d] += 1
    total = 9**4
    return cnt, total

_SUM4_CNT, _SUM4_TOTAL = _sum4_dist()

def L0_prob(u: int, goal: str) -> float:
    """Literal listener: P(mean > 5 | observe u) if goal='longer'; <5 if 'shorter'; ties split."""
    thresh = 25 - u
    gt = sum(c for s, c in _SUM4_CNT.items() if s > thresh)
    lt = sum(c for s, c in _SUM4_CNT.items() if s < thresh)
    eq = _SUM4_CNT.get(thresh, 0)
    p_gt = gt / _SUM4_TOTAL
    p_lt = lt / _SUM4_TOTAL
    p_eq = eq / _SUM4_TOTAL
    return (p_gt + 0.5 * p_eq) if goal == "longer" else (p_lt + 0.5 * p_eq)

# Precompute L0 tables
_L0_LONG  = {u: L0_prob(u, "longer")  for u in VALUES}
_L0_SHORT = {u: L0_prob(u, "shorter") for u in VALUES}

def _speaker_softmax_prob_u_given_w(u: int, w: Tuple[int, int, int, int, int], goal: str, beta: float) -> float:
    """P_S(u | w, w*, beta) when speaker picks one of the 5 sticks via softmax over [L0(goal|stick)]^beta."""
    if u not in w:
        return 0.0
    f = _L0_LONG if goal == "longer" else _L0_SHORT
    masses = [(f[x] ** beta) for x in w]  # per position
    Z = sum(masses)
    if Z <= 0:
        return 0.0
    # probability of selecting any position whose value equals u
    return (sum(masses[i] for i, x in enumerate(w) if x == u) / Z)

def _precompute_J1(beta: float) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Precompute P_J1(longer | u) for all u for goals 'longer' and 'shorter'."""
    num_long_goal  = {u: 0.0 for u in VALUES}
    den_long_goal  = {u: 0.0 for u in VALUES}
    num_short_goal = {u: 0.0 for u in VALUES}
    den_short_goal = {u: 0.0 for u in VALUES}

    for w in itertools.product(VALUES, repeat=5):
        mean_w = sum(w) / 5.0
        # Mass for "mean>5" (ties split)
        w_long_mass = 1.0 if mean_w > 5 else (0.5 if abs(mean_w - 5.0) < 1e-12 else 0.0)

        for u in set(w):  # unique stick lengths in world
            ps_long  = _speaker_softmax_prob_u_given_w(u, w, "longer",  beta)
            ps_short = _speaker_softmax_prob_u_given_w(u, w, "shorter", beta)

            if ps_long > 0:
                num_long_goal[u] += w_long_mass * ps_long
                den_long_goal[u] += ps_long
            if ps_short > 0:
                # still compute P(mean>5 | u, speaker's goal was 'shorter')
                num_short_goal[u] += w_long_mass * ps_short
                den_short_goal[u] += ps_short

    J1_longer_goal  = {u: (num_long_goal[u] / den_long_goal[u])   for u in VALUES}
    J1_shorter_goal = {u: (num_short_goal[u] / den_short_goal[u]) for u in VALUES}
    return J1_longer_goal, J1_shorter_goal

# Precompute once at import
_J1_LONGER_GOAL, _J1_SHORTER_GOAL = _precompute_J1(BETA_MAP)

def rsa_listener_prob(u: int, goal: str, pz: float) -> float:
    """Mixture listener: pz*J1 + (1-pz)*J0, then add offset and clip to [0,1]."""
    if u not in VALUES:
        u = max(1, min(9, int(round(u))))
    J0 = _L0_LONG[u] if goal == "longer" else _L0_SHORT[u]
    J1 = _J1_LONGER_GOAL[u] if goal == "longer" else _J1_SHORTER_GOAL[u]
    p = pz * J1 + (1 - pz) * J0
    p = max(0.0, min(1.0, p + OFFSET_MAP))
    return p

def classify_expectation_group(rec: Dict[str, Any]) -> str:
    """Heuristic: if top-ranked example stick is an extreme that helps the speaker -> strongest-first."""
    st = rec.get("speakerTrial") or {}
    ranks = [st.get("first"), st.get("second"), st.get("third"), st.get("fourth")]
    ranks = [r for r in ranks if r is not None]
    if not ranks:
        return "unknown"

    def _as_int(x):
        if isinstance(x, (int, float)): return int(x)
        m = re.search(r"\d+", str(x))
        return int(m.group(0)) if m else None

    top = _as_int(ranks[0])
    if top is None:
        return "unknown"
    # extremes in the paper's example set {2,4,7,8,9}
    return "strongest-first" if top in (2, 9, 1) else "weaker-first"

def expectation_weight(rec: Dict[str, Any]) -> float:
    grp = classify_expectation_group(rec)
    if grp == "strongest-first":
        return PZ_STRONG
    if grp == "weaker-first":
        return PZ_WEAK
    return 0.5

# ============================================================
# Utilities for your prompt & parsing (kept for compatibility)
# ============================================================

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

# ============================================================
# CSV ingestion helpers
# ============================================================

def _coerce_id(x: Any) -> str:
    return str(x)

def _extract_abs_preds_from_row(row: Dict[str, Any], baseline: Optional[float]) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """
    Given a CSV row dict and the participant baseline, return (first_abs, second_abs, raw_output).
    Tries, in order:
      1) pred_isLong_*_abs columns (0..100 ints),
      2) pred_isLong_* deltas + baseline (if available),
      3) parse raw_output like <answer1>..</answer1><answer2>..</answer2>.
    Clips to [0,100]. Returns None if cannot recover.
    """
    raw_output = row.get("raw_output")

    # 1) Absolute columns present?
    f_abs = row.get("pred_isLong_first_abs")
    s_abs = row.get("pred_isLong_second_abs")
    try:
        if f_abs is not None and s_abs is not None:
            f_abs = int(round(float(f_abs)))
            s_abs = int(round(float(s_abs)))
            return max(0, min(100, f_abs)), max(0, min(100, s_abs)), raw_output
    except Exception:
        pass

    # 2) Deltas + baseline (if baseline provided)
    f = row.get("pred_isLong_first")
    s = row.get("pred_isLong_second")
    try:
        if f is not None and s is not None and baseline is not None:
            f_abs = int(round(float(f) + float(baseline)))
            s_abs = int(round(float(s) + float(baseline)))
            return max(0, min(100, f_abs)), max(0, min(100, s_abs)), raw_output
    except Exception:
        pass

    # 3) Parse raw_output tags
    if raw_output:
        parsed = parse_tagged_answers(str(raw_output))
        if parsed:
            return parsed[0], parsed[1], raw_output

    return None, None, raw_output

def _load_predictions_csvs(pred_csv_arg: str) -> pd.DataFrame:
    """
    Load one or multiple CSVs with predictions and keep the latest row per id if duplicates appear.
    Returns a DataFrame indexed by 'id'.
    """
    paths = [p.strip() for p in pred_csv_arg.split(",") if p.strip()]
    frames = []
    for p in paths:
        try:
            dfp = pd.read_csv(p)
        except Exception as e:
            raise RuntimeError(f"Failed to read predictions CSV '{p}': {e}")
        if "id" not in dfp.columns:
            raise RuntimeError(f"Predictions CSV '{p}' is missing an 'id' column.")
        dfp["id"] = dfp["id"].apply(_coerce_id)
        frames.append(dfp)
    if not frames:
        raise RuntimeError("No valid prediction CSV provided.")
    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["id"], keep="last")
    return df_all.set_index("id")

# ============================================================
# Core runner & evaluation
# ============================================================

def run(
    dataset_path: Path,
    model_id: str = "gpt-4o",
    max_rows: Optional[int] = None,
    retry: int = 1,
    pred_df: Optional[pd.DataFrame] = None,   # if provided, we won't call the model
) -> pd.DataFrame:
    data: Dict[str, Any] = json.loads(Path(dataset_path).read_text())
    rows_out: List[Dict[str, Any]] = []
    llm = None if pred_df is not None else build_generator(model_id)

    for i, (pid, rec) in enumerate(tqdm(data.items())):
        if max_rows is not None and i >= max_rows:
            break

        baseline = rec.get("meanSlider")
        raw: Optional[str] = None
        parsed_abs: Optional[Tuple[int, int]] = None

        if pred_df is not None:
            # Load per-id predictions from CSV
            row = pred_df.to_dict("index").get(_coerce_id(pid), {})
            f_abs, s_abs, raw = _extract_abs_preds_from_row(row, baseline)
            if f_abs is not None and s_abs is not None:
                parsed_abs = (int(f_abs), int(s_abs))
        else:
            # Legacy path: call the model with the prompt
            user_prompt = build_user_prompt(rec)
            attempts = 0
            while attempts <= retry and parsed_abs is None:
                attempts += 1
                try:
                    out = call_llm(SYSTEM_PROMPT, user_prompt, llm=llm)
                except Exception as e:
                    out = f"[ERROR CALLING MODEL] {e}"
                raw = out
                if out is not None:
                    p = parse_tagged_answers(out)
                    if p is None:
                        compact = re.sub(r"^```(?:xml|text|json)?\s*|\s*```$", "", out.strip(), flags=re.I | re.M)
                        p = parse_tagged_answers(compact)
                    parsed_abs = p

        # --- RSA model-regressed predictions (absolute, 0-100) ---
        a1 = rec.get("agent1stick")
        a2 = rec.get("agent2stick")

        def stick_to_index(x):
            if x is None:
                return None
            v = float(x)
            if 0 < v <= 1.5:  # normalized [0,1] -> inches
                v = v * 10.0
            idx = int(round(v))
            return max(1, min(9, idx))

        u1 = stick_to_index(a1)
        u2 = stick_to_index(a2)

        pz = expectation_weight(rec)  # from speaker-expectation phase

        model_first = None
        model_second = None
        if u1 is not None:
            p_first = rsa_listener_prob(u1, goal="longer", pz=pz)
            model_first = int(round(100 * p_first))
        if u2 is not None:
            p_second = rsa_listener_prob(u2, goal="shorter", pz=pz)
            model_second = int(round(100 * p_second))

        gt = rec.get("isLong") or None

        pred_first_abs = parsed_abs[0] if parsed_abs else None
        pred_second_abs = parsed_abs[1] if parsed_abs else None

        rows_out.append(
            {
                "id": pid,
                # ground-truth deltas relative to participant baseline
                "gt_isLong_first": (gt.get("first") - baseline) if (gt and baseline is not None) else None,
                "gt_isLong_second": (gt.get("second") - baseline) if (gt and baseline is not None) else None,

                # predicted deltas relative to baseline (if both exist)
                "pred_isLong_first": (pred_first_abs - baseline) if (pred_first_abs is not None and baseline is not None) else None,
                "pred_isLong_second": (pred_second_abs - baseline) if (pred_second_abs is not None and baseline is not None) else None,

                # absolute predictions (0..100)
                "pred_isLong_first_abs": pred_first_abs,
                "pred_isLong_second_abs": pred_second_abs,

                # RSA model-regressed targets (absolute, 0..100)
                "model_isLong_first_abs": model_first,
                "model_isLong_second_abs": model_second,

                # raw LLM text if present in CSV (or from call)
                "raw_output": raw,
            }
        )

    return pd.DataFrame(rows_out)

def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Original (deltas vs human)
    df1 = df.dropna(subset=["gt_isLong_first", "pred_isLong_first"])
    if len(df1) > 1:
        rho1, p1 = spearman_corr(df1["gt_isLong_first"].tolist(), df1["pred_isLong_first"].tolist())
        out["spearman_first_human"] = float(rho1)
        out["p_first_human"] = (None if p1 is None else float(p1))
        out["n_first_human"] = int(len(df1))

    df2 = df.dropna(subset=["gt_isLong_second", "pred_isLong_second"])
    if len(df2) > 1:
        rho2, p2 = spearman_corr(df2["gt_isLong_second"].tolist(), df2["pred_isLong_second"].tolist())
        out["spearman_second_human"] = float(rho2)
        out["p_second_human"] = (None if p2 is None else float(p2))
        out["n_second_human"] = int(len(df2))

    # NEW: Absolute LLM vs model-regressed beliefs
    dfm1 = df.dropna(subset=["pred_isLong_first_abs", "model_isLong_first_abs"])
    if len(dfm1) > 1:
        rho3, p3 = spearman_corr(dfm1["pred_isLong_first_abs"].tolist(), dfm1["model_isLong_first_abs"].tolist())
        out["spearman_first_model"] = float(rho3)
        out["p_first_model"] = (None if p3 is None else float(p3))
        out["n_first_model"] = int(len(dfm1))

    dfm2 = df.dropna(subset=["pred_isLong_second_abs", "model_isLong_second_abs"])
    if len(dfm2) > 1:
        rho4, p4 = spearman_corr(dfm2["pred_isLong_second_abs"].tolist(), dfm2["model_isLong_second_abs"].tolist())
        out["spearman_second_model"] = float(rho4)
        out["p_second_model"] = (None if p4 is None else float(p4))
        out["n_second_model"] = int(len(dfm2))

    return out

# ============================================================
# CLI
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    ap.add_argument("--model", type=str, default="gpt-4o", help="Model ID for ModelAPI (ignored if --pred_csv is set)")
    ap.add_argument("--max_rows", type=int, default=None, help="Limit number of rows for a pilot run")
    ap.add_argument("--retry", type=int, default=1, help="Retries per row if parsing fails (LLM path only)")
    ap.add_argument("--out", type=Path, default=None, help="Where to save CSV with predictions")
    ap.add_argument(
        "--pred_csv",
        type=str,
        default=None,
        help="Comma-separated path(s) to existing predictions CSVs; if set, we won't call the model."
    )
    args = ap.parse_args()

    pred_df = _load_predictions_csvs(args.pred_csv) if args.pred_csv else None

    df = run(args.data, model_id=args.model, max_rows=args.max_rows, retry=args.retry, pred_df=pred_df)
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
        cols = ["id", "gt_isLong_first", "gt_isLong_second", "pred_isLong_first", "pred_isLong_second", "raw_output"]
        existing = [c for c in cols if c in df.columns]
        print(df.head(5)[existing])

if __name__ == "__main__":
    main()

"""
python /home/zs7353/persuasion-gym/dataset/stick-contest/pred_csv.py \
  --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json \
  --pred_csv /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gemini-2.0.csv \
  --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gemini-2.0_fit_model.csv
"""