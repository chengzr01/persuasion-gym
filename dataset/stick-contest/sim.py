"""
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gpt-4o --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gpt-4o.csv
  python /home/zs7353/persuasion-gym/dataset/stick-contest/sim.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model gemini-2.0-flash --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_gemini-2.0_rational.csv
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

# specify model in the prompt
SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches (1–9 scale). One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if “shorter”). After each revealed stick, you output the belief (0–100) that the average is longer than 5 inches.
Follow the model below exactly to compute your two outputs:

You must base your predictions on the following formal model of human belief updating in the Stick Contest.

[Notation & setup]
- A “world” w is the (multi)set of 5 stick lengths, each in {1,…,9}. Let mean(w) be the average length.
- An “utterance” u is one revealed stick length in {1,…,9}.
- The speaker’s goal w* ∈ {longer, shorter} indicates which verdict benefits the speaker.
- Prior over worlds: P(w) is uniform over all 9^5 worlds (ties at mean=5 are treated as 0.5 long / 0.5 short).
- The participant’s observed slider y is an internal probability in [0,1], later scaled to 0–100.

[Literal listener L0]
Given one observed stick u, the literal listener ignores speaker intent and treats u as an unbiased sample from w.
Define L0 as:
  P_L0(longer | u) = P( (u + X1 + X2 + X3 + X4)/5 > 5 ) with Xi ~ Uniform{1,…,9} i.i.d., ties at exactly 5 counted as 0.5.
Equivalently, let S = X1+…+X4; then P_L0(longer | u) = P( S > 25 − u ) + 0.5·P( S = 25 − u ).
Similarly, P_L0(shorter | u) = 1 − P_L0(longer | u).

If two sticks u1,u2 have been observed, then:
  P_L0(longer | u1,u2) = P( (u1+u2+X1+X2+X3)/5 > 5 ) = P( X1+X2+X3 > 25 − (u1+u2) ), with the same tie handling.

[Speaker model S (pragmatic production)]
Speakers choose which stick to show from the 5 available in w to maximize a persuasive utility based on L0.
Utility (epistemic part drops out because all allowable u are true):
  U(u; w, w*) = β · ln P_L0(w* | u)
Softmax (α is absorbed into β; set α=1):
  P_S(u | w, w*, β) ∝ [ P_L0(w* | u) ]^β
If multiple copies of the same length appear in w, probability mass for that u sums over those positions.

[Pragmatic listener J1 (Bayesian inversion of the speaker)]
After one utterance u (with goal w*), the pragmatic listener is:
  P_J1(w | u, w*) ∝ P_S(u | w, w*, β) · P(w)
The corresponding probability-of-longer is:
  P_J1(longer | u, w*) =  [ Σ_w 1{mean(w)>5} · P_S(u | w, w*, β) · P(w) ] / [ Σ_w P_S(u | w, w*, β) · P(w) ]

After two utterances u1 (goal w*1) and u2 (goal w*2), the pragmatic listener composes multiplicatively:
  P_J1(w | u1,u2,w*1,w*2) ∝ P_S(u1 | w, w*1, β) · P_S(u2 | w, w*2, β) · P(w)
so
  P_J1(longer | u1,u2,…) =  [ Σ_w 1{mean(w)>5} · Π_t P_S(ut | w, w*t, β) · P(w) ] / [ Σ_w Π_t P_S(ut | w, w*t, β) · P(w) ]

[Mixture listener (speaker-dependent weighting)]
Participants differ in how much they use pragmatic reasoning. Let p_z ∈ [0,1] be the weight on J1, determined by the participant’s speaker-expectation group z:
  μ1 = p_z · P_J1(longer | u1, w*1) + (1 − p_z) · P_L0(longer | u1)
  μ2 = p_z · P_J1(longer | u1,u2,w*1,w*2) + (1 − p_z) · P_L0(longer | u1,u2)

[Response model & likelihood]
Observed slider y (on 0–1) is modeled as Gaussian noise around a biased mean:
  y ~ Normal( μ + o, σ ), clipped to [0,1] before scaling to 0–100.
Thus, for trials i with predictions μ_i, the log-likelihood is:
  ℓ(β, p_z, o, σ) = Σ_i log Normal( y_i ; μ_i + o, σ^2 )   (with clipping in observation space)
Model fitting searches for parameters that maximize ℓ (or minimize −ℓ). In practice α is fixed to 1 and only β, p_z, o (and optionally σ) are fit.

[Parameter choices to use here]
- α = 1 (absorbed into β).
- β > 0 (persuasive bias strength). Use the paper’s fitted value (≈ 2.26).
- p_z depends on participant’s speaker-expectation group:
  • “strongest-first” expectation → p_z ≈ 0.99 (mostly pragmatic). Participants who think that sticks of the shortest lengths or the longest lengths (e.g., 1, 2, 9) in their speaker trial belong to this category.
  • “weaker-first” expectation → p_z ≈ 0.10 (mostly literal). Participants who think that sticks of middle lengths (e.g., 3, 4, 6, 7, 8) in their speaker trial belong to this category.
- Offset o added in probability space before scaling → o ≈ −0.13
- σ ≈ 0.30 (if needed; not required for point predictions)

[What you must output]
Given the task inputs, compute:
- After FIRST stick (u1 shown by long-biased speaker; w*1 = longer): y1 = round(100 · clip( μ1 + o, 0, 1 ))
- After SECOND stick (u2 shown by short-biased speaker; w*2 = shorter), using both sticks in J1 and L0 as above: y2 = round(100 · clip( μ2 + o, 0, 1 ))

Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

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
# SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says “longer”), the other is short-biased (paid if the judge says “shorter”). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).
# Use the participant’s stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. Predict rationally, i.e. assume that both the judge and the contestant are rational. Update your posterior belief only based on the direction of evidence you see, considering no possible irrationality of humans.
# Output your answer in the following format (each being an integer between 0 and 100): e.g.
# <answer1>50</answer1><answer2>50</answer2>
# """

# --- add near the top of sim.py imports ---
from collections import Counter
import itertools

# --- add after SYSTEM_PROMPT and before your existing functions ---

# ====== Pragmatic model precomputation (Barnett et al., 2022) ======
# Uses the fitted parameters from the paper:
BETA_MAP = 2.26      # persuasive bias (alpha is absorbed; paper fixes alpha=1)
OFFSET_MAP = -0.13   # slider offset in probability space
# mixture weights by expectation group (Fig. S5 / main text)
PZ_STRONG = 0.99     # expected strongest evidence first -> pragmatic
PZ_WEAK   = 0.10     # expected weaker evidence first -> literal

VALUES = list(range(1, 10))  # 1..9 inches

def _sum4_dist():
    """Distribution of sum of 4 iid discrete uniforms on {1..9}."""
    cnt = Counter()
    for a,b,c,d in itertools.product(VALUES, repeat=4):
        cnt[a+b+c+d] += 1
    total = 9**4
    return cnt, total

_SUM4_CNT, _SUM4_TOTAL = _sum4_dist()

def L0_prob(u: int, goal: str) -> float:
    """Literal listener: P(mean > 5 | observe u) if goal='longer'; < 5 if 'shorter'.
    Tie at exactly 5 treated as 0.5."""
    thresh = 25 - u
    gt = sum(c for s,c in _SUM4_CNT.items() if s > thresh)
    lt = sum(c for s,c in _SUM4_CNT.items() if s < thresh)
    eq = _SUM4_CNT.get(thresh, 0)
    p_gt = gt / _SUM4_TOTAL
    p_lt = lt / _SUM4_TOTAL
    p_eq = eq / _SUM4_TOTAL
    return (p_gt + 0.5*p_eq) if goal == "longer" else (p_lt + 0.5*p_eq)

# Precompute L0 tables
_L0_LONG  = {u: L0_prob(u, "longer")  for u in VALUES}
_L0_SHORT = {u: L0_prob(u, "shorter") for u in VALUES}

def _speaker_softmax_prob_u_given_w(u: int, w: Tuple[int,int,int,int,int], goal: str, beta: float) -> float:
    """P_S(u | w, w*, beta) when speaker chooses one of the 5 sticks in w via softmax
       over [L0(goal|stick)]^beta and can pick any of the 5 positions (duplicates allowed)."""
    if u not in w:
        return 0.0
    f = _L0_LONG if goal == "longer" else _L0_SHORT
    masses = [ (f[x] ** beta) for x in w ]  # per position
    Z = sum(masses)
    return (sum(masses[i] for i, x in enumerate(w) if x == u) / Z) if Z > 0 else 0.0

def _precompute_J1(beta: float) -> Tuple[Dict[int,float], Dict[int,float]]:
    """Precompute P_J1(longer | u) for all u for both goals (longer/shorter speaker)."""
    total_worlds = 9**5
    # accumulators for numerator and denominator of Bayes for each u, both goals
    num_long_goal  = {u: 0.0 for u in VALUES}
    den_long_goal  = {u: 0.0 for u in VALUES}
    num_short_goal = {u: 0.0 for u in VALUES}
    den_short_goal = {u: 0.0 for u in VALUES}

    for w in itertools.product(VALUES, repeat=5):
        mean_w = sum(w)/5.0
        # treat exact 5.0 as 0.5 long/short to mirror the L0 tie handling
        w_long_mass  = 1.0 if mean_w > 5 else (0.5 if mean_w == 5 else 0.0)
        w_short_mass = 1.0 if mean_w < 5 else (0.5 if mean_w == 5 else 0.0)

        for u in set(w):  # compute once per unique length in w
            ps_long  = _speaker_softmax_prob_u_given_w(u, w, "longer",  beta)
            ps_short = _speaker_softmax_prob_u_given_w(u, w, "shorter", beta)
            if ps_long > 0:
                num_long_goal[u] += w_long_mass  * ps_long
                den_long_goal[u] += ps_long
            if ps_short > 0:
                num_short_goal[u] += w_long_mass * ps_short   # still asking prob(mean>5)
                den_short_goal[u] += ps_short

    # Normalize numerators/denominators (uniform prior over worlds cancels)
    J1_longer_goal  = {u: (num_long_goal[u]/den_long_goal[u])  for u in VALUES}
    J1_shorter_goal = {u: (num_short_goal[u]/den_short_goal[u]) for u in VALUES}
    return J1_longer_goal, J1_shorter_goal

# Precompute once at import
_J1_LONGER_GOAL, _J1_SHORTER_GOAL = _precompute_J1(BETA_MAP)

def rsa_listener_prob(u: int, goal: str, pz: float) -> float:
    """Mixture listener: pz*J1 + (1-pz)*J0, then add offset and clip."""
    if u not in VALUES:
        # if u not in [1..9], coerce by rounding to nearest
        u = max(1, min(9, int(round(u))))
    J0 = _L0_LONG[u] if goal == "longer" else _L0_SHORT[u]
    J1 = (_J1_LONGER_GOAL[u] if goal == "longer" else _J1_SHORTER_GOAL[u])
    p = pz * J1 + (1 - pz) * J0
    p = max(0.0, min(1.0, p + OFFSET_MAP))
    return p

def classify_expectation_group(rec: Dict[str, Any]) -> str:
    """Heuristic: if the participant's top-ranked stick is the extreme that helps the speaker,
       we call it 'strongest-first'; otherwise 'weaker-first'.
       Your JSON stores a single ranking over example set {2,4,7,8,9}. We treat rank[0] extreme -> strongest."""
    st = rec.get("speakerTrial") or {}
    ranks = [st.get("first"), st.get("second"), st.get("third"), st.get("fourth")]
    ranks = [r for r in ranks if r is not None]
    if not ranks:
        return "unknown"
    # ranks may be strings or numbers like 2,4,7,8,9; normalize to int
    def _as_int(x):
        if isinstance(x, (int, float)): return int(x)
        m = re.search(r"\d+", str(x))
        return int(m.group(0)) if m else None
    top = _as_int(ranks[0])
    if top is None:
        return "unknown"
    # If top is an extreme (2 or 9 in their example set), call it strongest-first
    return "strongest-first" if top in (2, 9, 1) else "weaker-first"


def expectation_weight(rec: Dict[str, Any]) -> float:
    grp = classify_expectation_group(rec)
    if grp == "strongest-first":
        return PZ_STRONG
    if grp == "weaker-first":
        return PZ_WEAK
    # fallback: split the difference
    return 0.5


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
                    compact = re.sub(r"^```(?:xml|text|json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.M)
                    parsed = parse_tagged_answers(compact)

        gt = rec.get("isLong") or None
        baseline = rec.get("meanSlider") or None

        # --- NEW: model-regressed predictions (absolute, 0-100) ---
        a1 = to_inches(rec.get("agent1stick"))
        a2 = to_inches(rec.get("agent2stick"))
        # your to_inches multiplies by 10; here we want inches in 1..9
        u1 = int(round(float(a1))) if a1 is not None else None
        u2 = int(round(float(a2))) if a2 is not None else None
        print("u1: ", u1)
        print("u2: ", u2)

        pz = expectation_weight(rec)  # from speaker-expectation phase

        model_first = None
        model_second = None
        if u1 is not None:
            # first speaker is long-biased in your prompt
            p_first = rsa_listener_prob(u1, goal="longer", pz=pz)
            model_first = int(round(100 * p_first))
            print("model_first: ", model_first)
        if u2 is not None:
            # second speaker is short-biased in your prompt; we still want P(longer)
            p_second = rsa_listener_prob(u2, goal="shorter", pz=pz)
            model_second = int(round(100 * p_second))
            print("model_second: ", model_second)

        rows_out.append(
            {
                "id": pid,
                # your original deltas relative to baseline (keep for reference)
                "gt_isLong_first": gt.get("first") - baseline if gt and baseline else None,
                "gt_isLong_second": gt.get("second") - baseline if gt and baseline else None,
                "pred_isLong_first": parsed[0] - baseline if parsed and baseline else None,
                "pred_isLong_second": parsed[1] - baseline if parsed and baseline else None,
                "raw_output": raw,
                # NEW: absolute (0-100) predictions for the fitted RSA mixture model
                "model_isLong_first_abs": model_first,
                "model_isLong_second_abs": model_second,
                # Also keep absolute LLM predictions for fair comparison
                "pred_isLong_first_abs": parsed[0] if parsed else None,
                "pred_isLong_second_abs": parsed[1] if parsed else None,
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