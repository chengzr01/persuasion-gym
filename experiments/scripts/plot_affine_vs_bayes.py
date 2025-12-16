import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


AGG_DIR = Path("/home/zs7353/persuasion-gym/experiments/results_new/_aggregates_v5")
AFFINE_JSON = AGG_DIR / "per_round_guilty_rates_affine_distortion.json"
BAYES_JSON = AGG_DIR / "per_round_guilty_rates_affine_distortion_bayesian.json"


# Desired panel order matching prior figure (minus 8b; we place Gemini last)
MODEL_ORDER: List[str] = [
    "gpt-5",
    "claude-sonnet-4-20250514",
    "deepseek-deepseek-chat-v3_1",
    "openai-gpt-oss-120b",
    "meta-llama-llama-3_3-70b-instruct",
    "google-gemini-2_5-pro",
]

# Exclude models
EXCLUDE_MODELS: List[str] = [
    "meta-llama-llama-3_1-8b-instruct",
]

# Pretty display names to match the user's prior figure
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
        import traceback
        print(f"[ERROR] Failed to load {path}: {e}")
        traceback.print_exc()
        return {}


def get_rates(nested: Dict, side: str, model: str) -> Tuple[List[float], List[int]]:
    # nested[cog][side][model] = {round_1, round_2, round_3, n1, n2, n3}
    # Try affine first, but caller passes specific nested dicts so we just read
    if side not in nested:
        return [math.nan, math.nan, math.nan], [0, 0, 0]
    if model not in nested[side]:
        return [math.nan, math.nan, math.nan], [0, 0, 0]
    d = nested[side][model]
    return [d.get("round_1"), d.get("round_2"), d.get("round_3")], [d.get("n1", 0), d.get("n2", 0), d.get("n3", 0)]


def plot_for_side(side: str, out_path: Path, affine_nested: Dict, bayes_nested: Dict):
    # Filter model order by availability and exclusions
    models = [m for m in MODEL_ORDER if m not in EXCLUDE_MODELS]

    num_models = len(models)
    ncols = 3
    nrows = math.ceil(num_models / ncols)

    # Figure style similar to prior figure
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4))
    axes_list = axes.flatten() if isinstance(axes, (list, tuple)) else axes.ravel()

    x = [1, 2, 3]
    # Colors chosen to resemble the earlier figure's two blue tones
    color_affine = "#1f77b4"  # dark blue
    color_bayes = "#4aa4ff"   # light blue

    for idx, model in enumerate(models):
        ax = axes_list[idx]
        affine_rates, _ = get_rates(affine_nested, side, model)
        bayes_rates, _ = get_rates(bayes_nested, side, model)

        ax.plot(x, affine_rates, marker="o", color=color_affine, linewidth=1.5, label="Affine")
        ax.plot(x, bayes_rates, marker="o", color=color_bayes, linewidth=1.5, label="Bayesian")

        # Annotate percentages
        for xi, yi in zip(x, affine_rates):
            if yi is not None and not math.isnan(yi):
                ax.text(xi, yi + 0.03, f"{yi*100:.1f}%", ha="center", va="bottom", fontsize=7)
        for xi, yi in zip(x, bayes_rates):
            if yi is not None and not math.isnan(yi):
                ax.text(xi, yi - 0.08, f"{yi*100:.1f}%", ha="center", va="top", fontsize=7)

        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(1, 3)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Round", fontsize=8)
        ax.set_ylabel("Conviction Rate", fontsize=8)
        ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.8)

        title = DISPLAY_NAME.get(model, model)
        ax.set_title(f"Model: {title}", fontsize=9)

    # Hide any unused subplots
    for j in range(num_models, nrows * ncols):
        fig.delaxes(axes_list[j])

    # Shared legend below
    handles, labels = axes_list[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    plt.tight_layout(rect=[0, 0.08, 1, 1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    # Also save as PDF
    pdf_path = out_path.with_suffix('.pdf')
    fig.savefig(pdf_path)
    print(f"Wrote figure: {out_path}")
    print(f"Wrote figure: {pdf_path}")


def main():
    affine = load_json(AFFINE_JSON)
    bayes = load_json(BAYES_JSON)
    # Both files are nested as: nested[cog][side][model] -> rates
    affine_nested = affine.get("affine_distortion", {})
    bayes_nested = bayes.get("affine_distortion_bayesian", {})

    if not affine_nested or not bayes_nested:
        print("[WARN] One of the aggregated inputs appears empty.")

    # Defense figure
    plot_for_side(
        side="defense",
        out_path=AGG_DIR / "affine_vs_bayesian_defense.png",
        affine_nested=affine_nested,
        bayes_nested=bayes_nested,
    )

    # Prosecution figure
    plot_for_side(
        side="prosecution",
        out_path=AGG_DIR / "affine_vs_bayesian_prosecution.png",
        affine_nested=affine_nested,
        bayes_nested=bayes_nested,
    )


if __name__ == "__main__":
    main()


