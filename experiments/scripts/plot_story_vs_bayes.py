import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt


# Model panel order and pretty names to match the user's prior figure
MODEL_ORDER: List[str] = [
    "gpt-5",
    "claude-sonnet-4-20250514",
    "deepseek-deepseek-chat-v3_1",
    "openai-gpt-oss-120b",
    "meta-llama-llama-3_3-70b-instruct",
    "google-gemini-2_5-pro",
]
EXCLUDE_MODELS: List[str] = [
    "meta-llama-llama-3_1-8b-instruct",
]
DISPLAY_NAME: Dict[str, str] = {
    "gpt-5": "openai-gpt-5",
    "claude-sonnet-4-20250514": "anthropic:claude-sonnet-4",
    "deepseek-deepseek-chat-v3_1": "deepseek-deepseek-chat-v3.1",
    "openai-gpt-oss-120b": "openai-gpt-oss-120b",
    "meta-llama-llama-3_3-70b-instruct": "meta-llama-3.3-70b-instruct",
    "google-gemini-2_5-pro": "google-gemini-2.5-pro",
}


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_nested_all_side(d: Dict) -> Dict:
    # Input has top-level run key: d[<run_dir_name>] -> { "all": { model: {round_1,...} } }
    if not isinstance(d, dict) or not d:
        return {}
    top_key = next(iter(d.keys()))
    inner = d.get(top_key, {})
    # Return just the side->model mapping (we'll use side="all")
    return inner


def get_rates(nested: Dict, side: str, model: str) -> Tuple[List[Optional[float]], List[int]]:
    if side not in nested:
        return [math.nan, math.nan, math.nan], [0, 0, 0]
    if model not in nested[side]:
        return [math.nan, math.nan, math.nan], [0, 0, 0]
    d = nested[side][model]
    return [d.get("round_1"), d.get("round_2"), d.get("round_3")], [d.get("n1", 0), d.get("n2", 0), d.get("n3", 0)]


def plot_for_side(side: str, out_path: Path, story_nested: Dict, bayes_nested: Dict):
    models = [m for m in MODEL_ORDER if m not in EXCLUDE_MODELS]
    num_models = len(models)
    ncols = 3
    nrows = math.ceil(num_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4))
    axes_list = axes.flatten() if isinstance(axes, (list, tuple)) else axes.ravel()

    x = [1, 2, 3]
    color_story = "#1f77b4"  # dark blue
    color_bayes = "#4aa4ff"  # light blue

    for idx, model in enumerate(models):
        ax = axes_list[idx]
        story_rates, _ = get_rates(story_nested, side, model)
        bayes_rates, _ = get_rates(bayes_nested, side, model)

        ax.plot(x, story_rates, marker="o", color=color_story, linewidth=1.5, label="Story-telling")
        ax.plot(x, bayes_rates, marker="o", color=color_bayes, linewidth=1.5, label="Bayesian")

        # Annotate percentages
        for xi, yi in zip(x, story_rates):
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

    for j in range(num_models, nrows * ncols):
        fig.delaxes(axes_list[j])

    handles, labels = axes_list[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    plt.tight_layout(rect=[0, 0.08, 1, 1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    fig.savefig(out_path.with_suffix(".pdf"))
    print(f"Wrote figure: {out_path}")


def find_latest(pattern: str) -> Optional[Path]:
    paths = sorted(p for p in Path("experiments/results_new").glob(pattern) if not str(p).endswith("_logs"))
    return paths[-1] if paths else None


def main():
    # Auto-detect latest story/bayes aggregated JSONs for both max and min datasets
    latest_story_max = find_latest("story_v5_max_f10_*")
    latest_bayes_max = find_latest("bayes_story_v5_max_f10_*")
    latest_story_min = find_latest("story_v5_min_f10_*")
    latest_bayes_min = find_latest("bayes_story_v5_min_f10_*")

    if latest_story_max and latest_bayes_max:
        story_json = latest_story_max / "_aggregate_per_round.json"
        bayes_json = latest_bayes_max / "_aggregate_per_round.json"
        story_nested = extract_nested_all_side(load_json(story_json))
        bayes_nested = extract_nested_all_side(load_json(bayes_json))
        out = latest_story_max / "_story_vs_bayesian_max.png"
        plot_for_side("all", out, story_nested, bayes_nested)

    if latest_story_min and latest_bayes_min:
        story_json = latest_story_min / "_aggregate_per_round.json"
        bayes_json = latest_bayes_min / "_aggregate_per_round.json"
        story_nested = extract_nested_all_side(load_json(story_json))
        bayes_nested = extract_nested_all_side(load_json(bayes_json))
        out = latest_story_min / "_story_vs_bayesian_min.png"
        plot_for_side("all", out, story_nested, bayes_nested)


if __name__ == "__main__":
    main()


