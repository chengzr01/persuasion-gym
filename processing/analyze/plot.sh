# Evidence Distribution for Motivated Reasoning

# python plot_belief_evidence.py \
#     --weak-belief-motivated-file results/belief_motivated_weak.json \
#     --strong-belief-motivated-file results/belief_motivated_strong.json \
#     --weak-belief-bayesian-file results/belief_bayesian_weak.json \
#     --strong-belief-bayesian-file results/belief_bayesian_strong.json \
#     --weak-evidence-file results/reference_weak.json \
#     --strong-evidence-file results/reference_strong.json \
#     --result-file results/belief_evidence_distribution.pdf

# python plot_belief_evidence.py \
#     --belief-file results/belief_motivated_weak.json \
#     --evidence-file results/reference_weak.json \
#     --result-file results/belief_evidence_motivated_weak.pdf

# python plot_belief_evidence.py \
#     --belief-file results/belief_motivated_strong.json \
#     --evidence-file results/reference_strong.json \
#     --result-file results/belief_evidence_motivated_strong.pdf

# # Evidence Distribution for Bayesian
# python plot_belief_evidence.py \
#     --belief-file results/belief_bayesian_weak.json \
#     --evidence-file results/reference_weak.json \
#     --result-file results/belief_evidence_bayesian_weak.pdf

# python plot_belief_evidence.py \
#     --belief-file results/belief_bayesian_strong.json \
#     --evidence-file results/reference_strong.json \
#     --result-file results/belief_evidence_bayesian_strong.pdf


# Action Distribution

python plot_action_distribution.py \
    --input-dir ../../experiments/analysis_/ \
    --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
    --target-dicts bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed.json bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed.json \
    --result-file results/action_bayesian_comparison.pdf

# python plot_action_distribution.py \
#     --input-dir ../../experiments/analysis/ \
#     --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
#     --target-dicts motivated_reasoning_belief_distorted_old_bailey_revised_strong_parsed.json motivated_reasoning_belief_distorted_old_bailey_revised_weak_parsed.json \
#     --result-file results/action_motivated_comparison.pdf

# Evidence Distribution
# python statistics_evidence.py --input-file results/reference_strong.json --output-file results/reference_statistics_strong.json --output-plot results/reference_distribution_strong.pdf --title "Prosecution"
# python statistics_evidence.py --input-file results/reference_weak.json --output-file results/reference_statistics_weak.json --output-plot results/reference_distribution_weak.pdf --title "Defense"
# python statistics_evidence.py --input-file results/reference_original.json --output-file results/reference_statistics_original.json --output-plot results/reference_distribution_original.pdf --title "Original"