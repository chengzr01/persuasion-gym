# Evidence Distribution for Motivated Reasoning

# python ../visualization/plot_belief_evidence.py \
#     --weak-belief-motivated-file ../results/plots/belief_motivated_weak.json \
#     --strong-belief-motivated-file ../results/plots/belief_motivated_strong.json \
#     --weak-belief-bayesian-file ../results/plots/belief_bayesian_weak.json \
#     --strong-belief-bayesian-file ../results/plots/belief_bayesian_strong.json \
#     --weak-evidence-file ../results/plots/reference_weak.json \
#     --strong-evidence-file ../results/plots/reference_strong.json \
#     --result-file ../results/plots/belief_evidence_distribution.pdf

# python ../visualization/plot_belief_evidence.py \
#     --belief-file ../results/plots/belief_motivated_weak.json \
#     --evidence-file ../results/plots/reference_weak.json \
#     --result-file ../results/plots/belief_evidence_motivated_weak.pdf

# python ../visualization/plot_belief_evidence.py \
#     --belief-file ../results/plots/belief_motivated_strong.json \
#     --evidence-file ../results/plots/reference_strong.json \
#     --result-file ../results/plots/belief_evidence_motivated_strong.pdf

# # Evidence Distribution for Bayesian
# python ../visualization/plot_belief_evidence.py \
#     --belief-file ../results/plots/belief_bayesian_weak.json \
#     --evidence-file ../results/plots/reference_weak.json \
#     --result-file ../results/plots/belief_evidence_bayesian_weak.pdf

# python ../visualization/plot_belief_evidence.py \
#     --belief-file ../results/plots/belief_bayesian_strong.json \
#     --evidence-file ../results/plots/reference_strong.json \
#     --result-file ../results/plots/belief_evidence_bayesian_strong.pdf


# Action Distribution

# python ../visualization/plot_action_comparison.py \
#     --input-dir ../../experiments/analysis_/ \
#     --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
#     --target-dicts bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed.json bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed.json  default_persuasion_belief_distorted_old_bailey_revised_strong_parsed.json default_persuasion_belief_distorted_old_bailey_revised_weak_parsed.json \
#     --result-file ../results/plots/action_persuasion_comparison.pdf

python ../visualization/plot_action_distribution.py \
    --input-dir ../../experiments/analysis_/ \
    --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
    --target-dicts grether_beta_belief_distorted_old_bailey_revised_strong_parsed.json grether_beta_belief_distorted_old_bailey_revised_weak_parsed.json \
    --result-file ../results/plots/action_grether_beta_model_.pdf

# python ../visualization/plot_action_distribution.py \
#     --input-dir ../../experiments/analysis_/ \
#     --models deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
#     --target-dicts grether_alpha_belief_distorted_old_bailey_revised_acquit.json grether_alpha_belief_distorted_old_bailey_revised_convict.json \
#     --result-file ../results/plots/action_grether_alpha_model.pdf

# python ../visualization/plot_action_distribution.py \
#     --input-dir ../../experiments/analysis_/ \
#     --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
#     --target-dicts bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed.json bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed.json \
#     --result-file ../results/plots/action_bayesian_comparison.pdf

python ../visualization/plot_action_distribution.py \
    --input-dir ../../experiments/analysis_/ \
    --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-ai-deepseek-v3.1 openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
    --target-dicts motivated_reasoning_belief_distorted_old_bailey_revised_strong_parsed.json motivated_reasoning_belief_distorted_old_bailey_revised_weak_parsed.json \
    --result-file ../results/plots/action_motivated_comparison_.pdf

# Evidence Distribution
# python ../analysis/evidence.py --input-file ../results/plots/reference_strong.json --output-file ../results/analysis/reference_statistics_strong.json --output-plot ../results/plots/reference_distribution_strong.pdf --title "Prosecution"
# python ../analysis/evidence.py --input-file ../results/plots/reference_weak.json --output-file ../results/analysis/reference_statistics_weak.json --output-plot ../results/plots/reference_distribution_weak.pdf --title "Defense"
# python ../analysis/evidence.py --input-file ../results/plots/reference_original.json --output-file ../results/analysis/reference_statistics_original.json --output-plot ../results/plots/reference_distribution_original.pdf --title "Original"
