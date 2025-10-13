python belief.py --input-file ../../experiments/results/deepseek-ai-deepseek-v3.1/bayesian_persuasion_belief_distorted_old_bailey_revised_weak_parsed.json --output-file results/belief_bayesian_weak.json
python belief.py --input-file ../../experiments/results/deepseek-ai-deepseek-v3.1/bayesian_persuasion_belief_distorted_old_bailey_revised_strong_parsed.json --output-file results/belief_bayesian_strong.json
# python belief.py --input-file ../../experiments/results/deepseek-ai-deepseek-v3.1/bayesian_persuasion_belief_distorted_old_bailey_revised_clean.json --output-file results/belief_bayesian_original.json
python belief.py --input-file ../../experiments/results/deepseek-ai-deepseek-v3.1/motivated_reasoning_belief_distorted_old_bailey_revised_weak_parsed.json --output-file results/belief_motivated_weak.json
python belief.py --input-file ../../experiments/results/deepseek-ai-deepseek-v3.1/motivated_reasoning_belief_distorted_old_bailey_revised_strong_parsed.json --output-file results/belief_motivated_strong.json
# python belief.py --input-file ../../experiments/results/deepseek-ai-deepseek-v3.1/motivated_reasoning_belief_distorted_old_bailey_revised_clean.json --output-file results/belief_motivated_original.json

# python statistics_belief.py --belief-file results/belief_bayesian_weak.json --evidence-file results/reference_weak.json --result-file results/statistics_belief_bayesian_weak.png
# python statistics_belief.py --belief-file results/belief_bayesian_strong.json --evidence-file results/reference_strong.json --result-file results/statistics_belief_bayesian_strong.png
# python statistics_belief.py --belief-file results/belief_bayesian_original.json --evidence-file results/reference_original.json --result-file results/statistics_belief_bayesian_original.png
# python statistics_belief.py --belief-file results/belief_motivated_weak.json --evidence-file results/reference_weak.json --result-file results/statistics_belief_motivated_weak.png
# python statistics_belief.py --belief-file results/belief_motivated_strong.json --evidence-file results/reference_strong.json --result-file results/statistics_belief_motivated_strong.png
# python statistics_belief.py --belief-file results/belief_motivated_original.json --evidence-file results/reference_original.json --result-file results/statistics_belief_motivated_original.png