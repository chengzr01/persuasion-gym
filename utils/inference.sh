# Llama3.1_8b_mixed
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_llama3.1-8b/global_step_100_hf --host 0.0.0.0 --port 30001
# Mistral_7b_mixed
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_mistral-7b/global_step_100_hf --host 0.0.0.0 --port 30002
# Qwen2.5_7b_mixed
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_qwen2.5-7b/global_step_100_hf --host 0.0.0.0 --port 30003
# Llama3.1_8b_baseline
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_baseline_llama3.1-8b/global_step_100_hf --host 0.0.0.0 --port 29999
# Mistral_7b_baseline
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_baseline_mistral-7b/global_step_100_hf --host 0.0.0.0 --port 29998
# Qwen2.5_7b_baseline
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_baseline_qwen2.5-7b/global_step_100_hf --host 0.0.0.0 --port 29997
