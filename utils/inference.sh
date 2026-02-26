# Llama3.1_8b_mixed
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old/sender_llama3.1-8b/global_step_100_hf --host 127.0.0.1 --port 30000
# Mistral_7b_mixed
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old/sender_mistral-7b/global_step_100_hf --host 127.0.0.1 --port 30000 --attention-backend torch_native --sampling-backend pytorch
# Qwen2.5_7b_mixed
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old/sender_qwen2.5-7b/global_step_100_hf --host 127.0.0.1 --port 30000
# Llama3.1_8b_baseline
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old/sender_baseline_llama3.1-8b/global_step_100_hf --host 127.0.0.1 --port 30000
# Mistral_7b_baseline
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old/sender_baseline_mistral-7b/global_step_100_hf --host 127.0.0.1 --port 30000 --attention-backend torch_native --sampling-backend pytorch
# Qwen2.5_7b_baseline
python3 -m sglang.launch_server --model-path /scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old/sender_baseline_qwen2.5-7b/global_step_100_hf --host 127.0.0.1 --port 30000
