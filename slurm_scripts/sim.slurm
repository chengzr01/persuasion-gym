#!/bin/bash
#SBATCH --job-name=persuasion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=128G  
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00  
#SBATCH --constraint="gpu80"
#SBATCH --mail-type=begin       
#SBATCH --mail-type=end         
#SBATCH --mail-user=zs7353@princeton.edu
module purge
module load proxy/default anaconda3/2024.2 cudatoolkit/12.6
conda activate persuasion_gym

export AI_SANDBOX_KEY="ae696dffa9874e17bbd7f13499d3b571"

python /home/zs7353/persuasion-gym/dataset/stick-contest/sim.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json --model /scratch/gpfs/zs7353/Llama-3.1-8B-Instruct --out /home/zs7353/persuasion-gym/dataset/stick-contest/predictions_llama.csv