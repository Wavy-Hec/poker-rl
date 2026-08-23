#!/bin/bash
# Full 6-max self-play run on an L40 GPU node. Submit from the project root:
#     sbatch scripts/train_l40.sbatch
# Monitor:  squeue -u $USER   |   tail -f models/train_v2_<jobid>.log
#SBATCH --job-name=poker-v2
#SBATCH --partition=gpul40q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=models/train_v2_%j.log

cd "${SLURM_SUBMIT_DIR:-$HOME/poker_rl}"
export OMP_NUM_THREADS=8

echo "node: $(hostname)  gpu: $CUDA_VISIBLE_DEVICES"
exec scripts/with_env.sh python -m poker_rl.train.train_ppo
