#!/bin/bash
# The full 6-max run on the cluster. From the project root:
#     mkdir -p models && sbatch scripts/train.sbatch     # the log goes into models/
#     tail -f models/train_v2_<jobid>.log
# Settings can be added at the end, for example: sbatch scripts/train.sbatch --total-timesteps 12000000
#SBATCH --job-name=poker-v2
#SBATCH --partition=kimq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=models/train_v2_%j.log

cd "${SLURM_SUBMIT_DIR:-$HOME/poker_rl}"
export OMP_NUM_THREADS=8

echo "node: $(hostname)  gpu: $CUDA_VISIBLE_DEVICES"
exec scripts/with_env.sh python -m poker_rl.train.train_ppo "$@"
