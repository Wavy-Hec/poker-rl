#!/bin/bash
# The full 6-max run on a Slurm cluster. From the project root:
#     mkdir -p models && sbatch scripts/train.sbatch     # the log goes into models/
#     tail -f models/train_v2_<jobid>.log
# If your cluster needs a partition, name it before the script: sbatch --partition=<name> scripts/train.sbatch
# Settings for the run go after it, for example: sbatch scripts/train.sbatch --total-timesteps 12000000
#SBATCH --job-name=poker-v2
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=models/train_v2_%j.log

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1

echo "node: $(hostname)"
exec scripts/with_env.sh python -m poker_rl.train.train_ppo "$@"
