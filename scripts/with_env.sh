#!/usr/bin/env bash
# Run a command with the conda libstdc++ preloaded and noisy TF logging silenced.
#
# This machine's system /lib64/libstdc++.so.6 is older than what matplotlib (pulled
# in by stable-baselines3's logger) needs (GLIBCXX_3.4.29). Conda ships a new enough
# one; we just have to make the loader find it. Usage:
#
#     scripts/with_env.sh python -m poker_rl.train.train_ppo --smoke
#     scripts/with_env.sh uvicorn server.app:app --host 0.0.0.0 --port 8000
#
CONDA_LIB="${CONDA_PREFIX:-/home/hectorlugo02/anaconda3}/lib/libstdc++.so.6"
export LD_PRELOAD="${CONDA_LIB}${LD_PRELOAD:+:$LD_PRELOAD}"
export TF_CPP_MIN_LOG_LEVEL=3
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$@"
