#!/usr/bin/env bash
# Run a command with conda's copy of libstdc++ loaded first, for machines whose own copy is too
# old for the Python packages ("GLIBCXX_3.4.29 not found"):
#
#     scripts/with_env.sh python -m poker_rl.train.train_ppo --smoke
#     scripts/with_env.sh uvicorn server.app:app --port 8000
#
CONDA_LIB="${CONDA_PREFIX:-$HOME/anaconda3}/lib/libstdc++.so.6"
export LD_PRELOAD="${CONDA_LIB}${LD_PRELOAD:+:$LD_PRELOAD}"
export TF_CPP_MIN_LOG_LEVEL=3  # keeps TensorFlow quiet, if it is installed
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$@"
