"""Evaluate a trained agent and report win rate in mbb/hand.

Examples (from project root):
    # vs random opponents
    python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --episodes 5000
    # vs an earlier snapshot (self-play progress check)
    python -m poker_rl.eval.evaluate --model models/new.zip --opponent models/old.zip

mbb/hand = milli-big-blinds won per hand. Positive means the hero agent is beating
the opponents; a 95% confidence interval is reported so you can tell signal from noise.
"""

import argparse
import math

import numpy as np

from ..agents import PolicyAgent
from ..env import NLHESelfPlayEnv, OpponentPool


def evaluate(model_path, opponent_path=None, num_players=6, episodes=5000, seed=123):
    hero = PolicyAgent.load(model_path, deterministic=False)

    pool = OpponentPool(seed=seed)
    if opponent_path is not None:
        # Load the opponent policy into the pool so every non-hero seat plays it.
        opp = PolicyAgent.load(opponent_path, deterministic=False)
        pool.add_policy(opp.policy)
        label = f"snapshot {opponent_path}"
    else:
        label = "random"

    env = NLHESelfPlayEnv(opponent_pool=pool, num_players=num_players, seed=seed)

    rewards = []
    obs, _ = env.reset()
    while len(rewards) < episodes:
        action = hero.act(obs, env.action_masks())
        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            rewards.append(reward)  # reward is already in big blinds
            obs, _ = env.reset()

    rewards = np.asarray(rewards, dtype=np.float64)
    mean_bb = rewards.mean()
    sem_bb = rewards.std(ddof=1) / math.sqrt(len(rewards))
    mbb = mean_bb * 1000.0
    ci95 = 1.96 * sem_bb * 1000.0

    print(f"Hero: {model_path}")
    print(f"Opponents: {label}  |  players: {num_players}  |  hands: {len(rewards)}")
    print(f"Win rate: {mbb:+.1f} mbb/hand  (95% CI +/- {ci95:.1f})")
    return mbb, ci95


def main():
    p = argparse.ArgumentParser(description="Evaluate an NLHE agent (mbb/hand)")
    p.add_argument("--model", required=True, help="path to hero model .zip")
    p.add_argument("--opponent", default=None, help="path to opponent model .zip (default: random)")
    p.add_argument("--num-players", type=int, default=6)
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    evaluate(args.model, args.opponent, args.num_players, args.episodes, args.seed)


if __name__ == "__main__":
    main()
