"""Measure a checkpoint's win rate in thousandths of a big blind per hand (mbb/hand).

    python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip            # against random players
    python -m poker_rl.eval.evaluate --model models/new.zip --opponent models/old.zip
"""

import argparse
import math

import numpy as np

from ..agents import PolicyAgent
from ..env import NLHESelfPlayEnv, OpponentPool


def evaluate(model_path, opponent_path=None, num_players=6, episodes=5000, seed=123):
    hero = PolicyAgent.load(model_path)
    opponent = PolicyAgent.load(opponent_path) if opponent_path is not None else None
    mbb, ci95 = win_rate(hero, opponent, num_players, episodes, seed)

    print(f"Hero: {model_path}")
    print(f"Opponents: {opponent_path or 'random'}  |  players: {num_players}  |  hands: {episodes}")
    print(f"Win rate: {mbb:+.1f} mbb/hand  (95% CI +/- {ci95:.1f})")
    return mbb, ci95


def win_rate(hero, opponent, num_players, episodes, seed):
    """Seat `hero` with copies of `opponent`, or with random players if that is None.

    Returns its average win in mbb/hand and how far that can be off (95% confidence).
    """
    pool = OpponentPool(seed=seed)
    if opponent is not None:
        pool.add(opponent)
    env = NLHESelfPlayEnv(opponent_pool=pool, num_players=num_players, seed=seed)
    rng = np.random.default_rng([seed, 1])  # other random numbers than the opponents get

    rewards = []
    obs, _ = env.reset()
    while len(rewards) < episodes:
        action = hero.act(obs, env.action_masks(), rng)
        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            rewards.append(reward)  # in big blinds
            obs, _ = env.reset()

    rewards = np.asarray(rewards, dtype=np.float64)
    mean_bb = rewards.mean()
    sem_bb = rewards.std(ddof=1) / math.sqrt(len(rewards))
    return mean_bb * 1000.0, 1.96 * sem_bb * 1000.0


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
