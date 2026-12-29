"""Measure a checkpoint's win rate in thousandths of a big blind per hand (mbb/hand).

    python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip            # against random players
    python -m poker_rl.eval.evaluate --model models/new.zip --opponent models/old.zip
"""

import argparse
import math

import numpy as np

from ..agents import PolicyAgent, PricePlayer, SimplePlayer
from ..env import NLHESelfPlayEnv, OpponentPool


def evaluate(model_path, opponent_path=None, num_players=6, episodes=50_000, seed=123):
    hero = PolicyAgent.load(model_path)
    if opponent_path is None:
        opponent = None  # random players
    elif opponent_path == "simple":
        opponent = SimplePlayer()
    elif opponent_path == "price":
        opponent = PricePlayer()
    else:
        opponent = PolicyAgent.load(opponent_path)
    mbb, ci95 = win_rate(hero, opponent, num_players, episodes, seed)

    print(f"Bot: {model_path}")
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
    won = np.array(play_hands(env, hero, episodes, rng))
    standard_error = won.std(ddof=1) / math.sqrt(len(won))
    return won.mean() * 1000.0, 1.96 * standard_error * 1000.0


def play_hands(env, hero, episodes, rng=None):
    """Let `hero` play as the learner and return what it won in each hand, in big blinds."""
    won = []
    while len(won) < episodes:
        obs, info = env.reset()
        won += [0.5] * info["walks"]  # the small blind, won without a decision
        over = False
        while not over:
            obs, reward, over, _, _ = env.step(hero.act(obs, env.action_masks(), rng))
        won.append(reward)
    return won


def main():
    p = argparse.ArgumentParser(description="Measure what a bot wins, in mbb/hand")
    p.add_argument("--model", required=True, help="path to the bot's .zip")
    p.add_argument("--opponent", help="who takes the other seats: the path to a .zip, \"simple\" for players with "
                                      "a few fixed rules, or \"price\" for others who never sit in training "
                                      "(default: random players)")
    p.add_argument("--num-players", type=int, default=6)
    p.add_argument("--episodes", type=int, default=50_000, help="hands to play (default 50,000)")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    evaluate(args.model, args.opponent, args.num_players, args.episodes, args.seed)


if __name__ == "__main__":
    main()
