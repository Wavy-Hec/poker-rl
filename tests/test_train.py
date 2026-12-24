"""Training in miniature: who plays against whom, and that the result can be measured."""

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from poker_rl.agents import PolicyAgent, RandomAgent
from poker_rl.agents.network import SmallChips
from poker_rl.constants import FOLD
from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from poker_rl.eval.evaluate import evaluate, win_rate
from poker_rl.train.config import TrainConfig
from poker_rl.train.train_ppo import build_model, train


def tiny(folder):
    """Settings for a run of a few seconds."""
    return TrainConfig(
        num_players=3, total_timesteps=512, n_envs=2, n_steps=64, batch_size=64, net_arch=[16], device="cpu",
        snapshot_every=128, eval_every=256, eval_episodes=5, baseline_eval_episodes=5,
        checkpoint_every=256, save_dir=str(folder), run_name="tiny", tensorboard_log=None,
    )


@pytest.fixture
def built(monkeypatch):
    """Everything build_model() returns while a test runs, to look at the learner and its opponents."""
    built = []

    def remember(cfg):
        built.append(build_model(cfg))
        return built[-1]

    monkeypatch.setattr("poker_rl.train.train_ppo.build_model", remember)
    return built


def test_the_learner_plays_against_older_copies_of_itself(tmp_path, built):
    train(tiny(tmp_path))
    [(learner, opponents, _)] = built
    assert opponents.num_snapshots == 4  # one every 128 of 512 steps
    hand = np.append(np.eye(52)[[0, 13]].sum(axis=0), [2, 100])  # two aces against an all-in
    mask = np.ones(5, bool)
    seated = [opponents.sample() for _ in range(300)]
    copies = {tuple(agent.probabilities(hand, mask)) for agent in seated if isinstance(agent, PolicyAgent)}
    assert len(copies) == 4  # all of them different, because it learned in between
    assert any(isinstance(agent, RandomAgent) for agent in seated)


def test_a_new_bot_sees_small_chips(tmp_path):
    train(tiny(tmp_path))
    policy = MaskablePPO.load(tmp_path / "tiny_final.zip", device="cpu").policy
    assert isinstance(policy.features_extractor, SmallChips)


@pytest.fixture
def folder_who_folds(tmp_path):
    """A bot that always folds, even its aces."""
    env = NLHESelfPlayEnv(OpponentPool(seed=0), num_players=3, seed=0)
    model = MaskablePPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs={"net_arch": [8]})
    with torch.no_grad():
        model.policy.action_net.bias[FOLD] = 100
    model.save(tmp_path / "folds.zip")
    return tmp_path / "folds.zip"


def test_the_same_seed_gives_the_same_score(folder_who_folds, tmp_path):
    train(tiny(tmp_path))
    scores = [evaluate(tmp_path / "tiny_final.zip", folder_who_folds, 3, 50, seed) for seed in (1, 1, 2)]
    assert scores[0] == scores[1] != scores[2]


def test_the_player_and_its_opponents_draw_different_random_numbers(folder_who_folds):
    class Curious(PolicyAgent):
        def act(self, obs, mask, rng=None):
            drawn[id(rng)] = drawn.get(id(rng)) or rng.bit_generator.state["state"]["state"]
            return super().act(obs, mask, rng)

    drawn = {}
    bot = Curious.load(folder_who_folds)
    win_rate(bot, bot, 3, 5, seed=1)
    assert len(set(drawn.values())) == len(drawn) == 2
