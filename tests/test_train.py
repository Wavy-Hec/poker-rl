"""Training in miniature: what is saved, when, and that the result can play."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from poker_rl.agents import PolicyAgent, PricePlayer, RandomAgent, SimplePlayer
from poker_rl.agents.network import SmallChips
from poker_rl.constants import FOLD, OBS_DIM
from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from poker_rl.eval.evaluate import evaluate, win_rate
from poker_rl.eval.exploit import exploit, verdict
from poker_rl.train.callbacks import SaveVersionsCallback
from poker_rl.train.config import TrainConfig
from poker_rl.train.train_ppo import build_model, make_folder, train
from server.lineup import find_checkpoints


def tiny(folder):
    """Settings for a run of a few seconds."""
    return TrainConfig(
        num_players=3, total_timesteps=512, n_envs=2, n_steps=64, batch_size=64, net_arch=[16], device="cpu",
        snapshot_every=128, eval_every=256, eval_episodes=5, baseline_eval_episodes=5,
        checkpoint_every=256, early_checkpoint_every=128, save_dir=str(folder), run_name="tiny", tensorboard_log=None,
    )


@pytest.fixture
def built(monkeypatch):
    """Everything build_model() returns while a test runs, to look at the learner and its opponents."""
    built = []

    def remember(cfg):
        built.append(build_model(cfg))
        return built[-1]

    monkeypatch.setattr("poker_rl.train.train_ppo.build_model", remember)
    monkeypatch.setattr("poker_rl.eval.exploit.build_model", remember)
    return built


@pytest.mark.parametrize("tables", [16, 12, 7, 64])
def test_versions_are_saved_often_at_first_and_then_every_million(tmp_path, tables):
    saved = []
    callback = SaveVersionsCallback(tmp_path, TrainConfig.checkpoint_every, TrainConfig.early_checkpoint_every)
    callback.model = type("Model", (), {"save": lambda self, path: saved.append(path.name)})()
    for steps in range(tables, 3_000_000 + tables, tables):
        callback.num_timesteps = steps
        assert callback._on_step()
    steps = [int(name.removeprefix("step_").removesuffix(".zip")) for name in saved]
    wanted = [*range(100_000, 1_000_001, 100_000), 2_000_000, 3_000_000]
    assert len(steps) == len(wanted)
    assert all(0 <= step - want < tables for step, want in zip(steps, wanted))


def test_the_learner_plays_against_older_copies_of_itself_and_others(tmp_path, built):
    train(tiny(tmp_path))
    [(learner, opponents, _)] = built
    assert opponents.num_snapshots == 4  # one every 128 of 512 steps
    # Two aces in the big blind. The button is all in and the small blind has folded.
    hand = np.append(np.eye(52)[[0, 13]].sum(axis=0), [2, 100, 0.25, 103, 1, 1])
    mask = np.ones(5, bool)
    seated = [opponents.sample() for _ in range(300)]
    copies = {tuple(agent.probabilities(hand, mask)) for agent in seated if isinstance(agent, PolicyAgent)}
    assert len(copies) == 4  # all of them different, because it learned in between
    assert any(isinstance(agent, RandomAgent) for agent in seated)
    assert any(isinstance(agent, SimplePlayer) for agent in seated)
    assert not any(isinstance(agent, PricePlayer) for agent in seated)  # only for the test afterwards


def test_a_run_leaves_versions_that_can_sit_at_the_table(tmp_path):
    train(tiny(tmp_path))
    saved = {path.name for path in (tmp_path / "tiny" / "ckpts").iterdir()}
    assert saved == {"step_128.zip", "step_256.zip", "step_384.zip", "step_512.zip"}
    seated = [PolicyAgent.load(path).name for path in find_checkpoints(tmp_path, 3)]
    assert (seated[0], seated[-1]) == ("128", "512")


def test_a_second_run_does_not_mix_with_the_first(tmp_path):
    train(tiny(tmp_path))
    first = (tmp_path / "tiny" / "final.zip").read_bytes()
    train(replace(tiny(tmp_path), seed=1))
    assert (tmp_path / "tiny" / "final.zip").read_bytes() == first
    assert {path.name for path in tmp_path.iterdir()} == {"tiny", "tiny_2"}
    for run in "tiny", "tiny_2":
        assert len(list((tmp_path / run).rglob("*.zip"))) == 5  # the final one and four younger ones


def test_runs_that_start_together_get_different_folders(tmp_path):
    with ThreadPoolExecutor(8) as pool:
        names = list(pool.map(lambda _: make_folder(tmp_path, "v2"), range(8)))
    assert sorted(names) == ["v2", *(f"v2_{number}" for number in range(2, 9))]


def test_a_run_writes_down_its_settings(tmp_path):
    settings = replace(tiny(tmp_path), seed=5)
    train(settings)
    written = json.loads((tmp_path / "tiny" / "run.json").read_text())
    assert TrainConfig(**written["settings"]) == settings
    assert written["packages"]["numpy"] == np.__version__


def test_a_new_bot_sees_small_chips(tmp_path):
    train(tiny(tmp_path))
    policy = MaskablePPO.load(tmp_path / "tiny" / "final.zip", device="cpu").policy
    assert isinstance(policy.features_extractor, SmallChips)


@pytest.fixture
def bot_that_folds(tmp_path):
    """A bot that always folds, even its aces."""
    env = NLHESelfPlayEnv(OpponentPool(seed=0), num_players=3, seed=0)
    model = MaskablePPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs={"net_arch": [8]})
    with torch.no_grad():
        model.policy.action_net.bias[FOLD] = 100
    model.save(tmp_path / "folds.zip")
    return tmp_path / "folds.zip"


def test_the_exploiter_learns_against_nobody_but_the_bot(tmp_path, bot_that_folds, built):
    won, _ = exploit(bot_that_folds, tiny(tmp_path), episodes=300)
    [(learner, opponents, _)] = built
    assert learner.num_timesteps >= 512
    for agent in [opponents.sample() for _ in range(100)]:
        assert agent.probabilities(np.zeros(OBS_DIM), np.ones(5, bool))[FOLD] > 0.99
    # Whoever doesn't fold takes the blinds of two players who always do: 1.5, 1 and 0.5 big blinds.
    assert 200 < won <= 1000


@pytest.mark.parametrize("won, says", [(900, "at least 600"), (200, "proves nothing"), (-450, "proves nothing")])
def test_only_a_clear_win_counts_as_a_weakness(won, says):
    assert says in verdict(won, ci95=300)


def test_a_bot_wins_nothing_from_copies_of_itself(bot_that_folds):
    # The small blind loses half a big blind to the big blind, and everyone is each of them equally often.
    bot = PolicyAgent.load(bot_that_folds)
    won, _ = win_rate(bot, bot, num_players=6, episodes=600, seed=1)
    assert won == 0


def test_the_same_seed_gives_the_same_score(bot_that_folds, tmp_path):
    train(tiny(tmp_path))
    scores = [evaluate(tmp_path / "tiny" / "final.zip", bot_that_folds, 3, 50, seed) for seed in (1, 1, 2)]
    assert scores[0] == scores[1] != scores[2]


def test_the_player_and_its_opponents_draw_different_random_numbers(bot_that_folds):
    class Curious(PolicyAgent):
        def act(self, obs, mask, rng=None):
            drawn[id(rng)] = drawn.get(id(rng)) or rng.bit_generator.state["state"]["state"]
            return super().act(obs, mask, rng)

    drawn = {}
    bot = Curious.load(bot_that_folds)
    win_rate(bot, bot, 3, 5, seed=1)
    assert len(set(drawn.values())) == len(drawn) == 2
