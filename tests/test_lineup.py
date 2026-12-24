"""Which checkpoints get a seat."""

import os

import pytest
from sb3_contrib import MaskablePPO

from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from server.lineup import find_checkpoints, training_steps


@pytest.fixture(scope="module")
def save():
    env = NLHESelfPlayEnv(OpponentPool(seed=0), num_players=2, seed=0)
    model = MaskablePPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs={"net_arch": [8]})

    def _save(path, steps):
        path.parent.mkdir(parents=True, exist_ok=True)
        model.num_timesteps = steps
        model.save(path)

    return _save


def ages(paths):
    return [training_steps(path) for path in paths]


def test_no_checkpoints_means_nobody_to_seat(tmp_path):
    assert find_checkpoints(tmp_path, seats=5) == []


def test_the_released_pair_sits_youngest_first(tmp_path, save):
    save(tmp_path / "nlhe_6max_final.zip", 3_000_000)
    save(tmp_path / "nlhe_6max" / "best_model.zip", 150_000)
    assert ages(find_checkpoints(tmp_path, seats=5)) == [150_000, 3_000_000]


def test_a_single_seat_goes_to_the_most_trained(tmp_path, save):
    save(tmp_path / "nlhe_6max_final.zip", 3_000_000)
    save(tmp_path / "nlhe_6max" / "best_model.zip", 150_000)
    assert ages(find_checkpoints(tmp_path, seats=1)) == [3_000_000]


def test_a_broken_file_is_named_and_left_out(tmp_path, save, capsys):
    save(tmp_path / "nlhe_6max_final.zip", 3_000_000)
    (tmp_path / "half_a_download.zip").write_bytes(b"PK")
    assert ages(find_checkpoints(tmp_path, seats=5)) == [3_000_000]
    assert "half_a_download.zip" in capsys.readouterr().out


def test_a_long_run_sends_a_young_a_middling_and_its_last_version(tmp_path, save):
    for steps in [*range(100_000, 1_000_001, 100_000), 2_000_000, 3_000_000]:
        save(tmp_path / "v2" / "ckpts" / f"step_{steps}.zip", steps)
    save(tmp_path / "v2" / "final.zip", 3_006_464)
    assert ages(find_checkpoints(tmp_path, seats=5)) == [300_000, 1_000_000, 3_006_464]
    assert ages(find_checkpoints(tmp_path, seats=2)) == [1_000_000, 3_006_464]


def test_the_most_trained_run_wins_and_runs_are_not_mixed(tmp_path, save):
    save(tmp_path / "smoke" / "best_model.zip", 60_000)
    save(tmp_path / "nlhe_6max" / "best_model.zip", 150_000)
    save(tmp_path / "nlhe_6max_final.zip", 3_000_000)
    save(tmp_path / "nlhe_6max_v2" / "ckpts" / "step_9000000.zip", 9_000_000)
    save(tmp_path / "nlhe_6max_v2" / "final.zip", 12_000_000)
    assert ages(find_checkpoints(tmp_path, seats=5)) == [9_000_000, 12_000_000]


def test_of_two_equally_long_runs_the_newer_one_sits_down(tmp_path, save):
    for run, saved_at in ("v2", 1_000), ("v2_2", 3_000), ("v2_3", 2_000):
        save(tmp_path / run / "final.zip", 3_000_000)
        os.utime(tmp_path / run / "final.zip", (saved_at, saved_at))
    assert find_checkpoints(tmp_path, seats=5) == [tmp_path / "v2_2" / "final.zip"]
