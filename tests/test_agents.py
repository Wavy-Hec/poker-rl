"""The agents report the chances behind their choices. Checked on a real, untrained network."""

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from poker_rl.agents import PolicyAgent, RandomAgent
from poker_rl.agents.network import SmallChips
from poker_rl.agents.policy_agent import training_age
from poker_rl.constants import CHECK_CALL, OBS_DIM
from poker_rl.env import NLHESelfPlayEnv, OpponentPool
from server.game_session import GameSession


def new_model(**network):
    env = NLHESelfPlayEnv(OpponentPool(seed=0), num_players=6, seed=0)
    return MaskablePPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs=network)


@pytest.fixture(scope="module")
def model():
    return new_model()


def some_input(rng):
    """A few cards, two chip numbers, a hand, the pot, two numbers of opponents and which actions are legal."""
    cards, chips, hand = rng.random(52) < 0.1, rng.integers(0, 101, 2), rng.integers(0, 9, 1) / 4
    obs = np.concatenate([cards, chips, hand, rng.integers(3, 601, 1), rng.integers(0, 6, 2)]).astype(np.float32)
    return obs, np.array([True, True, *(rng.random(3) < 0.6)])


def test_random_agent_gives_every_legal_action_the_same_chance():
    chances = RandomAgent().probabilities(None, np.array([True, True, False, True, True]))
    assert chances.tolist() == [0.25, 0.25, 0, 0.25, 0.25]


def test_policy_never_gives_an_illegal_action_a_chance(model):
    mask = np.array([True, True, False, False, True])
    chances = PolicyAgent(model.policy).probabilities(np.zeros(OBS_DIM), mask)
    assert chances[2] == chances[3] == 0
    assert chances.sum() == pytest.approx(1)
    assert (chances[mask] > 0).all()


def test_policy_chances_match_how_often_it_really_acts(model):
    obs, mask = np.zeros(OBS_DIM), np.array([True, True, False, True, True])
    agent = PolicyAgent(model.policy)
    acts = np.bincount([agent.act(obs, mask) for _ in range(4000)], minlength=5) / 4000
    assert agent.probabilities(obs, mask) == pytest.approx(acts, abs=0.03)


@pytest.mark.parametrize("inputs", [54, 55, OBS_DIM])  # older bots were trained without the last numbers
@pytest.mark.parametrize("network", [{}, {"net_arch": [32, 16], "features_extractor_class": SmallChips}])
def test_a_saved_bot_plays_like_its_network_in_pytorch(network, inputs, tmp_path, monkeypatch):
    monkeypatch.setattr("poker_rl.env.nlhe_env.OBS_DIM", inputs)
    model = new_model(**network)
    model.save(tmp_path / "bot")
    agent, rng = PolicyAgent.load(tmp_path / "bot.zip"), np.random.default_rng(0)
    for _ in range(200):
        obs, mask = some_input(rng)
        with torch.no_grad():
            seen = torch.as_tensor(obs[None, :inputs])
            theirs = model.policy.get_distribution(seen, action_masks=mask[None]).distribution.probs[0]
        assert agent.probabilities(obs, mask) == pytest.approx(theirs.numpy(), abs=1e-5)


def test_an_agent_stays_as_it_is_when_the_learner_goes_on():
    policy, (obs, mask) = new_model().policy, some_input(np.random.default_rng(0))
    agent = PolicyAgent(policy)
    before = agent.probabilities(obs, mask)
    with torch.no_grad():
        for numbers in policy.parameters():  # every weight and bias, in place like the optimizer does it
            numbers += 0.1 * torch.randn_like(numbers)
    assert (agent.probabilities(obs, mask) == before).all()
    assert (PolicyAgent(policy).probabilities(obs, mask) != before).any()


def test_a_deterministic_agent_always_makes_the_likeliest_move(model):
    obs, mask = some_input(np.random.default_rng(1))
    agent = PolicyAgent(model.policy, deterministic=True)
    assert {agent.act(obs, mask) for _ in range(50)} == {int(agent.probabilities(obs, mask).argmax())}


def test_a_network_of_another_kind_is_refused():
    with pytest.raises(ValueError, match="tanh"):
        PolicyAgent(new_model(activation_fn=torch.nn.ReLU).policy)


def test_small_chips_divides_the_chips_the_pot_and_the_opponents():
    policy = new_model(features_extractor_class=SmallChips).policy
    seen = policy.features_extractor(torch.tensor([[1.0] * 52 + [30.0, 100.0, 1.25, 250.0, 5.0, 2.0]]))
    assert seen[0].tolist() == pytest.approx([1.0] * 52 + [0.3, 1.0, 1.25, 2.5, 1.0, 0.4])


def test_loaded_agent_is_named_after_its_training_steps(model, tmp_path):
    model.num_timesteps = 150_000
    model.save(tmp_path / "early")
    assert PolicyAgent.load(tmp_path / "early.zip").name == "150k"


@pytest.mark.parametrize(
    "steps, name",
    [(800, "800"), (60_416, "60k"), (150_000, "150k"), (999_999, "1M"),
     (1_500_000, "1.5M"), (3_002_368, "3M"), (12_000_000, "12M")],
)
def test_training_age_is_short_enough_for_a_name(steps, name):
    assert training_age(steps) == name


def test_a_network_can_play_whole_hands_at_the_table(model):
    session = GameSession([PolicyAgent(model.policy)], num_players=3, seed=0)
    for _ in range(20):
        session.new_hand()
        while session.waiting_for:
            if session.waiting_for == "you":
                session.act(CHECK_CALL)
            else:
                session.advance()
        assert sum(session.result["net"]) == 0
