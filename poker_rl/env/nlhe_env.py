"""The poker table as a Gymnasium environment with one learner.

PPO trains a single agent, so the other seats are part of the environment: whenever it is
not the learner's turn, an opponent from the pool plays. An episode is one hand. The reward
is what the learner won or lost in big blinds, given once when the hand ends.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import rlcard

from ..constants import BIG_BLIND, DEFAULT_NUM_PLAYERS, ENV_ID, INIT_CHIPS, NUM_ACTIONS, OBS_DIM

# If everyone folds to the learner in the big blind it wins without a decision. There is
# nothing to learn from that, so reset() deals again, at most this many times.
_MAX_REDEALS = 64


class NLHESelfPlayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        opponent_pool,
        num_players=DEFAULT_NUM_PLAYERS,
        rotate_hero=True,
        reward_scale=BIG_BLIND,
        seed=None,
    ):
        super().__init__()
        self.opponent_pool = opponent_pool
        self.num_players = num_players
        self.rotate_hero = rotate_hero
        self.reward_scale = reward_scale

        self._env = rlcard.make(ENV_ID, config={"game_num_players": num_players, "seed": seed})
        self.observation_space = spaces.Box(
            low=0.0, high=float(num_players * INIT_CHIPS), shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self._np_random_pool = np.random.default_rng(seed)
        self._hand_count = 0
        self.hero_id = 0
        self._seat_opponents = {}
        self._current_mask = np.ones(NUM_ACTIONS, dtype=bool)
        self._last_obs = np.zeros(OBS_DIM, dtype=np.float32)

    @staticmethod
    def _obs_and_mask(state):
        obs = np.asarray(state["obs"], dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        for a in state["legal_actions"].keys():
            mask[int(a)] = True
        return obs, mask

    def _advance_to_hero(self):
        """Let the opponents play. True once the learner has a decision, False if the hand ended."""
        while not self._env.is_over():
            pid = self._env.get_player_id()
            state = self._env.get_state(pid)
            obs, mask = self._obs_and_mask(state)
            if pid == self.hero_id:
                self._current_mask = mask
                self._last_obs = obs
                return True
            action = self._seat_opponents[pid].act(obs, mask, self._np_random_pool)
            self._env.step(action)
        return False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_random_pool = np.random.default_rng(seed)

        for _ in range(_MAX_REDEALS):
            # RLCard never moves the button, so moving the learner covers every position.
            self.hero_id = self._hand_count % self.num_players if self.rotate_hero else 0
            self._hand_count += 1
            self._seat_opponents = {
                seat: self.opponent_pool.sample()
                for seat in range(self.num_players)
                if seat != self.hero_id
            }
            self._env.reset()
            if self._advance_to_hero():
                break
        return self._last_obs, {"hero_id": self.hero_id}

    def step(self, action):
        action = int(action)
        if not self._current_mask[action]:  # only a caller that ignores the mask gets here
            action = int(np.flatnonzero(self._current_mask)[0])

        self._env.step(action)

        if self._advance_to_hero():
            return self._last_obs, 0.0, False, False, {"hero_id": self.hero_id}

        payoffs = self._env.get_payoffs()
        reward = float(payoffs[self.hero_id]) / self.reward_scale
        info = {"hero_id": self.hero_id, "hand_payoff_bb": reward}
        return self._last_obs, reward, True, False, info

    def action_masks(self):
        return self._current_mask.copy()
