"""Single-agent self-play Gymnasium wrapper around RLCard no-limit-holdem.

PPO is a single-agent algorithm, but poker is multi-seat. This wrapper hides the
other seats: the learning policy is the "hero"; every other seat is driven by an
opponent sampled from the OpponentPool. From the agent's perspective it is an
ordinary Gymnasium env that emits a hero observation, accepts a hero action, and
returns a reward only when the hand resolves.

Key choices:
  * Hero seat rotates each hand (covers all table positions over time).
  * Reward = hero's net chip change at showdown, normalized to big blinds; 0 on
    intermediate decisions (sparse, but hands are short so PPO handles it fine).
  * action_masks() exposes the legal-action mask required by MaskablePPO, which
    guarantees the agent never selects an illegal action.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import rlcard

from ..constants import BIG_BLIND, DEFAULT_NUM_PLAYERS, ENV_ID, INIT_CHIPS, NUM_ACTIONS, OBS_DIM

# Re-deal guard: a hand can end before the hero ever acts (e.g. hero in the big
# blind and everyone folds — a "walk"). Those episodes carry no hero decision, so
# we re-deal. Capped to avoid any pathological infinite loop.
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

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _obs_and_mask(state):
        obs = np.asarray(state["obs"], dtype=np.float32)
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        for a in state["legal_actions"].keys():
            mask[int(a)] = True
        return obs, mask

    def _advance_to_hero(self):
        """Step opponent seats until it is the hero's turn or the hand is over.

        Returns True if the hero has a decision to make (and caches its obs/mask),
        False if the hand ended first.
        """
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

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_random_pool = np.random.default_rng(seed)

        for _ in range(_MAX_REDEALS):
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
        # Defensive: if a non-masking caller passes an illegal action, snap to a
        # legal one (MaskablePPO never triggers this).
        if not self._current_mask[action]:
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
