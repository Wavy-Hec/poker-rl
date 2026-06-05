"""Agents that act on an (obs, action_mask) pair: random baseline + policy wrapper."""

from .random_agent import RandomAgent
from .policy_agent import PolicyAgent

__all__ = ["RandomAgent", "PolicyAgent"]
