"""The network behind a bot: how it reads its input, and how to copy it out of PyTorch."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from ..constants import INIT_CHIPS, OBS_DIM

NUM_CARDS = 52  # the input is a flag for each card and then two chip numbers


class SmallChips(BaseFeaturesExtractor):
    """The first thing a new network does: divide the chips by 100.

    A card counts as 0 or 1 but chips go up to 100. Without this the chips drown out the cards,
    and it takes the network much longer to learn what they are worth.
    """

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=OBS_DIM)
        scale = torch.ones(OBS_DIM)
        scale[NUM_CARDS:] = 1 / INIT_CHIPS
        self.register_buffer("scale", scale)

    def forward(self, obs):
        return obs * self.scale


def layers_of(policy):
    """Copy the weights and biases of each layer that leads to the choice of an action."""
    modules = [*policy.mlp_extractor.policy_net, policy.action_net]
    if not all(isinstance(module, (nn.Linear, nn.Tanh)) for module in modules):
        raise ValueError("Only networks with tanh between their layers can be copied.")
    layers = [
        (module.weight.detach().cpu().numpy().copy(), module.bias.detach().cpu().numpy().copy())
        for module in modules
        if isinstance(module, nn.Linear)
    ]
    if isinstance(policy.features_extractor, SmallChips):
        # Dividing the chips by 100 is the same as dividing the weights they are multiplied with.
        # So whoever uses the copy can give it the chips as they are, like for the older bots.
        weights, biases = layers[0]
        layers[0] = weights * policy.features_extractor.scale.cpu().numpy(), biases
    return layers
