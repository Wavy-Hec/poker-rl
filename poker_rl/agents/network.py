"""The network behind a bot, and how to copy it out of PyTorch."""

from torch import nn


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
    return layers
