"""Write checkpoints as plain numbers for the table that runs in the browser (web/bots).

    python scripts/export_bots.py                  # the same line-up as the web table
    python scripts/export_bots.py a.zip b.zip      # these checkpoints instead
"""

import json
import sys
from pathlib import Path

import numpy as np
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poker_rl.agents import PolicyAgent  # noqa: E402
from server.lineup import find_checkpoints  # noqa: E402


def numbers_of(policy):
    """The sizes of the network's layers, and the weights and biases of one layer after the other."""
    modules = [*policy.mlp_extractor.policy_net, policy.action_net]
    linear = [module for module in modules if isinstance(module, nn.Linear)]
    layers = [linear[0].in_features] + [module.out_features for module in linear]
    parts = [part for module in linear for part in (module.weight, module.bias)]
    return layers, np.concatenate([part.detach().cpu().numpy().ravel() for part in parts]).astype("<f4")


def main():
    paths = sys.argv[1:] or find_checkpoints(ROOT / "models", 5)
    folder = ROOT / "web" / "bots"
    bots = []
    for path in paths:
        agent = PolicyAgent.load(path)
        layers, numbers = numbers_of(agent.policy)
        numbers.tofile(folder / f"{agent.name}.bin")
        bots.append({"name": agent.name, "file": f"{agent.name}.bin", "layers": layers})
        print(f"{path}: {agent.name}, {len(numbers):,} numbers")
    (folder / "bots.json").write_text(json.dumps(bots) + "\n")


if __name__ == "__main__":
    main()
