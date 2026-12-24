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
FOLDER = ROOT / "web" / "bots"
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


def export(paths):
    if not 1 <= len(paths) <= 5:
        sys.exit(f"The table has room for one to five bots, not {len(paths)}.")
    agents = [PolicyAgent.load(path) for path in paths]  # before anything is deleted
    for old in FOLDER.glob("*.bin"):
        old.unlink()
    bots = []
    for number, (path, agent) in enumerate(zip(paths, agents), 1):
        layers, numbers = numbers_of(agent.policy)
        file = f"bot-{number}.bin"
        numbers.tofile(FOLDER / file)
        bots.append({"name": agent.name, "file": file, "layers": layers})
        print(f"{path}: {agent.name}, {len(numbers):,} numbers")
    (FOLDER / "bots.json").write_text(json.dumps(bots) + "\n")


if __name__ == "__main__":
    export(sys.argv[1:] or find_checkpoints(ROOT / "models", 5))
