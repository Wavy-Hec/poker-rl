"""Write checkpoints as plain numbers for the table that runs in the browser (web/bots).

    python scripts/export_bots.py                  # the same line-up as the web table
    python scripts/export_bots.py a.zip b.zip      # these checkpoints instead
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "web" / "bots"
sys.path.insert(0, str(ROOT))

from poker_rl.agents import PolicyAgent  # noqa: E402
from poker_rl.constants import OBS_DIM  # noqa: E402
from server.lineup import find_checkpoints  # noqa: E402


def numbers_of(agent):
    """The sizes of the network's layers, and the weights and biases of one layer after the other.

    Two bytes for each are enough and halve the download. No chance changes by more than 0.001.
    """
    sizes = [OBS_DIM] + [len(biases) for _, biases in agent.layers]
    return sizes, np.concatenate([part.ravel() for layer in agent.layers for part in layer]).astype("<f2")


def export(paths):
    if not 1 <= len(paths) <= 5:
        sys.exit(f"The table has room for one to five bots, not {len(paths)}.")
    agents = [PolicyAgent.load(path) for path in paths]  # before anything is deleted
    for old in FOLDER.glob("*.bin"):
        old.unlink()
    bots = []
    for number, (path, agent) in enumerate(zip(paths, agents), 1):
        layers, numbers = numbers_of(agent)
        file = f"bot-{number}.bin"
        numbers.tofile(FOLDER / file)
        bots.append({"name": agent.name, "file": file, "layers": layers})
        print(f"{path}: {agent.name}, {len(numbers):,} numbers")
    (FOLDER / "bots.json").write_text(json.dumps(bots) + "\n")


if __name__ == "__main__":
    export(sys.argv[1:] or find_checkpoints(ROOT / "models", 5))
