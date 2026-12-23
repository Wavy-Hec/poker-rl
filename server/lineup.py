"""Choose which saved checkpoints sit at the table."""

import json
import zipfile

import numpy as np


def find_checkpoints(models, seats):
    """Return up to `seats` checkpoints of the most trained run, youngest first.

    A run is a folder such as models/nlhe_6max together with models/nlhe_6max_final.zip.
    If it has more checkpoints than there are seats, the choice is spread evenly over the run.
    """
    runs = {}
    for path in models.rglob("*.zip"):
        run = path.relative_to(models).parts[0].removesuffix("_final.zip")
        runs.setdefault(run, []).append((training_steps(path), path))
    if not runs:
        return []
    best = sorted(max(runs.values(), key=max))
    picks = np.linspace(0, len(best) - 1, min(seats, len(best))).round().astype(int)
    return [best[i][1] for i in picks]


def training_steps(path):
    """Read how long a checkpoint was trained without loading the network."""
    with zipfile.ZipFile(path) as saved:
        return json.loads(saved.read("data"))["num_timesteps"]
