"""Choose which saved checkpoints sit at the table."""

import json
import zipfile

import numpy as np


def find_checkpoints(models, seats):
    """Return up to `seats` checkpoints of the most trained run, youngest first.

    A run is a folder such as models/nlhe_6max together with models/nlhe_6max_final.zip.
    If it has more checkpoints than there are seats, the choice is spread evenly over the run
    and always includes the last one. Of two equally long runs the newer one is taken.
    """
    runs = {}
    for path in models.rglob("*.zip"):
        try:
            steps = training_steps(path)
        except (OSError, zipfile.BadZipFile, KeyError, ValueError):
            print(f"Skipping {path}, which is not a checkpoint")
            continue
        run = path.relative_to(models).parts[0].removesuffix("_final.zip")
        runs.setdefault(run, []).append((steps, path.stat().st_mtime, path))
    if not runs:
        return []
    best = sorted(max(runs.values(), key=max))
    picks = np.linspace(len(best) - 1, 0, min(seats, len(best))).round().astype(int)
    return [best[i][-1] for i in reversed(picks)]


def training_steps(path):
    """Read how long a checkpoint was trained without loading the network."""
    with zipfile.ZipFile(path) as saved:
        return json.loads(saved.read("data"))["num_timesteps"]
