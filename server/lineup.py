"""Choose which saved checkpoints sit at the table."""

import json
import zipfile

AGES = 1 / 10, 1 / 3, 1  # of the run's training


def find_checkpoints(models, seats):
    """Return up to three checkpoints of the most trained run, youngest first: the last one and
    those closest to a third and a tenth of its training. If seats are short, the youngest stay away.

    A run is a folder in `models`. The released one is models/nlhe_6max together with
    models/nlhe_6max_final.zip. Of two equally long runs the newer one is taken.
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
    best = max(runs.values(), key=max)
    steps_in_all, *_ = max(best)
    picks = {min(best, key=lambda saved: abs(saved[0] - age * steps_in_all)) for age in AGES}
    return [path for _, _, path in sorted(picks)][-seats:]


def training_steps(path):
    """Read how long a checkpoint was trained without loading the network."""
    with zipfile.ZipFile(path) as saved:
        return json.loads(saved.read("data"))["num_timesteps"]
