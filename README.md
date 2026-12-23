# Poker RL

A poker bot trained with reinforcement learning, and a table in the browser where you can play against it. It plays 6-max No-Limit Texas Hold'em. You take one seat and the bot plays the other five.

![Playing against the trained bot in the browser](docs/demo.gif)

It learned by self-play. During training I froze a copy of the policy every so often and added it to the pool of opponents, so it kept playing against older versions of itself. The training is PPO with action masking (`MaskablePPO` from sb3-contrib), and [RLCard](https://github.com/datamllab/rlcard) handles the dealing, betting rounds and side pots. On each turn the bot can fold, check or call, raise half the pot, raise the pot, or go all in.

It beats weak play and gets better against its older selves, but it isn't a solver. PPO self-play doesn't converge to game-theory-optimal poker, so a good player can find holes in it.

## Setup

```bash
pip install -r requirements.txt
```

To skip training, download `best_model.zip` from the [latest release](https://github.com/Wavy-Hec/poker-rl/releases/latest) and put it at `models/nlhe_6max/best_model.zip`.

If you get a `libstdc++` error, your system library is older than the one matplotlib needs. Run the same command through `scripts/with_env.sh`, which loads conda's copy instead:

```bash
scripts/with_env.sh uvicorn server.app:app --port 8000
```

## Play

In the browser, at http://localhost:8000:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

In the terminal:

```bash
python scripts/play_cli.py --model models/nlhe_6max/best_model.zip
```

The server loads the best checkpoint it can find, and plays random moves if there isn't one. You can change the model with `POKER_MODEL`, the table size with `POKER_PLAYERS`, and how long the bots take to act with `POKER_AI_PACE` (in seconds).

## Train

```bash
python -m poker_rl.train.train_ppo --smoke    # 2-player test run, about a minute
python -m poker_rl.train.train_ppo            # full 6-max run
tensorboard --logdir models/tb
```

In TensorBoard, `eval/mean_reward` is the win rate against random players in big blinds, and `selfplay/pool_snapshots` is the number of older versions in the opponent pool.

## Evaluate

```bash
# against random players
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --episodes 5000

# against an older version
python -m poker_rl.eval.evaluate --model models/new.zip --opponent models/old.zip
```

This prints milli-big-blinds per hand with a 95% confidence interval.

## Code

```
poker_rl/env/      the game as a Gymnasium environment, and the opponent pool
poker_rl/agents/   random baseline and the trained bot
poker_rl/train/    training loop and config
poker_rl/eval/     evaluation
server/            FastAPI and WebSocket server, plus the table (plain JavaScript)
scripts/           terminal game and the libstdc++ helper
tests/             run with: POKER_AI_PACE=0 python -m pytest tests/ -q
```

Next I'd like to add a Deep CFR baseline to measure how exploitable the bot is, and difficulty levels that use its older versions.

MIT license.
