# Poker RL

A poker bot trained with reinforcement learning, and a table in the browser where you can play against it. It plays 6-max No-Limit Texas Hold'em. You take one seat and the bot plays the other five.

![Playing a hand against the bots in the browser](docs/demo.gif)

It learned by self-play. During training I froze a copy of the policy every so often and added it to the pool of opponents, so it kept playing against older versions of itself. The training is PPO with action masking (`MaskablePPO` from sb3-contrib), and [RLCard](https://github.com/datamllab/rlcard) handles the dealing, betting rounds and side pots. On each turn the bot can fold, check or call, raise half the pot, raise the pot, or go all in.

It doesn't play well yet. I released two versions from the same run. The one saved after 150,000 steps hardly looks at its cards: when it is first to act it goes all in 12% of the time, with aces and with 7-2 alike. The one from the end, after 3 million steps, folds 85% of its hands there. It beats the younger version, but loses to players who pick their moves at random.

## Setup

```bash
pip install -r requirements.txt
```

To skip training, download both versions from the [latest release](https://github.com/Wavy-Hec/poker-rl/releases/latest). Put `best_model.zip` at `models/nlhe_6max/best_model.zip` and `nlhe_6max_final.zip` at `models/nlhe_6max_final.zip`.

If you get a `libstdc++` error, your system library is older than the one matplotlib needs. Run the same command through `scripts/with_env.sh`, which loads conda's copy instead:

```bash
scripts/with_env.sh uvicorn server.app:app --port 8000
```

## Play

In the browser, at http://localhost:8000:

```bash
uvicorn server.app:app --port 8000
```

In the terminal:

```bash
python scripts/play_cli.py
```

Every seat is named after how long its version of the bot trained, so 150k is the one saved after 150,000 steps. When a hand is over all the cards are turned up, and every decision a bot made gets a bar that shows how likely it was to fold, call, raise or go all in. Point at a bar to read the numbers.

Your buttons have keys: F to fold, C to check or call, H to raise half the pot, P to raise the pot, A to go all in, and N for the next hand.

Some things about the table that aren't obvious:

- Everyone starts every hand with 100 chips. The blinds are 1 and 2.
- A pot raise puts in as many chips as there are in the pot, and that includes the call. This is how RLCard does it, and it makes raises smaller than at a real table. The first raise can be to 3, which a casino wouldn't allow.
- You aren't offered a fold when checking is free.
- Once you fold, the bots play three times as fast, and you can skip to the end.
- When everyone left is all in, their cards are turned up and the board is dealt one street at a time.
- Your hand stays on the server, so refreshing the page doesn't lose it.

The server looks in `models/` for the longest run it can find and seats its checkpoints from the youngest to the most trained. If there are fewer checkpoints than seats, the most trained one takes the rest. If there are none, the bots play at random. You can choose for yourself with `POKER_MODEL` (one or more files, separated by commas), and change the table size with `POKER_PLAYERS` (2 to 6) and how long the bots take to act with `POKER_AI_PACE` (in seconds).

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
server/            FastAPI and WebSocket server, the table's rules and who sits at it
server/static/     the page, in plain JavaScript and CSS
scripts/           terminal game, cluster job and the libstdc++ helper
tests/             run with: python -m pytest tests/ -q
```

Next I'd like to add a Deep CFR baseline to measure how exploitable the bot is, and difficulty levels that use its older versions.

The lettering is [Besley](https://github.com/indestructible-type/Besley) by Owen Earl, under the SIL Open Font License. Everything else is under the MIT license.
