# Poker RL

A poker bot trained with reinforcement learning, and a table in the browser where you can play against it. It plays 6-max No-Limit Texas Hold'em. You take one seat and the bot plays the other five.

**[Play against it here](https://wavy-hec.github.io/poker-rl/)**, there is nothing to install.

![Playing a hand against the bots in the browser](docs/demo.gif)

It learned by self-play. During training I froze a copy of the policy every so often and added it to the pool of opponents, so it kept playing against older versions of itself. The training is PPO with action masking (`MaskablePPO` from sb3-contrib), and [RLCard](https://github.com/datamllab/rlcard) deals the cards and runs the betting. On each turn the bot can fold, check or call, raise half the pot, raise the pot, or go all in.

It doesn't play well yet. I released two versions from the same run. The one saved after 150,000 steps hardly looks at its cards: when it is first to act it goes all in 12% of the time, with aces and with 7-2 alike. The one from the end, after 3 million steps, folds 85% of its hands there. It beats the younger version by about 0.05 big blinds a hand, but loses about 0.15 to players who pick their moves at random.

## Setup

```bash
pip install -r requirements.txt
```

On Linux this downloads about 3 GB, because PyTorch comes with everything for NVIDIA GPUs. Without one, install the small version first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

To skip training, download both versions from the [latest release](https://github.com/Wavy-Hec/poker-rl/releases/latest). Put `best_model.zip` at `models/nlhe_6max/best_model.zip` and `nlhe_6max_final.zip` at `models/nlhe_6max_final.zip`. The first one is the version from 150,000 steps. That run kept whichever version won the most against random players under that name. This says little, because calling every bet already beats them by 2 to 3 big blinds a hand.

If you get a `libstdc++` error, your system library is older than the one the Python packages need. Run the same command through `scripts/with_env.sh`, which loads conda's copy instead:

```bash
scripts/with_env.sh uvicorn server.app:app --port 8000
```

## Play

In the browser, at http://localhost:8000:

```bash
uvicorn server.app:app --port 8000
```

In the terminal, where you see less of the bots' cards and thinking:

```bash
python scripts/play_cli.py --hands 20
```

Under every seat it says how long that version of the bot trained, so "150k steps" is the one saved after 150,000. When a hand is over all the cards are turned up and you get a list of every move. The bar next to a bot's move shows how often it folds, calls, raises or goes all in there, and the arrow points at what it did this time. Pick a line to read the numbers.

Your buttons have keys, always the first letter: F to fold, C to check or call, S for the small bet or raise and B for the big one, A to go all in, and N for the next hand. If only one size is possible the button just says Bet or Raise, so its key is B or R. After folding, S skips to the end.

Some things about the table that aren't obvious:

- Everyone starts every hand with 100 chips. The blinds are 1 and 2.
- The big raise puts in as many chips as there are in the pot and the small one half as many. This is how RLCard does it. Because the call is included, raises are smaller than at a real table, and there is no minimum: the first raise can be to 3, which a casino wouldn't allow.
- You only get the small raise when it is more than a call. At your first decision it usually isn't.
- You aren't offered a fold when checking is free. The bots can still do it, and the 3M one does: if nobody raises, it throws away its big blind four times out of five.
- Once you fold, the bots play three times as fast.
- When everyone left is all in, their cards are turned up and the board is dealt one street at a time.
- Refreshing the page doesn't lose your hand.

The server looks in `models/` for the longest run it can find and seats its checkpoints from the youngest to the most trained. If there are fewer checkpoints than seats, the most trained one takes the rest. If there are more, it picks some from the whole run and always the last one. If there are none, the bots play at random. You can choose for yourself with `POKER_MODEL` (one or more files, separated by commas), and change the table size with `POKER_PLAYERS` (2 to 6) and how long the bots take to act with `POKER_AI_PACE` (in seconds).

## The website

GitHub Pages can't run Python, so there the whole game runs in your browser. The page is the same, but `web/connection.js` takes the place of the connection to the server, `web/game.js` is the table again in JavaScript, and `web/network.js` works out the bots' moves from the numbers in `web/bots`. `tests/test_web.py` plays the same hands at both tables and compares everything they tell the page.

Every push to `main` publishes it once the tests have passed. For that to work, the source under Settings > Pages has to be set to "GitHub Actions" once. To put other versions of the bot on it, run `python scripts/export_bots.py` with up to five files and commit what it writes.

## Train

```bash
python -m poker_rl.train.train_ppo --smoke    # 2-player test run, about a minute
python -m poker_rl.train.train_ppo            # full 6-max run, 3 million steps
tensorboard --logdir models/tb
```

During the first million steps, when its play changes the most, a version is saved every 100,000 steps, and after that every million. They end up in `models/nlhe_6max_v2/ckpts`, where the web table finds them.

The full run takes about an hour on one CPU core. A GPU hardly helps, because 85% of the time goes into playing hands.

The released bots come from an earlier run with other settings, which are in the history of `poker_rl/train/config.py`. Since then the network also divides the two chip numbers it sees by 100. A card counts as 0 or 1 but chips go up to 100, so they drowned out the cards, and it took much longer to learn what those are worth.

In TensorBoard, `eval/mean_reward` is the win rate against random players in big blinds, and `selfplay/pool_snapshots` is the number of older versions in the opponent pool.

## Evaluate

```bash
# against random players
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --episodes 5000

# against five copies of another version
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --opponent models/nlhe_6max/best_model.zip
```

This prints milli-big-blinds per hand with a 95% confidence interval. Poker is noisy: over 5,000 hands the interval is several hundred wide, too wide to tell these two versions apart.

How much does a bot give away to someone who knows its weaknesses?

```bash
python -m poker_rl.eval.exploit --model models/nlhe_6max_final.zip
```

This trains a new bot for a million steps that has nothing to do but beat the first one, which sits in the other five seats and doesn't learn. What the new one wins per hand is what the five lose between them. It is a lower limit, because a better player might win more. From the released bots it wins about 2 big blinds a hand (3M) and about 5 (150k).

## Code

```
poker_rl/env/      the game as a Gymnasium environment, and the opponent pool
poker_rl/agents/   random baseline and the trained bot
poker_rl/train/    training loop and config
poker_rl/eval/     win rates, and how much a bot gives away
server/            FastAPI and WebSocket server, the table's rules and who sits at it
server/static/     the page, in plain JavaScript and CSS
web/               the table and the bots in JavaScript, for the website
scripts/           terminal game, export for the website, cluster job and the libstdc++ helper
tests/             run with: python -m pytest tests/ -q
                   (test_web.py needs Node.js; test_site.py needs Chrome and pip install playwright)
```

Next I'd like to add difficulty levels that use its older versions.

The lettering is [Besley](https://github.com/indestructible-type/Besley) by Owen Earl, under the SIL Open Font License. Everything else is under the MIT license.
