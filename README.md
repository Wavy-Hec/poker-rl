# Poker RL

A poker bot trained with reinforcement learning, and a table in the browser where you can play against it. It plays 6-max No-Limit Texas Hold'em. You take one seat and the bot plays the other five.

**[Play against it here](https://poker-rl.vercel.app)**, there is nothing to install.

![Playing a hand against the bots in the browser](docs/demo.gif)

It learned by self-play. During training I froze a copy of the policy every so often and added it to the pool of opponents, so it kept playing against older versions of itself. Some seats go to players who never learn: one in five to a player who picks moves at random and, for new bots, one in five to a careful player with a few fixed rules. The training is PPO with action masking (`MaskablePPO` from sb3-contrib), and [RLCard](https://github.com/datamllab/rlcard) deals the cards and runs the betting. On each turn the bot can fold, check or call, raise half the pot, raise the pot, or go all in.

A new bot goes by 58 numbers. 52 of them say which cards it can use, its own two and the ones on the board, but not which are which. Two are the chips it has put in and the most that anyone has. The next one says which hand its own two cards make, from nothing up to a straight flush. The last three are the pot, how many opponents are still in the hand, and its position, which is how many of those come after it in the betting from the flop on. A player who is all in still counts in both.

The bots on the website now were trained without the last three, so they aren't told the pot, their position or how many opponents are still in the hand. The ones I released aren't told which hand their cards make either, so to them two aces on a board of K-7-2 look the same as 7-2 on A-A-K. No bot is told how the betting went.

It doesn't play well yet. I released two versions from the same run. The one saved after 150,000 steps hardly looks at its cards: when it is first to act it goes all in 12% of the time, with aces and with 7-2 alike. The one from the end, after 3 million steps, folds 85% of its hands there. It wins about 0.1 big blinds a hand from the younger version, but loses about 0.18 to players who pick their moves at random. Among five players who follow a few fixed rules it loses about 0.7, and folding whenever it can would cost it only 0.12.

## Setup

You need Python 3.10 or newer. On Linux, PyTorch comes with everything for NVIDIA GPUs, which is a download of about 3 GB. Without such a GPU, install the small version first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then everything else:

```bash
pip install -r requirements.txt
```

To skip training, download both versions from the [release](https://github.com/Wavy-Hec/poker-rl/releases/tag/v0.1.0). Put `best_model.zip` at `models/nlhe_6max/best_model.zip` and `nlhe_6max_final.zip` at `models/nlhe_6max_final.zip`. The first one is the version from 150,000 steps, whatever its name says.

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

### At the table

Under each bot's name it says how long that version trained, so "150k steps" is the one saved after 150,000. When a hand is over, all the cards are turned up and you get a list of every move. The bar next to a bot's move shows how likely it was to fold, call, raise or go all in there. The arrow and the percentage are for the move it made. Next to your own moves the bar shows what the most trained bot at the table does with your cards. Pick a line to read the rest.

Your buttons have keys, always the first letter: F to fold, C to check or call, S for the small bet or raise and B for the big one, A to go all in, and N for the next hand. If only one size is possible the button just says Bet or Raise, so its key is B or R. After folding, S skips to the end.

Some things about the table that aren't obvious:

- Everyone starts every hand with 100 chips. The blinds are 1 and 2.
- The big raise puts in as many chips as there are in the pot and the small one half as many. This is how RLCard does it. Because the call is included, raises are smaller than at a real table, and there is no minimum: the first raise can be to 3, which a casino wouldn't allow.
- You only get the small raise when it is more than a call. At your first decision it usually isn't.
- Nobody can fold when checking is free. The released bots were trained without that rule, and if nobody raised, the 3M one used to throw away its big blind four times out of five.
- Once you fold, the bots play three times as fast.
- When everyone left is all in, their cards are turned up and the board is dealt one street at a time.
- Refreshing the page doesn't lose your hand.

### Which bots sit down

The server looks in `models/` for the run that trained longest (of two equally long ones, the newer) and seats up to three of its versions: one with about a tenth of the training, one with about a third, and the last one, which also takes the seats that are left. If there are no versions, the bots play at random.

You can name the files yourself with `POKER_MODEL` (one or more, separated by commas, the youngest first), set the number of seats with `POKER_PLAYERS` (2 to 6), and set how many seconds a bot takes to act with `POKER_AI_PACE`.

## The website

On the website the whole game runs in your browser, so it needs no server. The page is the same, but `web/connection.js` takes the place of the connection to the server, `web/game.js` is the table again in JavaScript, and `web/network.js` works out the bots' moves from the numbers in `web/bots`. `tests/test_web.py` plays the same hands at both tables and compares everything they tell the page.

Vercel puts every push to `main` online, with the settings in `vercel.json`. To put your own bots on it, run `python scripts/export_bots.py` and commit what it writes. It takes the same versions as the table, or up to five files that you name.

## Train

```bash
python -m poker_rl.train.train_ppo --smoke    # 2-player test run, about a minute
python -m poker_rl.train.train_ppo            # full 6-max run, 6 million steps
tensorboard --logdir models/tb
```

During the first million steps, when its play changes the most, a version is saved every 100,000 steps, and after that every million. They end up in `models/nlhe_6max_v2/ckpts`, and the one from the very end is `models/nlhe_6max_v2/final.zip`.

Every run gets a folder of its own. You can name it with `--run-name`, and if the name is taken, the new one gets `_2` at the end. The file `run.json` in it says which settings, which commit and which versions of the packages made the bots. When the run is done, restart the table and its bots sit down.

The full run takes two to three hours on one CPU core. A GPU hardly helps, because 85% of the time goes into playing hands.

With `--total-timesteps 3000000` a run takes half as long. In test runs, three bots with 6 million steps won about 0.23 big blinds a hand from three with 3 million, but against the players with fixed rules they were hardly better.

The released bots come from an earlier run with other settings, which are in the history of `poker_rl/train/config.py`. Since then five more things have changed:

- The network divides the chip numbers by 100. A card counts as 0 or 1 but chips go up to 100, so they drowned out the cards, and it took much longer to learn what the cards are worth.
- The bot is told which hand its own cards make. Without that it goes by high cards, and in test runs it still didn't know after 3 million steps what a flush is.
- Nobody can fold when checking is free. In test runs without this rule, the bots still folded three out of four big blinds that nobody had raised, even after 3 million steps. With it they do about 0.2 big blinds a hand better against the players with fixed rules.
- The bot is told the pot, how many opponents are still in the hand and its position. In test runs, a bot trained only to beat them won about 0.64 big blinds a hand from three such bots, instead of 1.15 from three without those numbers. But the three lost about 0.28 to the players with fixed rules, where the others broke even: they kept raising players who only raise with a good hand.
- Careful players sit at the table in training, so that the bot meets people like that. It wasn't enough. Of three such bots, one held its own against careful players, but a bot trained to beat it won 1.7 big blinds a hand. The other two still lost 0.23 and 0.41 to the players with fixed rules.

In TensorBoard, `eval/mean_reward` is the win rate against random players and `selfplay/vs_baseline_bb` the one against a copy of the bot, frozen after 200,000 steps, both in big blinds a hand. `selfplay/pool_snapshots` is the number of older versions in the opponent pool.

## Evaluate

```bash
# the released 3M bot against random players
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip

# against five copies of its younger version
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip \
    --opponent models/nlhe_6max/best_model.zip

# against five players who follow a few fixed rules (poker_rl/agents/simple_player.py)
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --opponent simple

# against five others who go by the price of a call (poker_rl/agents/price_player.py)
python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --opponent price
```

This plays 50,000 hands in a minute or two and prints milli-big-blinds per hand with a 95% confidence interval. Poker is noisy, so small differences take more hands. With `--episodes 100000` it is -176 ± 39 against the random players, +160 ± 92 against the younger version and -696 ± 55 against the players with fixed rules. Nobody can fold for free here either, so don't compare these with numbers from before that rule.

The players with fixed rules are the best measure for a new bot. They play sensibly and never change, while random players lose to anyone who just calls every bet. New bots meet the first kind in training, so for them the second kind is the fairer test: no bot has ever trained against it. Both are about equally good.

How much does a bot give away to someone who knows its weaknesses?

```bash
python -m poker_rl.eval.exploit --model models/nlhe_6max_final.zip
```

This trains a new bot for a million steps that has nothing to do but beat the first one, which sits in the other five seats and doesn't learn. What the new one wins per hand is what the five lose between them. It is a lower limit, because a better player might win more. From the released 3M bot it won about 4.5 big blinds a hand. That was before new bots were told the pot, their position and how many opponents are left, so don't compare it with results from now on.

## Code

```
poker_rl/env/      the game as a Gymnasium environment, and the opponent pool
poker_rl/agents/   the trained bot, a random player and two with a few fixed rules
poker_rl/train/    training loop and config
poker_rl/eval/     win rates, and how much a bot gives away
server/            FastAPI and WebSocket server, the table's rules and who sits at it
server/static/     the page, in plain JavaScript and CSS
web/               the table and the bots in JavaScript, for the website
scripts/           terminal game, export for the website, cluster job and the libstdc++ helper
tests/             run with: python -m pytest tests/ -q
                   (test_web.py needs Node.js; test_site.py needs Chrome and pip install playwright)
```

Next I'd like to add difficulty levels that use older versions of the bot.

The lettering is [Besley](https://github.com/indestructible-type/Besley) by Owen Earl, under the SIL Open Font License. Everything else is under the MIT license.
