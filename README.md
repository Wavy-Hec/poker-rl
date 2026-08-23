# Poker RL — 6-max No-Limit Hold'em (PPO self-play) + real-time web table

[![CI](https://github.com/Wavy-Hec/poker-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Wavy-Hec/poker-rl/actions/workflows/ci.yml)

A reinforcement-learning poker agent you can play against in your browser.

![Playing against the trained agent in the browser](docs/demo.gif)

- **Agent:** PPO **self-play** with action masking (`MaskablePPO` from sb3-contrib),
  AlphaHoldem-style end-to-end deep RL. A pool of frozen policy snapshots provides
  progressively stronger opponents.
- **Game:** 6-max No-Limit Texas Hold'em via [RLCard](https://github.com/datamllab/rlcard)
  (handles dealing, betting rounds, hand evaluation, side pots). Discretized actions:
  `Fold / Check-Call / Raise ½-Pot / Raise Pot / All-in`.
- **Web app:** FastAPI + WebSockets + vanilla JS poker table (no Node build step).
  You sit in one seat; the trained policy plays the other five, in real time.

> **Note / honest caveat.** Poker is an imperfect-information game. PPO self-play
> produces a fun agent that beats weak play and visibly improves against its own past
> selves, but it is **not** guaranteed game-theoretically optimal (GTO) and can be
> exploited by a strong adversary. CFR / Deep-CFR is the route to GTO and is left as an
> optional future track.

## Project layout

```
poker_rl/
  poker_rl/
    constants.py          # action ids/labels, obs dim, blinds
    env/nlhe_env.py        # single-agent self-play Gymnasium wrapper (+ action_masks)
    env/opponent_pool.py   # frozen policy snapshots for opponent seats
    agents/                # random baseline + MaskablePPO inference wrapper
    train/                 # config, MaskablePPO training loop, snapshot callback
    eval/evaluate.py       # mbb/hand vs random or vs an earlier snapshot
  server/
    app.py                 # FastAPI: WebSocket /ws + static UI
    game_session.py        # live table state machine (human + AI seats)
    static/                # index.html, table.css, table.js
  scripts/
    with_env.sh            # runs commands with the right libstdc++ preloaded (see below)
    play_cli.py            # play a checkpoint in the terminal
  tests/                   # env + server sanity tests
```

## Setup

```bash
pip install -r requirements.txt
```

### Important: libstdc++ preload on this machine

The system `/lib64/libstdc++.so.6` is older than what `matplotlib` (pulled in by
stable-baselines3) needs. Conda ships a new enough one — the helper
`scripts/with_env.sh` preloads it. **Prefix RL/server commands with it:**

```bash
scripts/with_env.sh python -m poker_rl.train.train_ppo --smoke
```

(If you're on a machine without this issue, you can drop the prefix.)

## Train

```bash
# fast 2-player pipeline sanity check (~1 min)
scripts/with_env.sh python -m poker_rl.train.train_ppo --smoke

# full 6-max self-play run
scripts/with_env.sh python -m poker_rl.train.train_ppo

# watch training curves
tensorboard --logdir models/tb
```

Key signals in TensorBoard: `eval/mean_reward` (win rate vs random, in big blinds)
climbing above 0, and `selfplay/pool_snapshots` increasing as snapshots are frozen.

## Evaluate

```bash
# vs random opponents
scripts/with_env.sh python -m poker_rl.eval.evaluate --model models/nlhe_6max_final.zip --episodes 5000
# vs an earlier snapshot (self-play progress)
scripts/with_env.sh python -m poker_rl.eval.evaluate --model models/new.zip --opponent models/old.zip
```

Reports **mbb/hand** (milli-big-blinds per hand) with a 95% confidence interval.

## Pretrained model (skip training)

Download `best_model.zip` from the [latest release](https://github.com/Wavy-Hec/poker-rl/releases/latest)
and place it at `models/nlhe_6max/best_model.zip` (or point `POKER_MODEL` at it) —
the web table and CLI will pick it up automatically.

## Play (web)

```bash
scripts/with_env.sh uvicorn server.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

The server auto-loads the best available checkpoint (or plays random if none exists
yet, so the UI works before training finishes). Override with `POKER_MODEL=/path.zip`,
table size with `POKER_PLAYERS`, AI pace with `POKER_AI_PACE` (seconds).

## Play (terminal)

```bash
scripts/with_env.sh python scripts/play_cli.py --model models/nlhe_6max_final.zip
```

## Tests

```bash
POKER_AI_PACE=0 scripts/with_env.sh python -m pytest tests/ -q
```

## Roadmap / optional next steps

- Deep-CFR baseline + exploitability measurement ("how close to GTO").
- Adjustable difficulty (sample opponents from weaker snapshots).
- Subprocess vectorized rollouts with file-synced opponent pool (faster training).
- Richer UI (bet-size slider once continuous actions are added, hand history).

## License

MIT — see [LICENSE](LICENSE).
