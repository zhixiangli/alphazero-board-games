# AlphaZero Board Games

[![CI](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhixiangli/alphazero-board-games/blob/master/notebooks/quickstart.ipynb)

English | [中文](README_zh.md)

AlphaZero Board Games is an Apache-2.0, ~1,000-LOC PyTorch implementation of AlphaZero (MCTS + residual policy/value network) for Gomoku (9×9, 15×15) and Connect4, with pretrained checkpoints so you can read the core in an afternoon and play immediately.

<p align="center">
  <img src="gomoku_15_15/assets/self_play.svg" alt="Gomoku 15×15 self-play game" width="420" />
</p>

## Quick start

### 1. Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

### 2. Clone and install

```bash
git clone --depth 1 https://github.com/zhixiangli/alphazero-board-games.git && cd alphazero-board-games
uv sync
```

On Linux and Windows, `uv sync` installs CPU-only PyTorch by default.

### 3. Play in the terminal

```bash
uv run play-gomoku9
uv run play-gomoku15
uv run play-connect4
```

You can also invoke the modules directly (for example `uv run python -m connect4.stdio_play`). Each command loads the pretrained checkpoint from its `data/` directory, prints the ASCII board, and prompts for your move (`Your move (B): ` by default).

For a quick 3×3 smoke test, train a Tic-Tac-Toe checkpoint first and then play with `uv run play-tictactoe` (no Tic-Tac-Toe `.pt` checkpoint is committed to the repository).

## Controls and options

- **Gomoku move format:** `E5` or `E 5` (`A1`–`I9` for 9×9, `A1`–`O15` for 15×15)
- **Connect4 move format:** column number `1`–`7` (example: `4`)
- **Tic-Tac-Toe move format:** `B2` or `B 2` (`A1`–`C3`)
- **Commands:** `help` (`h`, `?`), `quit` (`exit`, `q`)

Common CLI flags:

- `--human-color B|W` (default `B`, moves first)
- `--simulation-num N` (override MCTS simulations per AI move)
- `--checkpoint-path PATH_PREFIX` (override checkpoint prefix)

Example:

```bash
uv run python -m connect4.stdio_play --human-color W --simulation-num 400
```

## What's included

```text
alphazero/                  Shared core (~1,000 LOC: game API, MCTS, network, RL loop, trainer, stdio runner)
gomoku_9_9/                 9×9 Gomoku preset, trainer, stdio player, and pretrained checkpoint
gomoku_15_15/               15×15 Gomoku preset, trainer, stdio player, and pretrained checkpoint
connect4/                   Connect4 preset, trainer, stdio player, and pretrained checkpoint
tictactoe/                  3×3 Tic-Tac-Toe smoke-test and template preset (no committed checkpoint)
scripts/eval.py             Baseline evaluator against Random and rollout-based Pure MCTS
scripts/bench_comparison.py Reproducible head-to-head benchmark against pinned external Gomoku checkpoints
notebooks/quickstart.ipynb  Colab-ready CPU walkthrough (train, strip weights, evaluate, inspect MCTS)
docs/add-a-game.md          Guide and architecture diagram for adding a new game
docs/comparison-benchmark.md Full Gomoku comparison methodology, pinned hashes, tables, and caveats
```

Gomoku (9×9, 15×15) and Connect4 each ship with a pretrained `.pt` checkpoint in their `data/` directory.

## Train models

```bash
uv run train-gomoku9
uv run train-gomoku15
uv run train-connect4
uv run train-tictactoe --max-iterations 50
```

Trainers log to **both stdout and a log file** (`./gomoku_9_9/data/gomoku.log`, `./gomoku_15_15/data/gomoku.log`, `./connect4/data/connect4.log`, or `./tictactoe/data/tictactoe.log`) and run until interrupted (`Ctrl+C`) unless `--max-iterations N` is given. Pass `--quiet` (`-q`) to suppress stdout while keeping the log file, `--log-path` (`--logpath` / `-logpath`) to change the log destination, and `--<field-name>` (plus `--<field_name>` and legacy `-<field_name>`) to override any config dataclass field:

```bash
uv run train-gomoku15 --simulation-num 1200 --train-interval 20 --max-iterations 40 --log-path ./run.log
```

### Weights-only checkpoints

Training saves full checkpoints (`{"model", "optimizer"}`) so runs can resume. For inference or sharing, you can omit optimizer state (~3× smaller files) while staying backward-compatible with `AlphaZeroNNet.load_checkpoint` (which accepts both full and weights-only `.pt` files):

```python
from alphazero.nnet import create_weights_only_checkpoint

create_weights_only_checkpoint(
    "connect4/data/model.1771199333074.pt",
    "/tmp/connect4.weights.pt",
)
```

`AlphaZeroNNet.save_checkpoint(prefix, weights_only=True)` also writes a weights-only checkpoint directly.

## Evaluate checkpoints

Run `scripts/eval.py` to pit a checkpoint against a uniform `random` player and a rollout-based UCT `pure-mcts` baseline (`c = sqrt(2)`, one random playout per expanded leaf), alternating who moves first:

```bash
uv run python scripts/eval.py --game connect4 --opponent both --games 50 --simulation-num 50 --pure-mcts-sims 50 --seed 42
```

Baseline results for the bundled checkpoints (PyTorch `2.15.0+cpu`, `--threads 2`, `--seed 42`, 50 games each alternating first player; `Score = (W + 0.5 * D) / Games`):

| Game | Opponent | Games | AZ sims | Opp sims | W / D / L | Score | Time (s) |
|---|---|---:|---:|---:|---|---:|---:|
| `connect4` | random | 50 | 50 | — | 50 / 0 / 0 | 100.0% | 21.42 |
| `connect4` | pure-mcts | 50 | 50 | 50 | 49 / 0 / 1 | 98.0% | 46.60 |
| `gomoku_9_9` | random | 50 | 50 | — | 50 / 0 / 0 | 100.0% | 15.08 |
| `gomoku_9_9` | pure-mcts | 50 | 50 | 50 | 50 / 0 / 0 | 100.0% | 37.55 |
| `gomoku_15_15` | random | 50 | 25 | — | 50 / 0 / 0 | 100.0% | 14.50 |
| `gomoku_15_15` | pure-mcts | 50 | 25 | 25 | 50 / 0 / 0 | 100.0% | 56.96 |

For `gomoku_15_15`, the run above used `--simulation-num 25 --pure-mcts-sims 25` to keep 2-thread CPU runtime around a minute; for `tictactoe`, pass `--checkpoint-path` (or `--allow-untrained` for a smoke test).

## Run tests

```bash
uv sync --dev
uv run pytest
uv run pytest -m "not slow"
uv run pytest -m slow
```

`pytest` is configured via `pytest.ini` (`pythonpath = .`, `--import-mode=importlib`). Tests live under `alphazero/tests/`, `gomoku_9_9/tests/`, `gomoku_15_15/tests/`, `connect4/tests/`, `tictactoe/tests/`, and `scripts/tests/`, with markers `unit`, `integration`, and `slow`.

## Continuous Integration

GitHub Actions runs on every pull request and push to `master` using Python 3.12 and `uv`:

```bash
uv sync --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Comparison

| Repository | License | Framework / Python era | Games | Pretrained weights | Core readability / size |
|---|---|---|---|---|---|
| `alphazero-board-games` (this repo) | Apache-2.0 | PyTorch 2.x, Python 3.12+, `uv` | Gomoku (9×9, 15×15), Connect4 | Yes (all 3 presets, `.pt`) | ~1,000 LOC in `alphazero/` (single framework) |
| [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) | MIT | Multi-framework (PyTorch 1.11, Keras 2.9, TF 2.9 pinned in `requirements.txt`) | Othello, Connect4, Gobang, TicTacToe (2D/3D), Dots and Boxes, Santorini, Tafl, RTS | Selected games (Othello, TicTacToe, Dots and Boxes) | Compact core (`Coach`, `MCTS`, `Arena`); many per-game and per-framework wrappers |
| [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku) | MIT | Theano/Lasagne default; optional PyTorch (>=0.2), TF, Keras; Python >=2.7 (2018) | Gomoku (configurable; defaults 6×6, 8×8) | Yes (6×6 4-in-row, 8×8 5-in-row; Theano/NumPy format) | Small, flat single-game scripts |
| [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch) | None specified | PyTorch, Jupyter notebooks (2023) | TicTacToe, ConnectFour | Yes (TicTacToe, ConnectFour `.pt`) | 10 sequential tutorial notebooks (not a packaged library) |
| [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero) | MIT | PyTorch 2.0, Gym 0.25, Python 3.10 target (2023–2024) | Go, freestyle Gomoku | Yes (Go 9×9, Gomoku 13×13 `.ckpt`) | Larger multi-module pipeline (MCTS v1/v2, rating, SGF evaluation) |

### Pretrained Gomoku strength

Paired, color-swapped freestyle (`>= 5`) head-to-head results across the three repositories that ship pretrained Gomoku checkpoints (matched 400 MCTS simulations per move using each repo's native input encoding and PUCT constants; larger boards masked to the smaller arena):

| Rank | Repository (checkpoint) | Native board | Matched 400-sim H2H vs this repo | Equal-CPU-time proxy |
|---:|---|---|---|---|
| **1** | `alphazero-board-games` (`15×15` / `9×9`) | **15×15**, **9×9** | — *(only repo shipping 15×15 & 9×9 weights)* | — |
| —\* | [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero) (`training_steps_219000.ckpt`) | 13×13 | Lost **3–2–23** vs `15×15` centered (`14.3%`, `p = 0.00098`); lost **10–2–16** corner-aligned (`39.3%`, `p = 0.34`) | Lost **4–2–22** vs `15×15` (`600` vs `400` sims, `p = 0.012`) |
| —\* | [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku) (`best_policy_8_8_5.model`) | 8×8 | Lost **11–54–35** vs `9×9` (`38.0%`, `p = 0.00075`); **14–25–17** vs `15×15` (`47.3%`, `p = 1.0`) | Lost **17–39–24** vs `9×9` (`1000` vs `400` sims, `699` vs `698 ms/mv`, `p = 0.44`) |
| N/A | [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) | 15×15 code | N/A (no pretrained Gobang weights shipped) | — |
| N/A | [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch) | None | N/A (no Gomoku/Gobang implementation) | — |

\*`michaelnny/alpha_zero` (13×13) and `junxiaosong/AlphaZero_Gomoku` (8×8) are not ranked against each other across non-comparable native board sizes (in an embedded 8×8 H2H, `junxiaosong_m1` beat embedded `michaelnny_219k` `13–7–4`, `p = 0.070`).

Key caveats (full tables, pinned commit SHAs, SHA-256 digests, and checkpoint checks in [docs/comparison-benchmark.md](docs/comparison-benchmark.md)):

- **Embedded board sizes & `15×15` outer-ring weakness:** Shipped checkpoints have fixed, non-matching board sizes, so H2H masks the larger board down to the smaller arena (within this repo, `az_9x9` beats embedded `az_15x15` `16–7–1` on 9×9). Because `az_15x15` (`padding=1`) has weak edge defense on its raw outer ring (`row/col 0, 14`), we report both centered `[1:14, 1:14]` (shields that ring) and corner-aligned `[0:13, 0:13]` (exposes two raw edges; `az_15x15` still won `16–2–10` with `0` losses on those raw edges).
- **Equal-time & repo-default settings:** The runner uses single-leaf PUCT (`num_parallel=1`), so we include equal-CPU-time proxies (`600` sequential sims for `michaelnny` to cover its ~1.38× `batch=8` CPU speedup; `1,000` sims for `junxiaosong`'s smaller CNN). At repo-default sims (`900` vs `400`, not equal-budget), `az_15x15` beat `michaelnny_219k` `17–0–3` (`85.0%`, `p = 0.039`).
- **Shipped checkpoints, not algorithm efficiency:** Rankings reflect each repo's pretrained weights rather than equal-compute retraining from scratch.

Reproduce locally (downloads and SHA-256-verifies upstream checkpoints into `/tmp/alphazero-bench-cache`):

```bash
uv run python scripts/bench_comparison.py --preset full
```

## When NOT to use / Limitations

- **CPU-only currently:** Training and inference run on CPU only; CUDA and MPS support are not implemented yet.
- **No batched MCTS leaf evaluation yet:** Simulations evaluate one leaf node at a time, limiting throughput on larger boards.
- **Outer-ring edge-tactic weakness in `gomoku_15_15`:** The bundled 15×15 checkpoint (`padding=1`) can miss tactical blocks directly on `row/col 0` or `14`.
- **No external-engine Elo ladder yet:** Benchmarks cover Random, Pure MCTS, and sibling AlphaZero repos ([docs/comparison-benchmark.md](docs/comparison-benchmark.md)), not Elo ratings against specialized C++ engines such as Rapfi or Gomocup entrants.
- **No GUI or browser demo yet:** Interactive play is terminal ASCII only.

## FAQ

**How long does it take to read?**  
The shared `alphazero/` package is ~1,000 lines across 9 files, so you can read it in an afternoon. Start with `game.py`, `mcts.py`, `nnet.py`, and `rl.py`.

**Does it run on CPU?**  
Yes. The codebase currently runs on CPU only, and `uv sync` installs CPU-only PyTorch wheels on Linux and Windows by default.

**Where do training logs go?**  
Trainers log to stdout by default and also append to `./gomoku_9_9/data/gomoku.log`, `./gomoku_15_15/data/gomoku.log`, `./connect4/data/connect4.log`, or `./tictactoe/data/tictactoe.log`. Pass `--quiet` (`-q`) to disable stdout, `--log-path /path/to/file.log` (or legacy `-logpath`) to change the file path, and `--max-iterations N` to stop automatically (otherwise press `Ctrl+C`).

**How do I play Connect4 vs Gomoku?**  
Run `uv run python -m connect4.stdio_play` and enter a column number (`1`–`7`). For Gomoku, run `uv run python -m gomoku_9_9.stdio_play` or `uv run python -m gomoku_15_15.stdio_play` and enter coordinates like `E5` or `E 5`. Both accept `--human-color B|W` and `--simulation-num N`.

**How do I pit Gomoku engines against each other?**  
Use [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle), a companion cross-language Gomoku arena that runs AlphaZero, Alpha-Beta, and custom agents over a stdio JSON protocol.

## Related & Write-up

- **Arena:** [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle) to pit Gomoku engines against each other.
- **Write-up:** [How I Built a Readable AlphaZero From Scratch — A Deep Dive Into the Code](https://dev.to/zhixiangli/how-i-built-a-readable-alphazero-from-scratch-a-deep-dive-into-the-code-4dn) on DEV Community.
- **Quickstart notebook:** [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) (runs in Google Colab or locally on CPU).
- **Add a game:** See [docs/add-a-game.md](docs/add-a-game.md) for the `Game` contract, architecture diagram, and checklist.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Author:** More repositories at [github.com/zhixiangli](https://github.com/zhixiangli).
- **Papers and references:**
  - [AlphaGo: The story so far](https://deepmind.google/research/alphago/)
  - [AlphaGo Zero: Starting from scratch](https://deepmind.google/blog/alphago-zero-starting-from-scratch/)
  - [AlphaZero: Shedding new light on chess, shogi, and Go](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)

## License

Licensed under [Apache-2.0](LICENSE).
