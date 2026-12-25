# AlphaZero Board Games

[![CI](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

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
uv run python -m gomoku_9_9.stdio_play
uv run python -m gomoku_15_15.stdio_play
uv run python -m connect4.stdio_play
```

Each command loads the pretrained checkpoint from its `data/` directory, prints the ASCII board, and prompts for your move (`Your move (B): ` by default).

## Controls and options

- **Gomoku move format:** `E5` or `E 5` (`A1`–`I9` for 9×9, `A1`–`O15` for 15×15)
- **Connect4 move format:** column number `1`–`7` (example: `4`)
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
alphazero/      Shared core (~1,000 LOC across 9 files: game API, MCTS, network, RL loop, trainer, stdio runner)
gomoku_9_9/     9×9 Gomoku preset, trainer, stdio player, and pretrained checkpoint
gomoku_15_15/   15×15 Gomoku preset, trainer, stdio player, and pretrained checkpoint
connect4/       Connect4 preset, trainer, stdio player, and pretrained checkpoint
```

Each game ships with a pretrained `.pt` checkpoint in its `data/` directory.

## Train models

```bash
uv run python -m gomoku_9_9.trainer
uv run python -m gomoku_15_15.trainer
uv run python -m connect4.trainer
```

Trainers currently log to `./gomoku_9_9/data/gomoku.log`, `./gomoku_15_15/data/gomoku.log`, and `./connect4/data/connect4.log` rather than stdout, and run until interrupted (`Ctrl+C`). Override the log destination with `-logpath` and any config dataclass field with `-<field_name>`:

```bash
uv run python -m gomoku_15_15.trainer -simulation_num 1200 -train_interval 20 -logpath ./run.log
```

## Run tests

```bash
uv sync --dev
uv run pytest
uv run pytest -m "not slow"
uv run pytest -m slow
```

`pytest` is configured via `pytest.ini` (`pythonpath = .`, `--import-mode=importlib`). Tests live under `alphazero/tests/`, `gomoku_9_9/tests/`, `gomoku_15_15/tests/`, and `connect4/tests/`, with markers `unit`, `integration`, and `slow`.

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

## When NOT to use / Limitations

- **CPU-only currently:** Training and inference run on CPU only; CUDA and MPS support are not implemented yet.
- **No batched MCTS leaf evaluation yet:** Simulations evaluate one leaf node at a time, limiting throughput on larger boards.
- **No published Elo or win-rate table yet:** Playing strength for the included checkpoints is not benchmarked yet (tracked in Issues).
- **No GUI or browser demo yet:** Interactive play is terminal ASCII only.

## FAQ

**How long does it take to read?**  
The shared `alphazero/` package is ~1,000 lines across 9 files, so you can read it in an afternoon. Start with `game.py`, `mcts.py`, `nnet.py`, and `rl.py`.

**Does it run on CPU?**  
Yes. The codebase currently runs on CPU only, and `uv sync` installs CPU-only PyTorch wheels on Linux and Windows by default.

**Where do training logs go?**  
Trainers write to `./gomoku_9_9/data/gomoku.log`, `./gomoku_15_15/data/gomoku.log`, or `./connect4/data/connect4.log` instead of stdout. Pass `-logpath /path/to/file.log` to change the path, and press `Ctrl+C` to stop training.

**How do I play Connect4 vs Gomoku?**  
Run `uv run python -m connect4.stdio_play` and enter a column number (`1`–`7`). For Gomoku, run `uv run python -m gomoku_9_9.stdio_play` or `uv run python -m gomoku_15_15.stdio_play` and enter coordinates like `E5` or `E 5`. Both accept `--human-color B|W` and `--simulation-num N`.

**How do I pit Gomoku engines against each other?**  
Use [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle), a companion cross-language Gomoku arena that runs AlphaZero, Alpha-Beta, and custom agents over a stdio JSON protocol.

## Related & Write-up

- **Arena:** [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle) to pit Gomoku engines against each other.
- **Write-up:** [How I Built a Readable AlphaZero From Scratch — A Deep Dive Into the Code](https://dev.to/zhixiangli/how-i-built-a-readable-alphazero-from-scratch-a-deep-dive-into-the-code-4dn) on DEV Community.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Author:** More repositories at [github.com/zhixiangli](https://github.com/zhixiangli).
- **Papers and references:**
  - [AlphaGo: The story so far](https://deepmind.google/research/alphago/)
  - [AlphaGo Zero: Starting from scratch](https://deepmind.google/blog/alphago-zero-starting-from-scratch/)
  - [AlphaZero: Shedding new light on chess, shogi, and Go](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)

## License

Licensed under [Apache-2.0](LICENSE).
