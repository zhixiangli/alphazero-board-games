# AlphaZero Board Games

[![CI](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/alphazero-board-games/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhixiangli/alphazero-board-games/blob/master/notebooks/quickstart.ipynb)

English | [中文](README_zh.md)

`alphazero-board-games` is an Apache-2.0 PyTorch AlphaZero implementation (MCTS + residual policy/value network) for Gomoku (9×9, 15×15) and Connect4 in **~860 SLOC** (1,113 lines across 9 files in [`alphazero/`](alphazero/)). It ships pretrained `.pt` checkpoints for all three presets and ranks **#1** in paired, color-swapped freestyle Gomoku head-to-head play against sibling open-source AlphaZero repos that ship pretrained Gomoku weights.

<p align="center">
  <img src="gomoku_15_15/assets/self_play.svg" alt="Gomoku 15×15 self-play game" width="420" />
</p>

## Comparison

| Repository | License | Stack / Python era | Games | Pretrained weights | Core layout |
| --- | --- | --- | --- | --- | --- |
| **`alphazero-board-games`** (this repo) | Apache-2.0 | PyTorch 2.x, Python 3.12+, `uv` | Gomoku (9×9, 15×15), Connect4, Tic-Tac-Toe template | Yes (all 3 presets, `.pt`) | 9 files in `alphazero/` (~860 SLOC, single framework) |
| [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) | MIT | PyTorch 1.11, Keras 2.9, TF 2.9 pinned | Othello, Connect4, Gobang, TicTacToe, Dots and Boxes, Santorini, Tafl, RTS | Selected games (no Gobang weights) | Compact core; many per-game / per-framework wrappers |
| [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku) | MIT | Theano/Lasagne default; optional PyTorch/TF/Keras (Python >=2.7, 2018) | Gomoku (defaults 6×6, 8×8) | Yes (6×6 4-in-row, 8×8 5-in-row; Theano/NumPy) | Flat single-game scripts |
| [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch) | None specified | PyTorch, Jupyter notebooks (2023) | TicTacToe, ConnectFour | Yes (TicTacToe, ConnectFour `.pt`) | 10 tutorial notebooks (not a packaged library) |
| [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero) | MIT | PyTorch 2.0, Gym 0.25, Python 3.10 (2023-2024) | Go, freestyle Gomoku | Yes (Go 9×9, Gomoku 13×13 `.ckpt`) | Multi-module pipeline (MCTS v1/v2, rating, SGF eval) |

### Pretrained Gomoku Strength

Paired, color-swapped freestyle (5 or more in a row) head-to-head results across the three repos that ship pretrained Gomoku checkpoints (400 MCTS simulations per move using each repo's native input encoding and PUCT constants; larger boards masked to the smaller arena). Full tables, pinned SHAs, SHA-256 digests, and methodology live in [docs/comparison-benchmark.md](docs/comparison-benchmark.md).

| Rank | Repository (checkpoint) | Native board | Matched 400-sim H2H vs. this repo | Equal-CPU-time proxy |
| ---: | --- | --- | --- | --- |
| **1** | **`alphazero-board-games`** (`15×15` / `9×9`) | **15×15**, **9×9** | *(Only repo shipping 15×15 and 9×9 weights)* | - |
| -\* | [michaelnny/alpha_zero](https://github.com/michaelnny/alpha_zero) (`training_steps_219000.ckpt`) | 13×13 | Lost **3-2-23** vs. `15×15` centered (`14.3%`, `p = 0.00098`, `-311 ΔElo`); lost **10-2-16** corner-aligned (`39.3%`, `p = 0.34`) | Lost **4-2-22** vs. `15×15` (`600` vs. `400` sims, `p = 0.012`) |
| -\* | [junxiaosong/AlphaZero_Gomoku](https://github.com/junxiaosong/AlphaZero_Gomoku) (`best_policy_8_8_5.model`) | 8×8 | Lost **11-54-35** vs. `9×9` (`38.0%`, `p = 0.00075`, `-85 ΔElo`); **14-25-17** vs. `15×15` (`47.3%`, `p = 1.0`) | Lost **17-39-24** vs. `9×9` (`1000` vs. `400` sims, `699` vs. `698 ms/mv`, `p = 0.44`) |
| N/A | [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) | 15×15 code | No pretrained Gobang weights shipped | - |
| N/A | [foersterrobert/AlphaZeroFromScratch](https://github.com/foersterrobert/AlphaZeroFromScratch) | None | No Gomoku implementation | - |

*\*`michaelnny/alpha_zero` (13×13) and `junxiaosong/AlphaZero_Gomoku` (8×8) are not ranked against each other across non-comparable native board sizes (embedded on 8×8, `junxiaosong_m1` beat `michaelnny_219k` `13-7-4`, `p = 0.070`).*

Fairness disclosures:

- **Embedded arenas and `15×15` outer-ring weakness:** Fixed-size heads require masking the larger board down to the smaller arena (internally, `az_9x9` beats embedded `az_15x15` `16-7-1` on 9×9). Because `az_15x15` (`padding=1`) has weak defense on its raw outer ring (`row/col 0, 14`), both centered `[1:14, 1:14]` and corner-aligned `[0:13, 0:13]` (exposing two raw edges; `az_15x15` still won `16-2-10` with `0` losses on those raw edges) are reported.
- **Equal-time and repo-default budgets:** The harness uses single-leaf PUCT (`num_parallel=1`), so equal-CPU-time proxies give `michaelnny` `600` sequential sims (covering its ~1.38× `batch=8` CPU speedup) and `junxiaosong` `1,000` sims (matching wall-clock time). At repo-default sims (`900` vs. `400`), `az_15x15` beat `michaelnny_219k` `17-0-3` (`85.0%`, `p = 0.039`).
- **Pretrained checkpoints only:** Results measure shipped weights rather than equal-compute retraining from scratch.

Reproduce locally (downloads and SHA-256-verifies upstream checkpoints into `/tmp/alphazero-bench-cache`):

```bash
uv run python scripts/bench_comparison.py --preset full
```

## Quick Start

Requires Python `3.12+` and [uv](https://docs.astral.sh/uv/). On Linux and Windows, `uv sync` installs CPU-only PyTorch by default.

```bash
git clone --depth 1 https://github.com/zhixiangli/alphazero-board-games.git && cd alphazero-board-games
uv sync

uv run play-gomoku9       # Play 9x9 Gomoku against pretrained checkpoint
uv run play-gomoku15      # Play 15x15 Gomoku against pretrained checkpoint
uv run play-connect4      # Play Connect4 against pretrained checkpoint
```

Move formats and flags:

- **Moves:** `E5` or `E 5` for Gomoku (`A1`-`I9` / `A1`-`O15`), column `1`-`7` for Connect4, `A1`-`C3` for Tic-Tac-Toe; commands `help` (`h`, `?`) and `quit` (`exit`, `q`).
- **Flags:** `--human-color B|W` (default `B`), `--simulation-num N`, `--checkpoint-path PATH_PREFIX`. Example: `uv run play-connect4 --human-color W --simulation-num 400`.
- **Colab:** Open [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) for a CPU walkthrough (train, strip weights, evaluate, inspect MCTS).

## Train and Export

```bash
uv run train-gomoku9
uv run train-gomoku15
uv run train-connect4
uv run train-tictactoe --max-iterations 50   # Smoke test (no committed checkpoint), then uv run play-tictactoe
```

Trainers log to both stdout and `<game>/data/<game>.log` until `Ctrl+C` or `--max-iterations N`. Pass `--quiet` (`-q`) to silence stdout, `--log-path` to relocate the log, and `--<field-name>` to override any config dataclass field:

```bash
uv run train-gomoku15 --simulation-num 1200 --train-interval 20 --max-iterations 40 --log-path ./run.log
```

**Weights-only checkpoints:** Training saves full `{"model", "optimizer"}` checkpoints for resuming. Pass `weights_only=True` to `AlphaZeroNNet.save_checkpoint` or call `create_weights_only_checkpoint(src, dst)` from `alphazero.nnet` for ~3× smaller inference files (backward-compatible with `load_checkpoint`).

**Browser ONNX demo (`web/`):** The repository includes an ONNX exporter ([`scripts/export_onnx.py`](scripts/export_onnx.py)) and a WebAssembly browser client ([`web/`](web/)) for Connect4, 9×9 Gomoku, and 15×15 Gomoku (deployed manually via [`.github/workflows/pages.yml`](.github/workflows/pages.yml); GitHub Pages is not currently hosted). Export and verify models locally:

```bash
uv run --no-sync --with onnx --with onnxscript --with onnxruntime \
  python scripts/export_onnx.py --preset all --output-dir dist/models --verify
```

## Baseline Evaluation

`scripts/eval.py` pits each bundled checkpoint against uniform `random` and rollout-based UCT `pure-mcts` (`c = sqrt(2)`), alternating first player (`PyTorch 2.15.0+cpu`, `--threads 2`, `--seed 42`, 50 games each):

| Game | Opponent | Games | AZ sims | Opp sims | W / D / L | Score | Time (s) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `connect4` | `random` | 50 | 50 | - | 50 / 0 / 0 | 100.0% | 21.42 |
| `connect4` | `pure-mcts` | 50 | 50 | 50 | 49 / 0 / 1 | 98.0% | 46.60 |
| `gomoku_9_9` | `random` | 50 | 50 | - | 50 / 0 / 0 | 100.0% | 15.08 |
| `gomoku_9_9` | `pure-mcts` | 50 | 50 | 50 | 50 / 0 / 0 | 100.0% | 37.55 |
| `gomoku_15_15` | `random` | 50 | 25 | - | 50 / 0 / 0 | 100.0% | 14.50 |
| `gomoku_15_15` | `pure-mcts` | 50 | 25 | 25 | 50 / 0 / 0 | 100.0% | 56.96 |

```bash
uv run python scripts/eval.py --game connect4 --opponent both --games 50 --simulation-num 50 --pure-mcts-sims 50 --seed 42
```

## Layout and Tests

```text
alphazero/                   Shared core (9 files, ~860 SLOC / 1,113 lines: Game, MCTS, ResNet, RL, trainer, stdio)
gomoku_9_9/ gomoku_15_15/    Gomoku presets, trainers, stdio players, and pretrained .pt checkpoints
connect4/ tictactoe/         Connect4 (pretrained .pt) and 3x3 Tic-Tac-Toe template (no checkpoint)
scripts/                     eval.py, bench_comparison.py, export_onnx.py
web/                         Browser MCTS + ONNX Runtime Web client and unit tests
notebooks/quickstart.ipynb   Colab-ready CPU walkthrough
docs/                        add-a-game.md, comparison-benchmark.md
```

Run lint, format checks, and tests (matching CI):

```bash
uv sync --dev
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## Limitations

- **CPU-only training and inference:** CUDA and MPS support are not implemented yet.
- **Single-leaf MCTS evaluation:** Simulations evaluate one leaf at a time (no batched leaf inference yet).
- **15×15 outer-ring edge tactics:** The bundled `gomoku_15_15` checkpoint (`padding=1`) can miss tactical blocks directly on `row/col 0` or `14`.
- **No specialized C++ engine ladder:** Benchmarks compare against Random, Pure MCTS, and sibling AlphaZero repos, not C++ Gomoku engines such as Rapfi or Gomocup entrants.

## Related and License

- **Companion arena:** [zhixiangli/gomoku-battle](https://github.com/zhixiangli/gomoku-battle) (cross-language JavaFX + headless Elo Gomoku arena with AlphaZero and Alpha-Beta adapters)
- **Code walkthrough:** [How I Built a Readable AlphaZero From Scratch](https://dev.to/zhixiangli/how-i-built-a-readable-alphazero-from-scratch-a-deep-dive-into-the-code-4dn) (DEV Community)
- **Guides:** [Add a game](docs/add-a-game.md) · [Comparison benchmark](docs/comparison-benchmark.md) · [Contributing](CONTRIBUTING.md)
- **Papers:** [AlphaGo](https://deepmind.google/research/alphago/) · [AlphaGo Zero](https://deepmind.google/blog/alphago-zero-starting-from-scratch/) · [AlphaZero](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)
- **License:** [Apache-2.0](LICENSE) · [More projects by @zhixiangli](https://github.com/zhixiangli)
