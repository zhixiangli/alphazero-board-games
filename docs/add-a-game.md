# Adding a New Game

This guide walks through adding a two-player, deterministic, perfect-information board game to `alphazero-board-games`. Use `tictactoe/` as the smallest standalone template (~88 LOC for `game.py`) or `connect4/` when your game is non-square or has restricted moves (gravity).

## Architecture Overview

Every game plugs into the shared `alphazero/` core through `Game`, `AlphaZeroConfig`, and `AlphaZeroModule`. You do not need to modify `MCTS`, `RL`, or `AlphaZeroNNet` unless your board cannot be encoded as a 2-channel `(rows, columns, 2)` tensor.

```mermaid
flowchart LR
    Game["YourGame (Game subclass)"] --> Mod["AlphaZeroModule"]
    Cfg["YourConfig (AlphaZeroConfig)"] --> Mod
    NNet["AlphaZeroNNet (default)"] --> Mod
    Mod --> RL["RL self-play loop"]
    RL --> MCTS["MCTS (PUCT search)"]
    MCTS --> Game
    MCTS --> NNet
    Trainer["your_game/trainer.py"] --> Mod
    Stdio["your_game/stdio_play.py"] --> MCTS
```

## Package Dependencies (Gomoku Preset Note)

New games should stay **standalone** and import only from `alphazero/`.

Historically `gomoku_9_9` and `gomoku_15_15` cross-imported each other. They now follow a strict **one-way** dependency: `gomoku_9_9` owns the board-size-agnostic `GomokuGame` and shared Gomoku stdio helpers, and `gomoku_15_15` reuses both with its own 15×15 config, entry points, and checkpoint.

```mermaid
flowchart TD
    AZ["alphazero/ (shared core)"]
    C4["connect4/"] --> AZ
    TTT["tictactoe/"] --> AZ
    G9["gomoku_9_9/"] --> AZ
    G15["gomoku_15_15/"] --> G9
    G15 --> AZ
```

`gomoku_9_9` never imports from `gomoku_15_15`. Prefer not introducing sibling dependencies for new games unless the second package is purely a different board-size preset of the same rules.

## Step-by-Step Checklist

Create a top-level package `mygame/` with the following files:

```text
mygame/
  __init__.py          # configure_module(module)
  config.py            # MyGameConfig(AlphaZeroConfig)
  game.py              # ChessType + MyGame(Game)
  trainer.py           # CLI entry point calling alphazero.trainer helpers
  stdio_play.py        # CLI entry point calling alphazero.stdio_play.run_stdio_game
  tests/
    mygame_test.py     # unit and integration tests
```

### 1. Implement `mygame/game.py`

Subclass `alphazero.game.Game` and keep all methods **pure and stateless** (store only immutable config on `self`).

Required methods:

| Method | Signature | Contract |
|---|---|---|
| `get_initial_state` | `() -> (board, player)` | Return the empty board and first player id. `board` **must be hashable** (for example a string or tuple) because `MCTS` keys dictionaries by `(board, player)`. |
| `next_player` | `(player) -> player` | Return the opponent's identifier. |
| `next_state` | `(board, action, player) -> (new_board, next_player)` | Return a new board after applying `action` (`0 <= action < rows * columns`) for `player` without mutating `board`. |
| `is_terminal_state` | `(board, action, player) -> winner \| Game.DRAW \| None` | Evaluate the state reached after `player` played `action`. Return the winning player id, `Game.DRAW` for a draw, or `None` if play continues. |
| `available_actions` | `(board) -> list[int]` | Return all legal action indices for `board`. |
| `get_canonical_form` | `(board, player) -> numpy.ndarray` | Return a `(rows, columns, 2)` array from `player`'s perspective: channel `0` is `player`'s pieces, channel `1` is the opponent's pieces. |

Optional hooks:

- `compute_reward(winner, player)`: already implemented (`1` win, `-1` loss, `0` when `winner == Game.DRAW`).
- `augment_samples(samples)`: expands `(board, policy, value)` tuples via board symmetries (for example 8-fold D4 in `tictactoe/game.py` and `gomoku_9_9/game.py`, horizontal flip in `connect4/game.py`). Keep board and flattened policy transforms aligned.
- `log_status(board, counts, actions)`: optional logging hook invoked after each MCTS move.

### 2. Define `mygame/config.py`

Subclass `AlphaZeroConfig` from `alphazero/config.py` with defaults for `rows`, `columns`, search budget, network size, and persistence paths:

```python
from dataclasses import dataclass
from alphazero.config import AlphaZeroConfig


@dataclass
class MyGameConfig(AlphaZeroConfig):
    rows: int = 3
    columns: int = 3
    simulation_num: int = 50
    save_checkpoint_path: str = "./mygame/data/model"
    sample_pool_file: str = "./mygame/data/samples.pkl"
```

### 3. Register in `mygame/__init__.py`

```python
from alphazero.nnet import AlphaZeroNNet
from mygame.game import MyGame


def configure_module(module):
    module.register(MyGame, AlphaZeroNNet)
    return module
```

### 4. Add `mygame/trainer.py`

Reuse `add_trainer_args`, `add_config_args`, `setup_logging`, `build_config_from_args`, and `run_training` from `alphazero.trainer` so your game automatically inherits default console logging, `--quiet`, `--max-iterations`, `--log-path`, and `-field` / `--field` / `--kebab-field` config overrides. See `tictactoe/trainer.py` for the full template.

### 5. Add `mygame/stdio_play.py`

Define `ChessType` with `BLACK` and `WHITE` attributes (used by `alphazero.stdio_play.build_args_parser` for `--human-color`), plus `_parse_move`, `_format_action`, and `_print_board`, and pass them to `run_stdio_game`. If user input maps indirectly to a board index (like Connect4 column drops), also pass `resolve_action`. See `tictactoe/stdio_play.py` or `connect4/stdio_play.py`.

### 6. Register the Package, Scripts, and Evaluator

1. Add `"mygame*"` to `[tool.setuptools.packages.find]` in `pyproject.toml`.
2. Add `play-mygame` and `train-mygame` entries under `[project.scripts]` in `pyproject.toml`.
3. Optionally register `"mygame": (MyGameConfig, MyGame)` in `GAME_REGISTRY` inside `scripts/eval.py`.
4. Re-sync the editable environment: `uv sync --dev`.

### 7. Add Tests and Verify

Add `mygame/tests/mygame_test.py` using `pytest.ini` markers (`unit`, `integration`, `slow`):

- Initial state, `next_player`, legal/illegal `next_state`, and `available_actions`
- Win, draw, and non-terminal detection (including wins on the final empty square)
- Canonical form channel swapping for player 2
- Symmetry augmentation preserving board-to-policy alignment
- `configure_module`, `trainer.main`, and a bounded smoke run with `RL.start(max_iterations=2)` writing to `tmp_path`

Run the checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Do not commit large training logs, `samples.pkl`, or unnecessary `.pt` binaries.
