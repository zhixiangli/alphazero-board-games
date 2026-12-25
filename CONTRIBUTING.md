# Contributing

Contributions are welcome. Keep pull requests small, focused on one change, and easy to review.

## Local setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/zhixiangli/alphazero-board-games.git && cd alphazero-board-games
uv sync --dev
```

## Checks before opening a PR

Run the same checks used in CI against `master`:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

For quicker iteration while editing, run `uv run pytest -m "not slow"`. Run `uv run ruff format .` to fix formatting.

## Adding a new game

See [docs/add-a-game.md](docs/add-a-game.md) for the full walkthrough and architecture diagram. Use `tictactoe/` as the smallest standalone template (or `connect4/` for non-square / gravity-based boards):

1. Create a `<game>/` package and subclass `Game` from `alphazero/game.py`, implementing `get_initial_state`, `next_state`, `is_terminal_state`, `available_actions`, `get_canonical_form`, and `next_player` (plus optional hooks such as `augment_samples`).
2. Add a config dataclass subclassing `AlphaZeroConfig` from `alphazero/config.py`.
3. Register the game and network in `<game>/__init__.py` via `configure_module`, then add `trainer.py` (reusing `alphazero/trainer.py`) and `stdio_play.py` (reusing `run_stdio_game` from `alphazero/stdio_play.py`).
4. Add `"<game>*"` to `[tool.setuptools.packages.find]` in `pyproject.toml`.
5. Add unit and integration tests under `<game>/tests/` matching `pytest.ini` markers (`unit`, `integration`, `slow`).

## Guidelines

- Target the `master` branch with focused PRs (separate bug fixes, refactors, and docs changes).
- Include tests for behavior changes and bug fixes.
- Do not commit large training logs, sample pools, or unnecessary binary artifacts.
