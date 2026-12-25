#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Play 3x3 Tic-Tac-Toe against a trained AlphaZero model via stdio."""

import re

from alphazero.stdio_play import run_stdio_game
from tictactoe.config import TicTacToeConfig
from tictactoe.game import ChessType, TicTacToeGame

_COLUMNS = "ABC"


def _format_action(game, action):
    row, col = divmod(action, game.args.columns)
    return f"{_COLUMNS[col]}{row + 1}"


def _parse_move(text, rows, columns):
    normalized = text.strip().upper()
    match = re.fullmatch(r"([A-Z])\s*(\d+)", normalized)
    if not match:
        return None
    col = ord(match.group(1)) - ord("A")
    row = int(match.group(2)) - 1
    if 0 <= row < rows and 0 <= col < columns:
        return row * columns + col
    return None


def _print_board(game, board):
    matrix = game.to_board(board)
    print("\n  " + " ".join(_COLUMNS[: game.args.columns]))
    for i in range(game.args.rows):
        print(f"{i + 1} " + " ".join(matrix[i]))
    print()


def main():
    run_stdio_game(
        config_class=TicTacToeConfig,
        game_class=TicTacToeGame,
        chess_type=ChessType,
        title="Tic-Tac-Toe",
        description="Play 3x3 Tic-Tac-Toe against a trained model",
        parse_move=_parse_move,
        format_action=_format_action,
        print_board=_print_board,
        help_message="Enter a cell coordinate from A1 to C3 (example: B2 or B 2).",
        invalid_move_message="That move doesn't work. Pick an empty cell from A1 to C3.",
    )


if __name__ == "__main__":
    main()
