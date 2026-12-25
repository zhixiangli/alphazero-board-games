#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Play Gomoku (15x15) against a trained AlphaZero model via stdio.

Reuses the board-size-agnostic Gomoku stdio helpers from ``gomoku_9_9``.
"""

from gomoku_15_15.config import GomokuConfig
from gomoku_15_15.game import ChessType, GomokuGame
from gomoku_9_9.stdio_play import _parse_move, run_stdio_game

__all__ = ["_parse_move", "main", "run_stdio_game"]


def main():
    run_stdio_game(GomokuConfig, GomokuGame, ChessType, title="Gomoku 15x15")


if __name__ == "__main__":
    main()
