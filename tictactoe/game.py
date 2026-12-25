#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Standalone 3x3 Tic-Tac-Toe implementation of the AlphaZero Game contract."""

import numpy

from alphazero.game import Game

_WIN_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


class ChessType:
    BLACK = "B"
    WHITE = "W"
    EMPTY = "."


class TicTacToeGame(Game):
    """3x3 Tic-Tac-Toe backed by a 9-character row-major string."""

    def __init__(self, args):
        self.args = args

    def get_initial_state(self):
        return ChessType.EMPTY * 9, ChessType.BLACK

    def next_player(self, player):
        assert player != ChessType.EMPTY
        return ChessType.BLACK if player == ChessType.WHITE else ChessType.WHITE

    def next_state(self, board, action, player):
        if not 0 <= action < 9:
            raise ValueError(f"Action {action} is out of range")
        if board[action] != ChessType.EMPTY:
            raise ValueError(f"Cell {action} is already occupied")
        new_board = board[:action] + player + board[action + 1 :]
        return new_board, self.next_player(player)

    def is_terminal_state(self, board, action, player):
        for a, b, c in _WIN_LINES:
            if board[a] == board[b] == board[c] == player:
                return player
        if ChessType.EMPTY not in board:
            return Game.DRAW
        return None

    def available_actions(self, board):
        return [i for i, cell in enumerate(board) if cell == ChessType.EMPTY]

    def get_canonical_form(self, board, player):
        opponent = self.next_player(player)
        feature = numpy.zeros((3, 3, 2))
        for idx, cell in enumerate(board):
            if cell == player:
                feature[idx // 3, idx % 3, 0] = 1
            elif cell == opponent:
                feature[idx // 3, idx % 3, 1] = 1
        return feature

    def to_board(self, board):
        return numpy.array(list(board), dtype="U1").reshape(3, 3)

    def augment_samples(self, samples):
        augmented = []
        for board, policy, value in samples:
            grid = policy.reshape(3, 3)
            for k in range(4):
                rot_b = numpy.rot90(board, -k, axes=(0, 1))
                rot_p = numpy.rot90(grid, -k)
                augmented.append((rot_b.copy(), rot_p.reshape(-1).copy(), value))
                augmented.append(
                    (
                        numpy.flip(rot_b, axis=1).copy(),
                        numpy.flip(rot_p, axis=1).reshape(-1).copy(),
                        value,
                    )
                )
        return augmented
