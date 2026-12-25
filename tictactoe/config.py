#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Fast 3x3 Tic-Tac-Toe preset for smoke-testing and learning the codebase."""

from dataclasses import dataclass

from alphazero.config import AlphaZeroConfig


@dataclass
class TicTacToeConfig(AlphaZeroConfig):
    """Compact AlphaZero configuration for 3x3 Tic-Tac-Toe."""

    n_in_row: int = 3
    rows: int = 3
    columns: int = 3

    simulation_num: int = 50
    c_puct: float = 1.5
    temp_step: int = 4

    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25

    conv_filters: int = 32
    residual_block_num: int = 2

    batch_size: int = 64
    epochs: int = 5
    train_interval: int = 5
    lr: float = 1e-3
    max_sample_pool_size: int = 5000

    save_checkpoint_path: str = "./tictactoe/data/model"
    sample_pool_file: str = "./tictactoe/data/samples.pkl"

    def __post_init__(self):
        if (self.rows, self.columns, self.n_in_row) != (3, 3, 3):
            raise ValueError("TicTacToe requires rows=3, columns=3, and n_in_row=3")
