#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Tic-Tac-Toe training entry point."""

import argparse

from alphazero.module import AlphaZeroModule
from alphazero.trainer import (
    add_config_args,
    add_trainer_args,
    build_config_from_args,
    run_training,
    setup_logging,
)
from tictactoe import configure_module
from tictactoe.config import TicTacToeConfig
from tictactoe.game import TicTacToeGame


def main():
    parser = argparse.ArgumentParser(description="Train AlphaZero on Tic-Tac-Toe")
    add_trainer_args(parser, default_logpath="./tictactoe/data/tictactoe.log")
    add_config_args(parser, TicTacToeConfig)

    cli_args = parser.parse_args()
    setup_logging(cli_args.logpath, console=not cli_args.quiet)

    config = build_config_from_args(TicTacToeConfig, cli_args)

    module = AlphaZeroModule()
    configure_module(module)
    run_training(module, TicTacToeGame, config, max_iterations=cli_args.max_iterations)


if __name__ == "__main__":
    main()
