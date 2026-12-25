#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Gomoku training entry point.

Usage::

    python -m gomoku_15_15.trainer
    python -m gomoku_15_15.trainer -rows 15 -columns 15 -n_in_row 5
"""

import argparse

from alphazero.module import AlphaZeroModule
from alphazero.trainer import (
    add_config_args,
    add_trainer_args,
    build_config_from_args,
    run_training,
    setup_logging,
)
from gomoku_15_15 import configure_module
from gomoku_15_15.config import GomokuConfig
from gomoku_15_15.game import GomokuGame


def main():
    parser = argparse.ArgumentParser(description="Train AlphaZero on Gomoku")
    add_trainer_args(parser, default_logpath="./gomoku_15_15/data/gomoku.log")
    add_config_args(parser, GomokuConfig)

    cli_args = parser.parse_args()
    setup_logging(cli_args.logpath, console=not cli_args.quiet)

    config = build_config_from_args(GomokuConfig, cli_args)

    module = AlphaZeroModule()
    configure_module(module)
    run_training(module, GomokuGame, config, max_iterations=cli_args.max_iterations)


if __name__ == "__main__":
    main()
