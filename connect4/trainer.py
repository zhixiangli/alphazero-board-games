#!/usr/bin/python3
#  -*- coding: utf-8 -*-

import argparse

from alphazero.module import AlphaZeroModule
from alphazero.trainer import (
    add_config_args,
    add_trainer_args,
    build_config_from_args,
    run_training,
    setup_logging,
)
from connect4 import configure_module
from connect4.config import Connect4Config
from connect4.game import Connect4Game


def main():
    parser = argparse.ArgumentParser(description="Train AlphaZero on Connect4")
    add_trainer_args(parser, default_logpath="./connect4/data/connect4.log")
    add_config_args(parser, Connect4Config)

    cli_args = parser.parse_args()
    setup_logging(cli_args.logpath, console=not cli_args.quiet)

    config = build_config_from_args(Connect4Config, cli_args)

    module = AlphaZeroModule()
    configure_module(module)
    run_training(module, Connect4Game, config, max_iterations=cli_args.max_iterations)


if __name__ == "__main__":
    main()
