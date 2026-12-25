#!/usr/bin/python3
#  -*- coding: utf-8 -*-

import argparse
import logging
import unittest
from dataclasses import fields
from unittest.mock import patch, MagicMock

from alphazero.trainer import (
    add_config_args,
    add_trainer_args,
    build_config_from_args,
    run_training,
    setup_logging,
)
from gomoku_9_9.config import GomokuConfig


class TestAddConfigArgs(unittest.TestCase):
    def test_adds_all_config_fields(self):
        """All GomokuConfig fields are present as CLI arguments."""
        parser = argparse.ArgumentParser()
        add_config_args(parser, GomokuConfig)
        args = parser.parse_args([])
        expected = {f.name for f in fields(GomokuConfig)}
        self.assertEqual(expected, set(vars(args).keys()))

    def test_cli_overrides(self):
        """CLI values override defaults."""
        parser = argparse.ArgumentParser()
        add_config_args(parser, GomokuConfig)
        args = parser.parse_args(["-batch_size", "64", "-lr", "0.001"])
        self.assertEqual(args.batch_size, 64)
        self.assertAlmostEqual(args.lr, 0.001)

    def test_cli_accepts_double_dash_and_kebab_case_aliases(self):
        """CLI accepts --snake_case and --kebab-case aliases for config fields."""
        parser = argparse.ArgumentParser()
        add_config_args(parser, GomokuConfig)
        args = parser.parse_args(
            [
                "--batch_size",
                "64",
                "--simulation-num",
                "25",
                "--n-in-row",
                "4",
                "--lr",
                "0.002",
            ]
        )
        self.assertEqual(args.batch_size, 64)
        self.assertEqual(args.simulation_num, 25)
        self.assertEqual(args.n_in_row, 4)
        self.assertAlmostEqual(args.lr, 0.002)

    def test_cli_parses_convolution_kernel_pair(self):
        parser = argparse.ArgumentParser()
        add_config_args(parser, GomokuConfig)

        args = parser.parse_args(["-conv_kernel", "3,5"])

        self.assertEqual(args.conv_kernel, (3, 5))

    def test_defaults_match_config(self):
        """Argparse defaults match the dataclass defaults."""
        parser = argparse.ArgumentParser()
        add_config_args(parser, GomokuConfig)
        args = parser.parse_args([])
        self.assertEqual(args.save_checkpoint_path, "./gomoku_9_9/data/model")
        self.assertEqual(args.sample_pool_file, "./gomoku_9_9/data/samples.pkl")
        self.assertEqual(args.simulation_num, 400)
        self.assertEqual(args.rows, 9)
        self.assertEqual(args.n_in_row, 5)


class TestAddTrainerArgs(unittest.TestCase):
    def test_defaults(self):
        parser = argparse.ArgumentParser()
        add_trainer_args(parser, default_logpath="./run.log")
        args = parser.parse_args([])
        self.assertEqual(args.logpath, "./run.log")
        self.assertFalse(args.quiet)
        self.assertIsNone(args.max_iterations)

    def test_parses_quiet_logpath_and_max_iterations_aliases(self):
        parser = argparse.ArgumentParser()
        add_trainer_args(parser, default_logpath="./default.log")
        args = parser.parse_args(
            ["--log-path", "./custom.log", "--quiet", "--max-iterations", "5"]
        )
        self.assertEqual(args.logpath, "./custom.log")
        self.assertTrue(args.quiet)
        self.assertEqual(args.max_iterations, 5)

        args_short = parser.parse_args(
            ["-logpath", "./legacy.log", "-q", "-max_iterations", "0"]
        )
        self.assertEqual(args_short.logpath, "./legacy.log")
        self.assertTrue(args_short.quiet)
        self.assertEqual(args_short.max_iterations, 0)

    def test_rejects_negative_max_iterations(self):
        parser = argparse.ArgumentParser()
        add_trainer_args(parser, default_logpath="./default.log")
        with self.assertRaises(SystemExit):
            parser.parse_args(["--max-iterations", "-1"])


class TestBuildConfigFromArgs(unittest.TestCase):
    def test_builds_correct_config(self):
        """build_config_from_args returns a valid config instance."""
        parser = argparse.ArgumentParser()
        add_config_args(parser, GomokuConfig)
        cli_args = parser.parse_args(["-batch_size", "128"])
        config = build_config_from_args(GomokuConfig, cli_args)
        self.assertIsInstance(config, GomokuConfig)
        self.assertEqual(config.batch_size, 128)
        self.assertEqual(config.rows, 9)

    def test_ignores_extra_args(self):
        """Extra CLI flags not in the config are silently ignored."""
        parser = argparse.ArgumentParser()
        parser.add_argument("-logpath", default="./log")
        add_config_args(parser, GomokuConfig)
        cli_args = parser.parse_args([])
        config = build_config_from_args(GomokuConfig, cli_args)
        self.assertIsInstance(config, GomokuConfig)
        self.assertFalse(hasattr(config, "logpath"))


class TestRunTraining(unittest.TestCase):
    def test_calls_module_and_starts_training(self):
        """run_training wires module, loads checkpoint, and starts."""
        mock_module = MagicMock()
        mock_trainer = MagicMock()
        mock_module.create_trainer.return_value = mock_trainer

        config = MagicMock()
        config.save_checkpoint_path = "/tmp/model"

        game_class = type("FakeGame", (), {})

        run_training(mock_module, game_class, config)

        mock_module.create_trainer.assert_called_once_with(game_class, config)
        mock_trainer.nnet.load_checkpoint.assert_called_once_with("/tmp/model")
        mock_trainer.start.assert_called_once()

    def test_forwards_max_iterations_to_trainer_start(self):
        """run_training forwards max_iterations to trainer.start."""
        mock_module = MagicMock()
        mock_trainer = MagicMock()
        mock_module.create_trainer.return_value = mock_trainer

        config = MagicMock()
        config.save_checkpoint_path = "/tmp/model"

        run_training(mock_module, type("FakeGame", (), {}), config, max_iterations=3)

        mock_trainer.start.assert_called_once_with(max_iterations=3)


class TestSetupLogging(unittest.TestCase):
    @patch("alphazero.trainer.logging")
    def test_adds_file_and_console_handlers_by_default(self, mock_logging):
        """setup_logging adds file and console handlers by default."""
        mock_root = MagicMock()
        mock_logging.getLogger.return_value = mock_root
        setup_logging("/tmp/test.log")
        self.assertEqual(mock_root.addHandler.call_count, 2)
        mock_root.setLevel.assert_called_once()

    @patch("alphazero.trainer.logging")
    def test_console_false_adds_file_handler_only(self, mock_logging):
        """setup_logging omits the console handler when console=False."""
        mock_root = MagicMock()
        mock_logging.getLogger.return_value = mock_root
        setup_logging("/tmp/test.log", console=False)
        self.assertEqual(mock_root.addHandler.call_count, 1)

    def test_creates_parent_directory(self):
        """setup_logging creates parent directories if they don't exist."""
        import tempfile
        import os
        import shutil

        tmpdir = tempfile.mkdtemp()
        logpath = os.path.join(tmpdir, "subdir", "nested", "test.log")
        root_logger = logging.getLogger()
        existing_handlers = set(root_logger.handlers)
        try:
            setup_logging(logpath)
            self.assertTrue(os.path.exists(logpath))
        finally:
            for handler in set(root_logger.handlers) - existing_handlers:
                root_logger.removeHandler(handler)
                handler.close()
            shutil.rmtree(tmpdir)

    def test_is_idempotent_for_the_same_log_path_and_console(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            logpath = os.path.join(tmpdir, "training.log")
            root_logger = logging.getLogger()
            existing_handlers = set(root_logger.handlers)
            try:
                setup_logging(logpath)
                setup_logging(logpath)
                owned_file_handlers = [
                    handler
                    for handler in root_logger.handlers
                    if getattr(handler, "_alphazero_log_path", None)
                    == os.path.abspath(logpath)
                ]
                owned_console_handlers = [
                    handler
                    for handler in root_logger.handlers
                    if getattr(handler, "_alphazero_console_handler", False)
                ]
                self.assertEqual(len(owned_file_handlers), 1)
                self.assertEqual(len(owned_console_handlers), 1)
            finally:
                for handler in set(root_logger.handlers) - existing_handlers:
                    root_logger.removeHandler(handler)
                    handler.close()


class TestGomokuTrainerMain(unittest.TestCase):
    def test_main_is_importable(self):
        """gomoku_9_9.trainer.main exists and is callable."""
        from gomoku_9_9.trainer import main

        self.assertTrue(callable(main))

    @patch("gomoku_9_9.trainer.run_training")
    @patch("gomoku_9_9.trainer.setup_logging")
    def test_main_wires_correctly(self, mock_logging, mock_run):
        """main() parses args, builds config, and calls run_training."""
        from gomoku_9_9.trainer import main

        with patch(
            "sys.argv", ["trainer", "-rows", "9", "-columns", "9", "-n_in_row", "3"]
        ):
            main()
        mock_run.assert_called_once()
        args, _ = mock_run.call_args
        # args[2] is the config
        config = args[2]
        self.assertEqual(config.rows, 9)
        self.assertEqual(config.columns, 9)
        self.assertEqual(config.n_in_row, 3)
        self.assertEqual(config.save_checkpoint_path, "./gomoku_9_9/data/model")
        self.assertEqual(config.sample_pool_file, "./gomoku_9_9/data/samples.pkl")
        mock_logging.assert_called_once_with(
            "./gomoku_9_9/data/gomoku.log", console=True
        )
        _, kwargs = mock_run.call_args
        self.assertIsNone(kwargs["max_iterations"])

    @patch("gomoku_9_9.trainer.run_training")
    @patch("gomoku_9_9.trainer.setup_logging")
    def test_main_quiet_and_max_iterations(self, mock_logging, mock_run):
        from gomoku_9_9.trainer import main

        with patch("sys.argv", ["trainer", "--quiet", "--max-iterations", "4"]):
            main()
        mock_logging.assert_called_once_with(
            "./gomoku_9_9/data/gomoku.log", console=False
        )
        _, kwargs = mock_run.call_args
        self.assertEqual(kwargs["max_iterations"], 4)

    def test_all_game_trainers_forward_console_and_max_iterations(self):
        from connect4 import trainer as connect4_trainer
        from gomoku_15_15 import trainer as gomoku15_trainer

        cases = [
            (gomoku15_trainer, "./gomoku_15_15/data/gomoku.log"),
            (connect4_trainer, "./connect4/data/connect4.log"),
        ]
        for mod, default_log in cases:
            with (
                self.subTest(module=mod.__name__),
                patch.object(mod, "run_training") as mock_run,
                patch.object(mod, "setup_logging") as mock_logging,
                patch("sys.argv", ["trainer", "--quiet", "--max-iterations", "2"]),
            ):
                mod.main()
            mock_logging.assert_called_once_with(default_log, console=False)
            self.assertEqual(mock_run.call_args.kwargs["max_iterations"], 2)


if __name__ == "__main__":
    unittest.main()
