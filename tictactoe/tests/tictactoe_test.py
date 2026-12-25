#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Tests for the 3x3 Tic-Tac-Toe preset."""

import glob
import os
from unittest.mock import patch

import numpy
import pytest

from alphazero.game import Game
from alphazero.module import AlphaZeroModule
from alphazero.nnet import AlphaZeroNNet
from tictactoe import configure_module
from tictactoe.config import TicTacToeConfig
from tictactoe.game import ChessType, TicTacToeGame
from tictactoe.stdio_play import _format_action, _parse_move


@pytest.fixture
def ttt_game():
    return TicTacToeGame(TicTacToeConfig())


@pytest.mark.unit
def test_initial_state(ttt_game):
    board, player = ttt_game.get_initial_state()
    assert board == "." * 9
    assert player == ChessType.BLACK
    assert ttt_game.available_actions(board) == list(range(9))


@pytest.mark.unit
def test_next_player_alternates(ttt_game):
    assert ttt_game.next_player(ChessType.BLACK) == ChessType.WHITE
    assert ttt_game.next_player(ChessType.WHITE) == ChessType.BLACK
    with pytest.raises(AssertionError):
        ttt_game.next_player(ChessType.EMPTY)


@pytest.mark.unit
def test_next_state_places_piece_and_rejects_invalid(ttt_game):
    board, player = ttt_game.get_initial_state()
    board, player = ttt_game.next_state(board, 4, player)
    assert board[4] == ChessType.BLACK
    assert player == ChessType.WHITE
    assert 4 not in ttt_game.available_actions(board)

    with pytest.raises(ValueError):
        ttt_game.next_state(board, 4, player)
    with pytest.raises(ValueError):
        ttt_game.next_state(board, -1, player)
    with pytest.raises(ValueError):
        ttt_game.next_state(board, 9, player)


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    ],
)
@pytest.mark.parametrize("player", [ChessType.BLACK, ChessType.WHITE])
def test_all_win_lines_detected(ttt_game, line, player):
    cells = [ChessType.EMPTY] * 9
    for idx in line:
        cells[idx] = player
    board = "".join(cells)
    assert ttt_game.is_terminal_state(board, line[-1], player) == player


@pytest.mark.unit
def test_draw_and_non_terminal_states(ttt_game):
    # B W B / B B W / W B W -> draw (5 B, 4 W, no 3 in a row)
    draw_board = "BWBBBWWBW"
    assert ttt_game.is_terminal_state(draw_board, 7, ChessType.BLACK) == Game.DRAW

    # Full board where last move completes top row for B (5 B, 4 W)
    win_full = "BBBWWBWWB"
    assert ttt_game.is_terminal_state(win_full, 2, ChessType.BLACK) == ChessType.BLACK

    # Ongoing board
    ongoing = "B...W...."
    assert ttt_game.is_terminal_state(ongoing, 4, ChessType.WHITE) is None


@pytest.mark.unit
def test_canonical_form_swaps_channels(ttt_game):
    board = "B.W......"
    b_view = ttt_game.get_canonical_form(board, ChessType.BLACK)
    w_view = ttt_game.get_canonical_form(board, ChessType.WHITE)
    assert b_view.shape == (3, 3, 2)
    assert b_view[0, 0, 0] == 1 and b_view[0, 2, 1] == 1
    assert w_view[0, 2, 0] == 1 and w_view[0, 0, 1] == 1


@pytest.mark.unit
def test_augment_samples_d4_preserves_alignment(ttt_game):
    board = ttt_game.get_canonical_form("BW.......", ChessType.BLACK)
    policy = numpy.zeros(9)
    policy[0] = 0.7
    policy[1] = 0.3

    augmented = ttt_game.augment_samples([(board, policy, 1.0)])
    assert len(augmented) == 8
    seen = set()
    for aug_board, aug_policy, value in augmented:
        assert value == 1.0
        assert aug_board.shape == (3, 3, 2)
        assert aug_policy.shape == (9,)
        assert numpy.isclose(aug_policy.sum(), 1.0)
        b_idx = int(numpy.argmax(aug_board[:, :, 0].reshape(-1)))
        w_idx = int(numpy.argmax(aug_board[:, :, 1].reshape(-1)))
        assert numpy.isclose(aug_policy[b_idx], 0.7)
        assert numpy.isclose(aug_policy[w_idx], 0.3)
        seen.add(aug_board.tobytes())
    assert len(seen) == 8


@pytest.mark.unit
def test_config_defaults_and_validation():
    config = TicTacToeConfig()
    assert (config.rows, config.columns, config.n_in_row) == (3, 3, 3)
    assert config.action_space_size == 9
    assert "tictactoe" in config.save_checkpoint_path
    assert "tictactoe" in config.sample_pool_file
    with pytest.raises(ValueError):
        TicTacToeConfig(rows=3, columns=4)
    with pytest.raises(ValueError):
        TicTacToeConfig(rows=4, columns=4)


@pytest.mark.unit
def test_stdio_move_parse_and_format(ttt_game):
    assert _parse_move("A1", 3, 3) == 0
    assert _parse_move("b 2", 3, 3) == 4
    assert _parse_move("C3", 3, 3) == 8
    assert _parse_move("D1", 3, 3) is None
    assert _parse_move("A4", 3, 3) is None
    assert _parse_move("", 3, 3) is None
    assert _format_action(ttt_game, 4) == "B2"


@pytest.mark.integration
def test_configure_module_registers_tictactoe_nnet():
    module = AlphaZeroModule()
    configure_module(module)
    assert module.resolve_nnet_class(TicTacToeGame) is AlphaZeroNNet


@pytest.mark.integration
def test_trainer_main_wires_cli_config():
    from tictactoe import trainer as ttt_trainer

    with (
        patch.object(ttt_trainer, "run_training") as mock_run,
        patch.object(ttt_trainer, "setup_logging") as mock_logging,
        patch(
            "sys.argv",
            ["train-tictactoe", "--quiet", "--max-iterations", "2", "--epochs", "1"],
        ),
    ):
        ttt_trainer.main()

    mock_logging.assert_called_once_with(
        "./tictactoe/data/tictactoe.log", console=False
    )
    config = mock_run.call_args.args[2]
    assert isinstance(config, TicTacToeConfig)
    assert config.epochs == 1
    assert mock_run.call_args.kwargs["max_iterations"] == 2


@pytest.mark.integration
def test_end_to_end_training_smoke(tmp_path):
    ckpt_prefix = str(tmp_path / "data" / "model")
    sample_file = str(tmp_path / "data" / "samples.pkl")
    config = TicTacToeConfig(
        simulation_num=4,
        conv_filters=8,
        residual_block_num=1,
        batch_size=8,
        epochs=1,
        train_interval=2,
        save_checkpoint_path=ckpt_prefix,
        sample_pool_file=sample_file,
    )
    module = AlphaZeroModule()
    configure_module(module)
    rl = module.create_trainer(TicTacToeGame, config)
    rl.start(max_iterations=2)

    files = glob.glob(ckpt_prefix + "*.pt")
    assert len(files) == 1
    assert os.path.isfile(sample_file)

    reloaded = AlphaZeroNNet(TicTacToeGame(config), config)
    assert reloaded.load_checkpoint(ckpt_prefix)
