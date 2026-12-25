#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Tests for scripts/eval.py."""

import json
import random

import numpy
import pytest

from alphazero.nnet import AlphaZeroNNet
from scripts.eval import (
    GAME_REGISTRY,
    AlphaZeroPlayer,
    PureMCTSPlayer,
    RandomPlayer,
    evaluate,
    format_results,
    main,
    play_game,
)
from tictactoe.config import TicTacToeConfig
from tictactoe.game import ChessType, TicTacToeGame


@pytest.fixture
def ttt():
    config = TicTacToeConfig(
        simulation_num=4,
        conv_filters=8,
        residual_block_num=1,
    )
    return config, TicTacToeGame(config)


@pytest.mark.unit
def test_game_registry_contains_all_presets():
    assert set(GAME_REGISTRY.keys()) == {
        "connect4",
        "gomoku_9_9",
        "gomoku_15_15",
        "tictactoe",
    }


@pytest.mark.unit
def test_random_player_selects_legal_moves(ttt):
    _, game = ttt
    player = RandomPlayer(game, random.Random(0))
    board = "B.W.B...."
    legal = set(game.available_actions(board))
    for _ in range(20):
        assert player.select_action(board, ChessType.WHITE) in legal


@pytest.mark.unit
def test_pure_mcts_takes_immediate_win(ttt):
    _, game = ttt
    # B has 0 and 1; action 2 wins immediately.
    board = "BB.WW...."
    player = PureMCTSPlayer(game, simulation_num=40, rng=random.Random(1))
    assert player.select_action(board, ChessType.BLACK) == 2


@pytest.mark.unit
def test_pure_mcts_blocks_immediate_threat(ttt):
    _, game = ttt
    # B threatens row 0 (0, 1 -> 2). W to move must block at 2.
    board = "BB..W...."
    player = PureMCTSPlayer(game, simulation_num=200, rng=random.Random(2))
    assert player.select_action(board, ChessType.WHITE) == 2


@pytest.mark.unit
def test_pure_mcts_beats_random_on_tictactoe(ttt):
    _, game = ttt
    candidate = PureMCTSPlayer(game, simulation_num=80, rng=random.Random(3))
    opponent = RandomPlayer(game, rng=random.Random(4))
    result = evaluate(
        game=game,
        candidate=candidate,
        opponent=opponent,
        opponent_name="random",
        game_name="tictactoe",
        num_games=20,
        az_sims=80,
    )
    assert result.wins + result.draws + result.losses == 20
    assert result.wins > result.losses
    assert result.score_rate >= 0.7


@pytest.mark.unit
def test_evaluate_alternates_starting_player(ttt):
    _, game = ttt
    starts = []

    class _RecordingRandom(RandomPlayer):
        def __init__(self, g, rng, label):
            super().__init__(g, rng)
            self.label = label
            self.moved = False

        def reset(self):
            self.moved = False

        def select_action(self, board, player):
            if board == "." * 9:
                starts.append(self.label)
            return super().select_action(board, player)

    cand = _RecordingRandom(game, random.Random(10), "cand")
    opp = _RecordingRandom(game, random.Random(11), "opp")
    evaluate(game, cand, opp, "random", "tictactoe", num_games=6, az_sims=4)
    assert starts == ["cand", "opp", "cand", "opp", "cand", "opp"]


@pytest.mark.unit
def test_play_game_returns_valid_outcome(ttt):
    _, game = ttt
    p1 = RandomPlayer(game, random.Random(5))
    p2 = RandomPlayer(game, random.Random(6))
    outcome = play_game(game, p1, p2)
    assert outcome in {ChessType.BLACK, ChessType.WHITE, game.DRAW}


@pytest.mark.unit
def test_format_results_markdown_and_json(ttt):
    _, game = ttt
    res = evaluate(
        game,
        RandomPlayer(game, random.Random(1)),
        RandomPlayer(game, random.Random(2)),
        opponent_name="random",
        game_name="tictactoe",
        num_games=4,
        az_sims=10,
    )
    md = format_results([res], fmt="markdown")
    assert "| Game | Opponent |" in md
    assert "| `tictactoe` |" in md

    text = format_results([res], fmt="text")
    assert "tictactoe" in text
    assert "random" in text

    parsed = json.loads(format_results([res], fmt="json"))
    assert len(parsed) == 1
    assert parsed[0]["game"] == "tictactoe"
    assert parsed[0]["games"] == 4


@pytest.mark.integration
def test_alphazero_player_and_cli_smoke(tmp_path, capsys):
    random.seed(0)
    numpy.random.seed(0)
    config = TicTacToeConfig(
        simulation_num=4,
        conv_filters=32,
        residual_block_num=2,
    )
    game = TicTacToeGame(config)
    nnet = AlphaZeroNNet(game, config)
    ckpt_path = nnet.save_checkpoint(str(tmp_path / "model"), weights_only=True)

    az = AlphaZeroPlayer(game, nnet, config, rng=random.Random(7))
    az.reset()
    board, player = game.get_initial_state()
    assert az.select_action(board, player) in game.available_actions(board)

    main(
        [
            "--game",
            "tictactoe",
            "--opponent",
            "both",
            "--games",
            "2",
            "--simulation-num",
            "4",
            "--pure-mcts-sims",
            "4",
            "--checkpoint-path",
            ckpt_path,
            "--seed",
            "42",
            "--format",
            "json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert {row["opponent"] for row in out} == {"random", "pure-mcts"}
    assert all(row["games"] == 2 for row in out)


@pytest.mark.unit
def test_cli_errors_when_checkpoint_missing(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--game",
                "tictactoe",
                "--checkpoint-path",
                str(tmp_path / "missing"),
                "--games",
                "2",
                "--simulation-num",
                "4",
            ]
        )


@pytest.mark.unit
def test_cli_allows_untrained_flag(tmp_path, capsys):
    main(
        [
            "--game",
            "tictactoe",
            "--opponent",
            "random",
            "--games",
            "2",
            "--simulation-num",
            "4",
            "--checkpoint-path",
            str(tmp_path / "missing"),
            "--allow-untrained",
            "--format",
            "json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 1
