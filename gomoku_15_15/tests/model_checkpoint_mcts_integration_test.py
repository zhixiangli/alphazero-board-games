#!/usr/bin/python3
#  -*- coding: utf-8 -*-

import pytest

from alphazero.tests.checkpoint_mcts_integration_test_utils import (
    assert_best_actions_from_checkpoint_in_expected_set,
)
from gomoku_15_15.config import GomokuConfig
from gomoku_15_15.game import ChessType, GomokuGame


@pytest.mark.integration
@pytest.mark.parametrize(
    "board,player,expected_best_actions",
    [
        # Case 1 (input): BLACK horizontal four at row 7, cols 7-10.
        # Focus window (rows 6-8, cols 6-11):
        #      c6 c7 c8 c9 c10 c11
        # r6    .  .  .  .   .   .
        # r7    .  B  B  B   B   .
        # r8    .  .  .  .   .   .
        # Expected output: winning extension at either end {111, 116}.
        (
            "B[7,7];W[0,0];B[7,8];W[0,1];B[7,9];W[0,2];B[7,a];W[0,3]",
            ChessType.BLACK,
            {7 * 15 + 6, 7 * 15 + 11},
        ),
        # Case 2 (input): BLACK vertical four at col 7, rows 7-10.
        # Focus window (rows 6-11, cols 6-8):
        #      c6 c7 c8
        # r6    .  .  .
        # r7    .  B  .
        # r8    .  B  .
        # r9    .  B  .
        # r10   .  B  .
        # r11   .  .  .
        # Expected output: winning extension at either end {97, 172}.
        (
            "B[7,7];W[0,0];B[8,7];W[0,1];B[9,7];W[0,2];B[a,7];W[0,3]",
            ChessType.BLACK,
            {6 * 15 + 7, 11 * 15 + 7},
        ),
        # Case 3 (input): BLACK main-diagonal four (6,6)-(9,9).
        # Focus window (rows/cols 5-10):
        #      c5 c6 c7 c8 c9 c10
        # r5    .  .  .  .  .   .
        # r6    .  B  .  .  .   .
        # r7    .  .  B  .  .   .
        # r8    .  .  .  B  .   .
        # r9    .  .  .  .  B   .
        # r10   .  .  .  .  .   .
        # Expected output: winning extension at either end {80, 160}.
        (
            "B[6,6];W[0,0];B[7,7];W[0,1];B[8,8];W[0,2];B[9,9];W[0,3]",
            ChessType.BLACK,
            {5 * 15 + 5, 10 * 15 + 10},
        ),
        # Case 4 (input): BLACK anti-diagonal four (6,10)-(9,7).
        # Focus window (rows 5-10, cols 6-11):
        #      c6 c7 c8 c9 c10 c11
        # r5    .  .  .  .   .   .
        # r6    .  .  .  .   B   .
        # r7    .  .  .  B   .   .
        # r8    .  .  B  .   .   .
        # r9    .  B  .  .   .   .
        # r10   .  .  .  .   .   .
        # Expected output: winning extension at either end {86, 156}.
        (
            "B[6,a];W[0,0];B[7,9];W[0,1];B[8,8];W[0,2];B[9,7];W[0,3]",
            ChessType.BLACK,
            {5 * 15 + 11, 10 * 15 + 6},
        ),
        # Case 5 (input): WHITE has single-ended horizontal four at row 7,
        # cols 11-14 (against the right edge); BLACK has scattered stones at
        # (0,0), (0,2), (1,0), (1,2) with no 4-in-a-row.
        # Focus window (rows 6-8, cols 9-14):
        #      c9 c10 c11 c12 c13 c14
        # r6    .   .   .   .   .   .
        # r7    .   .   W   W   W   W
        # r8    .   .   .   .   .   .
        # Expected output: forced defensive block {115} -> row=7,col=10.
        pytest.param(
            "B[0,0];W[7,b];B[0,2];W[7,c];B[1,0];W[7,d];B[1,2];W[7,e]",
            ChessType.BLACK,
            {7 * 15 + 10},
            marks=pytest.mark.xfail(
                reason="pretrained checkpoint does not yet block forced edge-four at default sims",
                strict=True,
            ),
        ),
    ],
    ids=[
        "horizontal_win",
        "vertical_win",
        "diagonal_win",
        "anti_diagonal_win",
        "defensive_block",
    ],
)
def test_model_checkpoint_and_mcts_select_expected_tactical_actions(
    board, player, expected_best_actions
):
    config = GomokuConfig()
    game = GomokuGame(config)

    assert_best_actions_from_checkpoint_in_expected_set(
        config=config,
        game=game,
        board=board,
        player=player,
        expected_best_actions=expected_best_actions,
        simulation_num=160,
        checkpoint_dir="gomoku_15_15/data",
    )
