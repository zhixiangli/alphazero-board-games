#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Offline unit tests for scripts/bench_comparison.py."""

from __future__ import annotations

import hashlib
import math
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import bench_comparison as bc


class _DummyAdapter(bc.ModelAdapter):
    """Minimal deterministic adapter for PUCTPlayer unit tests."""

    def __init__(self, board_size: int, biased_action: int | None = None):
        self.name = "dummy"
        self.repo = "test"
        self.board_size = board_size
        self.c_puct = 1.5
        self.c_puct_base = None
        self.renormalize_prior = True
        self.default_sims = 10
        self._biased_action = biased_action

    def predict(self, board, history, to_play):
        n = self.board_size * self.board_size
        if self._biased_action is not None:
            probs = np.full(n, 0.01 / max(1, n - 1), dtype=np.float32)
            probs[self._biased_action] = 0.99
        else:
            probs = np.full(n, 1.0 / n, dtype=np.float32)
        return probs, 0.0


def _make_board(size: int, stones: list[tuple[int, int, int]]) -> np.ndarray:
    b = np.zeros(size * size, dtype=np.int8)
    for r, c, p in stones:
        b[r * size + c] = p
    return b


@pytest.mark.unit
@pytest.mark.parametrize(
    "coords,expected_win",
    [
        ([(4, 2), (4, 3), (4, 4), (4, 5), (4, 6)], True),  # horizontal 5
        ([(1, 3), (2, 3), (3, 3), (4, 3), (5, 3)], True),  # vertical 5
        ([(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)], True),  # main diag 5
        ([(1, 6), (2, 5), (3, 4), (4, 3), (5, 2)], True),  # anti diag 5
        ([(4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6)], True),  # freestyle overline
        ([(4, 2), (4, 3), (4, 4), (4, 5)], False),  # only 4
    ],
)
def test_check_win_all_directions_and_overline(coords, expected_win):
    size = 9
    b = _make_board(size, [(r, c, 1) for r, c in coords])
    last = coords[-1][0] * size + coords[-1][1]
    assert bc.check_win(b, size, last, 1) is expected_win

    edge_coords = [(0, 2), (0, 3), (0, 4), (0, 5), (0, 6)]
    be = _make_board(size, [(r, c, -1) for r, c in edge_coords])
    assert bc.winning_touches_border(be, size, 0 * size + 6, -1) is True
    bi = _make_board(size, [(4, c, 1) for c in range(2, 7)])
    assert bc.winning_touches_border(bi, size, 4 * size + 6, 1) is False


@pytest.mark.unit
@pytest.mark.parametrize("size,count", [(8, 50), (9, 12), (13, 14), (15, 12)])
def test_make_openings_unique_and_50_on_8x8(size, count):
    openings = bc.make_openings(size, count)
    assert len(openings) == count
    assert openings[0] == []
    seen = set()
    for op in openings:
        key = tuple(op)
        assert key not in seen
        seen.add(key)
        assert len(set(op)) == len(op)
        assert all(0 <= m < size * size for m in op)


@pytest.mark.unit
def test_ensure_checkpoint_rejects_corrupt_cache(tmp_path: Path):
    spec = bc.UPSTREAM_CHECKPOINTS["junxiaosong_m1"]
    target = tmp_path / spec.filename
    target.write_bytes(b"tampered bytes")
    called = False

    def fail_fetcher(url, dst):
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="SHA-256"):
        bc.ensure_checkpoint("junxiaosong_m1", tmp_path, fetcher=fail_fetcher)
    assert called is False


@pytest.mark.unit
def test_ensure_checkpoint_no_download_missing(tmp_path: Path):
    spec = bc.UPSTREAM_CHECKPOINTS["michaelnny_219k"]
    with pytest.raises(FileNotFoundError, match=spec.filename):
        bc.ensure_checkpoint("michaelnny_219k", tmp_path, allow_download=False)


@pytest.mark.unit
def test_ensure_checkpoint_downloads_and_cleans_up_bad_tmp(tmp_path: Path, monkeypatch):
    payload = b"valid checkpoint payload"
    digest = hashlib.sha256(payload).hexdigest()
    spec = bc.CheckpointSpec("fake", "o/r", "abc123", "p/model.bin", digest)
    monkeypatch.setitem(bc.UPSTREAM_CHECKPOINTS, "fake", spec)

    def bad_fetcher(url, dst):
        Path(dst).write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="SHA-256"):
        bc.ensure_checkpoint("fake", tmp_path, fetcher=bad_fetcher)
    assert list(tmp_path.iterdir()) == []

    def good_fetcher(url, dst):
        assert url == spec.url
        Path(dst).write_bytes(payload)

    got = bc.ensure_checkpoint("fake", tmp_path, fetcher=good_fetcher)
    assert got == tmp_path / spec.filename
    assert got.read_bytes() == payload


class _EvilPayload:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


@pytest.mark.unit
def test_load_junxiaosong_params_blocks_unsafe_global(tmp_path: Path):
    p = tmp_path / "evil.model"
    p.write_bytes(pickle.dumps(_EvilPayload()))
    with pytest.raises(pickle.UnpicklingError):
        bc.load_junxiaosong_params(p)


@pytest.mark.unit
def test_load_junxiaosong_params_accepts_numpy_arrays(tmp_path: Path):
    arrays = [
        np.array([[1.0, -2.0]], dtype=np.float32),
        np.array([3.5], dtype=np.float32),
    ]
    p = tmp_path / "ok.model"
    p.write_bytes(pickle.dumps(arrays, protocol=4))
    loaded = bc.load_junxiaosong_params(p)
    assert len(loaded) == 2
    assert np.array_equal(loaded[0], arrays[0])
    assert np.array_equal(loaded[1], arrays[1])


@pytest.mark.unit
def test_build_michaelnny_obs_matches_history_replay():
    size = 13
    moves = [(6, 6), (6, 7), (7, 6), (7, 7), (8, 6), (5, 6), (5, 7), (4, 8), (6, 5)]
    b = np.zeros(size * size, dtype=np.int8)
    hist = []
    tp = 1
    for r, c in moves:
        m = r * size + c
        b[m] = tp
        hist.append(m)
        tp = -tp
    # After 9 moves (odd), White (-1) is to play.
    obs = bc.build_michaelnny_obs(b, hist, tp)
    assert obs.shape == (17, 13, 13)
    assert obs.dtype == np.float32
    assert float(obs[16].sum()) == 0.0  # White to play -> all zeros
    assert obs[1, 6, 5] == 1.0  # last move (Black=opponent) present in frame 0
    assert obs[3, 6, 5] == 0.0  # absent in frame 1 (1 ply earlier)
    assert obs[0, 4, 8] == 1.0  # White's previous move present in frame 0
    assert obs[4, 4, 8] == 0.0  # absent in frame 2 (2 plies earlier)

    # Empty board, Black to play -> color plane all ones.
    obs0 = bc.build_michaelnny_obs(np.zeros(size * size, dtype=np.int8), [], 1)
    assert float(obs0[16].sum()) == 169.0


@pytest.mark.unit
def test_build_junxiaosong_obs_flips_rows_and_tracks_last_move():
    b = _make_board(8, [(1, 2, 1)])
    obs = bc.build_junxiaosong_obs(b, [1 * 8 + 2], to_play=-1)
    assert obs.shape == (4, 8, 8)
    # Row 1 flips to row 6 on an 8x8 board.
    assert obs[1, 6, 2] == 1.0  # opponent stone
    assert obs[2, 6, 2] == 1.0  # last move
    assert float(obs[3].sum()) == 0.0  # odd ply

    obs0 = bc.build_junxiaosong_obs(np.zeros(64, dtype=np.int8), [], to_play=1)
    assert float(obs0[3].sum()) == 64.0  # even ply


@pytest.mark.unit
def test_junxiaosong_net_flips_theano_conv_kernels():
    shapes = [
        (32, 4, 3, 3),
        (32,),
        (64, 32, 3, 3),
        (64,),
        (128, 64, 3, 3),
        (128,),
        (4, 128, 1, 1),
        (4,),
        (256, 64),
        (64,),
        (2, 128, 1, 1),
        (2,),
        (128, 64),
        (64,),
        (64, 1),
        (1,),
    ]
    params = [np.zeros(s, dtype=np.float32) for s in shapes]
    # Asymmetric top-left weight in Theano kernel must flip to bottom-right.
    params[0][0, 0, 0, 0] = 7.0
    net = bc._JunxiaosongNet(params)
    assert float(net.conv1.weight[0, 0, 2, 2].item()) == 7.0
    assert float(net.conv1.weight[0, 0, 0, 0].item()) == 0.0
    logits, val = net(torch.zeros(1, 4, 8, 8))
    assert logits.shape == (1, 64)
    assert val.shape == (1, 1)


@pytest.mark.unit
def test_michaelnny_net_output_shapes_and_padding():
    net = bc._MichaelnnyNet().eval()
    assert net.conv_block[0].padding == (3, 3)
    with torch.inference_mode():
        logits, val = net(torch.zeros(1, 17, 13, 13))
    assert logits.shape == (1, 169)
    assert val.shape == (1, 1)
    assert -1.0 <= float(val.item()) <= 1.0


@pytest.mark.unit
def test_puct_player_win_block_mask_and_tree_reuse():
    # Win-in-1 on a 5x5 board: row 2 has 4 Black stones; col 4 wins immediately.
    ad = _DummyAdapter(5)
    b = _make_board(5, [(2, 0, 1), (2, 1, 1), (2, 2, 1), (2, 3, 1), (0, 0, -1)])
    mask = np.zeros(25, dtype=bool)
    for m in (2 * 5 + 4, 4 * 5 + 4):
        mask[m] = True
    player = bc.PUCTPlayer(ad, sims=20, allowed_mask=mask, tree_reuse=True, seed=0)
    assert player.select_action(b, [10, 0, 11, 12, 13], 1) == 2 * 5 + 4

    # Block opponent 4-in-a-row among two allowed cells.
    b_blk = _make_board(5, [(2, 0, -1), (2, 1, -1), (2, 2, -1), (2, 3, -1), (0, 0, 1)])
    player.reset()
    assert player.select_action(b_blk, [0, 10, 11, 12, 13], 1) == 2 * 5 + 4

    # Never picks a move outside allowed_mask even with 0.99 prior outside.
    ad_bias = _DummyAdapter(5, biased_action=0)
    inner = np.zeros(25, dtype=bool)
    inner[12] = True
    inner[13] = True
    p_mask = bc.PUCTPlayer(
        ad_bias, sims=10, allowed_mask=inner, tree_reuse=True, seed=1
    )
    empty = np.zeros(25, dtype=np.int8)
    first = p_mask.select_action(empty, [], 1)
    assert first in (12, 13)
    # Tree reuse retains prior visits on the chosen child's root node.
    assert p_mask.root.N > 0


@pytest.mark.unit
def test_stats_helpers():
    assert math.isclose(bc.sign_p(9, 0), 2 / 512)
    assert bc.sign_p(0, 0) == 1.0
    assert bc.sign_p(5, 5) == 1.0
    assert bc.elo_diff(0.5) == 0.0
    assert bc.elo_diff(0.75) > 190.0
