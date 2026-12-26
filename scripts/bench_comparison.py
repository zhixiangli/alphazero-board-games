#!/usr/bin/python3
#  -*- coding: utf-8 -*-
#
# Copyright 2026 The alphazero-board-games Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reproducible head-to-head Gomoku benchmark against pinned external checkpoints.

Downloads external MIT checkpoints on demand into an external cache directory,
verifies pinned SHA-256 digests before loading, deserializes safely
(``weights_only=True`` or an allowlisted NumPy unpickler), and runs paired,
color-swapped freestyle Gomoku (>= 5 in a row) matches.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import platform
import random
import subprocess
import sys
import time
import urllib.request
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/alphazero-bench-cache")
_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))
_MICHAELNNY_COMMIT = "41ec8d65b3db3ef94949e006f25475c0a4624bb0"
_JUNXIAOSONG_COMMIT = "0b4917ccd84ea2771706701015eb26182c1159f4"


@dataclass(frozen=True)
class CheckpointSpec:
    """Pinned upstream checkpoint descriptor."""

    key: str
    repo: str
    commit: str
    rel_path: str
    sha256: str

    @property
    def url(self) -> str:
        return (
            f"https://raw.githubusercontent.com/{self.repo}/"
            f"{self.commit}/{self.rel_path}"
        )

    @property
    def filename(self) -> str:
        return f"{self.key}_{Path(self.rel_path).name}"


UPSTREAM_CHECKPOINTS: dict[str, CheckpointSpec] = {
    "michaelnny_219k": CheckpointSpec(
        "michaelnny_219k",
        "michaelnny/alpha_zero",
        _MICHAELNNY_COMMIT,
        "checkpoints/gomoku/13x13/training_steps_219000.ckpt",
        "5235f14f02e2ca02885a2f5acd41f0d721f09218deec451ac994987318a776eb",
    ),
    "michaelnny_200k": CheckpointSpec(
        "michaelnny_200k",
        "michaelnny/alpha_zero",
        _MICHAELNNY_COMMIT,
        "checkpoints/gomoku/13x13/training_steps_200000.ckpt",
        "e214c310d3b0a5025f4ff9876f556534abd17db13a896fb9e002d2273e4b5859",
    ),
    "michaelnny_170k": CheckpointSpec(
        "michaelnny_170k",
        "michaelnny/alpha_zero",
        _MICHAELNNY_COMMIT,
        "checkpoints/gomoku/13x13/training_steps_170000.ckpt",
        "1664504d692082ffb9c3acab5a7a7a19273476eee546429e25271c841ab988fc",
    ),
    "michaelnny_140k": CheckpointSpec(
        "michaelnny_140k",
        "michaelnny/alpha_zero",
        _MICHAELNNY_COMMIT,
        "checkpoints/gomoku/13x13/training_steps_140000.ckpt",
        "48a7daea5f2ca6c43702ff2e68c35ab9fef8c6b6c24167958de709e9a30b60bc",
    ),
    "junxiaosong_m1": CheckpointSpec(
        "junxiaosong_m1",
        "junxiaosong/AlphaZero_Gomoku",
        _JUNXIAOSONG_COMMIT,
        "best_policy_8_8_5.model",
        "c089392ec7aa62d34c4cc9c710603d84263388d35901e5cac81ebb3eb3fa996d",
    ),
    "junxiaosong_m2": CheckpointSpec(
        "junxiaosong_m2",
        "junxiaosong/AlphaZero_Gomoku",
        _JUNXIAOSONG_COMMIT,
        "best_policy_8_8_5.model2",
        "260441024f211c005692200da772dc63217967cb2dadfa7cc46b85a9c02a82db",
    ),
}


def verify_sha256(path: Path, expected: str) -> None:
    """Raise ``ValueError`` if *path* does not match *expected* hex SHA-256."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {digest}"
        )


def ensure_checkpoint(
    key: str,
    cache_dir: Path,
    allow_download: bool = True,
    fetcher: Callable[[str, str], object] = urllib.request.urlretrieve,
) -> Path:
    """Return verified local path for upstream checkpoint *key*."""
    spec = UPSTREAM_CHECKPOINTS[key]
    target = cache_dir / spec.filename
    if target.is_file():
        verify_sha256(target, spec.sha256)
        return target
    if not allow_download:
        raise FileNotFoundError(
            f"Cached checkpoint missing under --no-download: {target}"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{spec.filename}.{os.getpid()}.tmp"
    try:
        fetcher(spec.url, str(tmp))
        verify_sha256(tmp, spec.sha256)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    """Unpickler restricted to NumPy array reconstruction primitives."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if name == "_reconstruct" and module in (
            "numpy.core.multiarray",
            "numpy._core.multiarray",
        ):
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def load_junxiaosong_params(path: Path) -> list[np.ndarray]:
    """Load a list of NumPy parameter arrays using the allowlisted unpickler."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with path.open("rb") as f:
            params = _RestrictedNumpyUnpickler(f, encoding="bytes").load()
    if not isinstance(params, list) or not all(
        isinstance(arr, np.ndarray) for arr in params
    ):
        raise ValueError(f"Expected a list of numpy arrays in {path}")
    return params


def check_win(board: np.ndarray, size: int, move: int, player: int) -> bool:
    """Return True if *player* has >= 5 consecutive stones through *move*."""
    r, c = divmod(move, size)
    for dr, dc in _DIRS:
        cnt = 1
        for step in (1, -1):
            nr, nc = r + step * dr, c + step * dc
            while 0 <= nr < size and 0 <= nc < size and board[nr * size + nc] == player:
                cnt += 1
                nr += step * dr
                nc += step * dc
        if cnt >= 5:
            return True
    return False


def winning_touches_border(
    board: np.ndarray, size: int, last_move: int, player: int
) -> bool:
    """Return True if a winning line through *last_move* touches any edge."""
    r, c = divmod(last_move, size)
    for dr, dc in _DIRS:
        cnt = 1
        edge = r in (0, size - 1) or c in (0, size - 1)
        for step in (1, -1):
            nr, nc = r + step * dr, c + step * dc
            while 0 <= nr < size and 0 <= nc < size and board[nr * size + nc] == player:
                cnt += 1
                if nr in (0, size - 1) or nc in (0, size - 1):
                    edge = True
                nr += step * dr
                nc += step * dc
        if cnt >= 5 and edge:
            return True
    return False


def make_openings(size: int, count: int) -> list[list[int]]:
    """Return *count* distinct central 3-ply openings (slot 0 is empty)."""
    if count < 1:
        raise ValueError("count must be >= 1")
    if count == 1:
        return [[]]
    mid = size // 2
    seen: set[tuple[int, ...]] = set()
    pool: list[list[int]] = []

    def add_around(m1: tuple[int, int]) -> None:
        for w_off in ((0, 1), (1, 1), (0, -1), (-1, 1)):
            m2 = (m1[0] + w_off[0], m1[1] + w_off[1])
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if dr == 0 and dc == 0:
                        continue
                    m3 = (m1[0] + dr, m1[1] + dc)
                    coords = (m1, m2, m3)
                    if len(set(coords)) != 3:
                        continue
                    if not (1 <= m3[0] < size - 1 and 1 <= m3[1] < size - 1):
                        continue
                    flat = tuple(r * size + c for r, c in coords)
                    if flat not in seen:
                        seen.add(flat)
                        pool.append(list(flat))

    add_around((mid, mid))
    if len(pool) < count - 1:
        add_around((mid - 1, mid - 1))
    if len(pool) < count - 1:
        raise ValueError(
            f"Only {len(pool)} openings for {size}x{size}, need {count - 1}"
        )
    step = len(pool) / (count - 1)
    return [[]] + [pool[int(i * step)] for i in range(count - 1)]


def sign_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign-test p-value ignoring tied pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def elo_diff(score: float) -> float:
    """Logistic Elo difference implied by win/score rate in [0, 1]."""
    clamped = max(1e-4, min(1.0 - 1e-4, score))
    return -400.0 * math.log10(1.0 / clamped - 1.0) + 0.0


class ModelAdapter:
    """Common inference interface over a Gomoku policy/value network."""

    name: str
    repo: str
    board_size: int
    c_puct: float
    c_puct_base: float | None
    renormalize_prior: bool
    default_sims: int

    def predict(
        self, board: np.ndarray, history: Sequence[int], to_play: int
    ) -> tuple[np.ndarray, float]:
        raise NotImplementedError


def build_michaelnny_obs(
    board: np.ndarray, history: Sequence[int], to_play: int
) -> np.ndarray:
    """Build (17, 13, 13) float32 stacked-history input matching michaelnny/alpha_zero."""
    obs = np.zeros((17, 169), dtype=np.float32)
    cur = board.copy()
    num_moves = len(history)
    for t in range(8):
        obs[2 * t] = cur == to_play
        obs[2 * t + 1] = cur == -to_play
        idx = num_moves - 1 - t
        if idx >= 0:
            cur[history[idx]] = 0
        else:
            break
    if to_play == 1:
        obs[16] = 1.0
    return obs.reshape(17, 13, 13)


def build_junxiaosong_obs(
    board: np.ndarray, history: Sequence[int], to_play: int
) -> np.ndarray:
    """Build (4, 8, 8) float32 row-flipped input matching junxiaosong/AlphaZero_Gomoku."""
    b2 = board.reshape(8, 8)
    state = np.zeros((4, 8, 8), dtype=np.float32)
    state[0] = b2 == to_play
    state[1] = b2 == -to_play
    if history:
        lm = history[-1]
        state[2, lm // 8, lm % 8] = 1.0
    if len(history) % 2 == 0:
        state[3, :, :] = 1.0
    return np.ascontiguousarray(state[:, ::-1, :])


class _MichaelnnyResBlock(nn.Module):
    def __init__(self, filters: int = 40):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(filters, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(filters, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv_block2(self.conv_block1(x)) + x)


class _MichaelnnyNet(nn.Module):
    """Minimal 10x40 ResNet matching michaelnny/alpha_zero 13x13 state_dict keys."""

    def __init__(self):
        super().__init__()
        # Initial conv uses padding=3, expanding 13x13 to 17x17 (289 cells).
        self.conv_block = nn.Sequential(
            nn.Conv2d(17, 40, 3, padding=3, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(),
        )
        self.res_blocks = nn.Sequential(*[_MichaelnnyResBlock(40) for _ in range(10)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(40, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 17 * 17, 169),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(40, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(17 * 17, 80),
            nn.ReLU(),
            nn.Linear(80, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.res_blocks(self.conv_block(x))
        return self.policy_head(h), self.value_head(h)


class _JunxiaosongNet(nn.Module):
    """PyTorch equivalent of junxiaosong/AlphaZero_Gomoku 8x8 Theano weights."""

    def __init__(self, params: Sequence[np.ndarray]):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.act_conv = nn.Conv2d(128, 4, 1)
        self.act_fc = nn.Linear(256, 64)
        self.val_conv = nn.Conv2d(128, 2, 1)
        self.val_fc1 = nn.Linear(128, 64)
        self.val_fc2 = nn.Linear(64, 1)

        def set_conv(layer: nn.Conv2d, w: np.ndarray, b: np.ndarray) -> None:
            # Theano conv2d rotates 2D kernels 180 degrees vs cross-correlation.
            layer.weight.data.copy_(
                torch.from_numpy(np.array(w[:, :, ::-1, ::-1], np.float32, copy=True))
            )
            layer.bias.data.copy_(torch.from_numpy(np.array(b, np.float32, copy=True)))

        def set_fc(layer: nn.Linear, w: np.ndarray, b: np.ndarray) -> None:
            layer.weight.data.copy_(
                torch.from_numpy(np.array(w.T, np.float32, copy=True))
            )
            layer.bias.data.copy_(torch.from_numpy(np.array(b, np.float32, copy=True)))

        set_conv(self.conv1, params[0], params[1])
        set_conv(self.conv2, params[2], params[3])
        set_conv(self.conv3, params[4], params[5])
        set_conv(self.act_conv, params[6], params[7])
        set_fc(self.act_fc, params[8], params[9])
        set_conv(self.val_conv, params[10], params[11])
        set_fc(self.val_fc1, params[12], params[13])
        set_fc(self.val_fc2, params[14], params[15])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.relu(self.conv3(torch.relu(self.conv2(torch.relu(self.conv1(x))))))
        p = self.act_fc(torch.relu(self.act_conv(x)).flatten(1))
        v = torch.tanh(
            self.val_fc2(
                torch.relu(self.val_fc1(torch.relu(self.val_conv(x)).flatten(1)))
            )
        )
        return p, v


def _trace_frozen(model: nn.Module, example: torch.Tensor) -> torch.jit.ScriptModule:
    with warnings.catch_warnings(), torch.inference_mode():
        warnings.simplefilter("ignore")
        return torch.jit.optimize_for_inference(torch.jit.trace(model, example))


class AZBoardGamesAdapter(ModelAdapter):
    """Adapter for this repository's pretrained 9x9 or 15x15 Gomoku checkpoint."""

    def __init__(self, board_size: int):
        from alphazero.nnet import AlphaZeroNNet

        if board_size == 9:
            from gomoku_9_9.config import GomokuConfig
            from gomoku_9_9.game import GomokuGame
        elif board_size == 15:
            from gomoku_15_15.config import GomokuConfig
            from gomoku_15_15.game import GomokuGame
        else:
            raise ValueError(f"Unsupported board_size: {board_size}")

        self.name = f"az_{board_size}x{board_size}"
        self.repo = "alphazero-board-games"
        self.board_size = board_size
        config = GomokuConfig()
        self.c_puct = float(config.c_puct)
        self.c_puct_base = None
        self.renormalize_prior = True
        self.default_sims = int(config.simulation_num)
        nnet = AlphaZeroNNet(GomokuGame(config), config)
        ckpt_prefix = str(_REPO_ROOT / config.save_checkpoint_path)
        if not nnet.load_checkpoint(ckpt_prefix):
            raise FileNotFoundError(f"Missing checkpoint for {ckpt_prefix}*.pt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nnet._build_frozen_model()
        self._frozen = nnet._frozen_model
        self._buf = torch.empty(
            1, 2, board_size, board_size, memory_format=torch.channels_last
        )

    def predict(
        self, board: np.ndarray, history: Sequence[int], to_play: int
    ) -> tuple[np.ndarray, float]:
        b2 = board.reshape(self.board_size, self.board_size)
        self._buf[0, 0].copy_(torch.from_numpy((b2 == to_play).astype(np.float32)))
        self._buf[0, 1].copy_(torch.from_numpy((b2 == -to_play).astype(np.float32)))
        with torch.inference_mode():
            logits, val = self._frozen(self._buf)
            return torch.softmax(logits, dim=1)[0].numpy(), float(val[0, 0].item())


class MichaelnnyAdapter(ModelAdapter):
    """Adapter for michaelnny/alpha_zero 13x13 freestyle Gomoku checkpoints."""

    def __init__(self, ckpt_path: Path, name: str = "michaelnny_219k"):
        self.name = name
        self.repo = "michaelnny/alpha_zero"
        self.board_size = 13
        self.c_puct = 1.25
        self.c_puct_base = 19652.0
        self.renormalize_prior = False
        self.default_sims = 400
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        model = _MichaelnnyNet().eval()
        model.load_state_dict(ckpt["network"])
        model = model.to(memory_format=torch.channels_last)
        ex = torch.zeros(1, 17, 13, 13).to(memory_format=torch.channels_last)
        self._frozen = _trace_frozen(model, ex)
        self._buf = torch.empty(1, 17, 13, 13, memory_format=torch.channels_last)

    def predict(
        self, board: np.ndarray, history: Sequence[int], to_play: int
    ) -> tuple[np.ndarray, float]:
        self._buf[0].copy_(
            torch.from_numpy(build_michaelnny_obs(board, history, to_play))
        )
        with torch.inference_mode():
            logits, val = self._frozen(self._buf)
            return torch.softmax(logits, dim=-1)[0].numpy(), float(val[0, 0].item())


class JunxiaosongAdapter(ModelAdapter):
    """Adapter for junxiaosong/AlphaZero_Gomoku 8x8 5-in-row checkpoints."""

    def __init__(self, ckpt_path: Path, name: str = "junxiaosong_m1"):
        self.name = name
        self.repo = "junxiaosong/AlphaZero_Gomoku"
        self.board_size = 8
        self.c_puct = 5.0
        self.c_puct_base = None
        self.renormalize_prior = False
        self.default_sims = 400
        net = _JunxiaosongNet(load_junxiaosong_params(ckpt_path)).eval()
        self._frozen = _trace_frozen(net, torch.zeros(1, 4, 8, 8))
        self._buf = torch.empty(1, 4, 8, 8)

    def predict(
        self, board: np.ndarray, history: Sequence[int], to_play: int
    ) -> tuple[np.ndarray, float]:
        self._buf[0].copy_(
            torch.from_numpy(build_junxiaosong_obs(board, history, to_play))
        )
        with torch.inference_mode():
            logits, val = self._frozen(self._buf)
            return torch.softmax(logits, dim=-1)[0].numpy(), float(val[0, 0].item())


class _TreeNode:
    __slots__ = ("P", "N", "W", "Q", "children", "expanded")

    def __init__(self, prior: float):
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.children: dict[int, _TreeNode] = {}
        self.expanded = False


class PUCTPlayer:
    """Tree-based PUCT player honoring each adapter's native c_puct and renorm."""

    def __init__(
        self,
        adapter: ModelAdapter,
        sims: int,
        allowed_mask: np.ndarray | None = None,
        tree_reuse: bool = True,
        seed: int = 0,
    ):
        self.adapter = adapter
        self.sims = sims
        self.size = adapter.board_size
        n_actions = self.size * self.size
        mask = (
            np.ones(n_actions, dtype=bool)
            if allowed_mask is None
            else allowed_mask.astype(bool)
        )
        self.allowed_indices = np.flatnonzero(mask)
        self.tree_reuse = tree_reuse
        self.rng = random.Random(seed)
        self.root = _TreeNode(1.0)
        self._last_hist_len = 0

    def reset(self) -> None:
        self.root = _TreeNode(1.0)
        self._last_hist_len = 0

    def _expand(
        self, node: _TreeNode, board: np.ndarray, history: list[int], to_play: int
    ) -> float:
        probs, val = self.adapter.predict(board, history, to_play)
        legal = [int(a) for a in self.allowed_indices if board[a] == 0]
        if not legal:
            node.expanded = True
            return 0.0
        if self.adapter.renormalize_prior:
            total = float(sum(probs[a] for a in legal))
            if total > 0.0:
                inv = 1.0 / total
                node.children = {a: _TreeNode(float(probs[a]) * inv) for a in legal}
            else:
                node.children = {a: _TreeNode(1.0 / len(legal)) for a in legal}
        else:
            node.children = {a: _TreeNode(float(probs[a])) for a in legal}
        node.expanded = True
        return val

    def select_action(
        self, board: np.ndarray, history: Sequence[int], to_play: int
    ) -> int:
        if self.tree_reuse and len(history) >= self._last_hist_len:
            cur = self.root
            for m in history[self._last_hist_len :]:
                ch = cur.children.get(m)
                if ch is None:
                    cur = _TreeNode(1.0)
                    break
                cur = ch
            self.root = cur
        else:
            self.root = _TreeNode(1.0)
        self._last_hist_len = len(history)

        sim_board = board.copy()
        sim_hist = list(history)
        if not self.root.expanded:
            self._expand(self.root, sim_board, sim_hist, to_play)
            if self.root.N == 0:
                self.root.N = 1
        if not self.root.children:
            raise ValueError("No legal moves available")
        if len(self.root.children) == 1:
            only = next(iter(self.root.children))
            if self.tree_reuse:
                self.root = self.root.children[only]
                self._last_hist_len = len(history) + 1
            return only

        c_puct = self.adapter.c_puct
        c_base = self.adapter.c_puct_base
        size = self.size
        base_len = len(history)

        for _ in range(self.sims):
            node = self.root
            cur_player = to_play
            path = [node]
            moves_made: list[int] = []
            terminal = False
            leaf_val = 0.0

            while node.expanded and node.children:
                parent_n = node.N
                pb_c = (
                    math.log((1.0 + parent_n + c_base) / c_base) + c_puct
                    if c_base is not None
                    else c_puct
                )
                sqrt_n = math.sqrt(parent_n) if parent_n > 0 else 1.0
                best_a = -1
                best_node = node
                best_u = -1e18
                for a, ch in node.children.items():
                    u = ch.Q + pb_c * ch.P * sqrt_n / (1.0 + ch.N)
                    if u > best_u:
                        best_u = u
                        best_a = a
                        best_node = ch
                sim_board[best_a] = cur_player
                sim_hist.append(best_a)
                moves_made.append(best_a)
                node = best_node
                path.append(node)
                if check_win(sim_board, size, best_a, cur_player):
                    leaf_val = -1.0
                    terminal = True
                    break
                cur_player = -cur_player
                if len(sim_hist) >= len(self.allowed_indices) and not any(
                    sim_board[a] == 0 for a in self.allowed_indices
                ):
                    leaf_val = 0.0
                    terminal = True
                    break

            if not terminal:
                leaf_val = self._expand(node, sim_board, sim_hist, cur_player)

            v = -leaf_val
            for nd in reversed(path):
                nd.N += 1
                nd.W += v
                nd.Q = nd.W / nd.N
                v = -v

            for m in moves_made:
                sim_board[m] = 0
            del sim_hist[base_len:]

        best_n = max(ch.N for ch in self.root.children.values())
        chosen = self.rng.choice(
            [a for a, ch in self.root.children.items() if ch.N == best_n]
        )
        if self.tree_reuse:
            self.root = self.root.children[chosen]
            self._last_hist_len = base_len + 1
        return chosen


@dataclass(frozen=True)
class H2HSpec:
    """Configuration for one paired, color-swapped head-to-head series."""

    label: str
    model_a: str
    sims_a: int
    off_a: int
    model_b: str
    sims_b: int
    off_b: int
    arena_size: int
    pairs: int


H2H_SPECS_QUICK: tuple[H2HSpec, ...] = (
    H2HSpec("az15_vs_mny219_quick", "az_15x15", 20, 1, "michaelnny_219k", 20, 0, 13, 1),
    H2HSpec("az9_vs_jxs_m1_quick", "az_9x9", 20, 0, "junxiaosong_m1", 20, 0, 8, 1),
)

H2H_SPECS_FULL: tuple[H2HSpec, ...] = (
    H2HSpec(
        "az15_400_vs_mny219_400_center1",
        "az_15x15",
        400,
        1,
        "michaelnny_219k",
        400,
        0,
        13,
        14,
    ),
    H2HSpec(
        "az15_400_vs_mny219_400_corner0",
        "az_15x15",
        400,
        0,
        "michaelnny_219k",
        400,
        0,
        13,
        14,
    ),
    H2HSpec(
        "az15_400_vs_mny219_600_center1",
        "az_15x15",
        400,
        1,
        "michaelnny_219k",
        600,
        0,
        13,
        14,
    ),
    H2HSpec(
        "az15_900_vs_mny219_400_center1",
        "az_15x15",
        900,
        1,
        "michaelnny_219k",
        400,
        0,
        13,
        10,
    ),
    H2HSpec("az9_400_vs_jxs_m1_400", "az_9x9", 400, 0, "junxiaosong_m1", 400, 0, 8, 50),
    H2HSpec(
        "az9_400_vs_jxs_m1_1000", "az_9x9", 400, 0, "junxiaosong_m1", 1000, 0, 8, 40
    ),
    H2HSpec(
        "az15_400_vs_jxs_m1_400", "az_15x15", 400, 3, "junxiaosong_m1", 400, 0, 8, 28
    ),
    H2HSpec("az9_400_vs_jxs_m2_400", "az_9x9", 400, 0, "junxiaosong_m2", 400, 0, 8, 12),
    H2HSpec(
        "mny219_400_vs_jxs_m1_400",
        "michaelnny_219k",
        400,
        2,
        "junxiaosong_m1",
        400,
        0,
        8,
        12,
    ),
    H2HSpec("az15_400_vs_az9_400", "az_15x15", 400, 3, "az_9x9", 400, 0, 9, 12),
    H2HSpec(
        "mny_219k_vs_200k_200",
        "michaelnny_219k",
        200,
        0,
        "michaelnny_200k",
        200,
        0,
        13,
        10,
    ),
    H2HSpec(
        "mny_219k_vs_170k_200",
        "michaelnny_219k",
        200,
        0,
        "michaelnny_170k",
        200,
        0,
        13,
        12,
    ),
    H2HSpec(
        "mny_219k_vs_140k_200",
        "michaelnny_219k",
        200,
        0,
        "michaelnny_140k",
        200,
        0,
        13,
        12,
    ),
)


def validate_embedding(board_size: int, arena_size: int, offset: int) -> None:
    """Validate that an *arena_size* square fits inside *board_size* at *offset*."""
    if arena_size < 5 or arena_size > board_size:
        raise ValueError(f"arena size {arena_size} must be in [5, {board_size}]")
    if offset < 0 or offset + arena_size > board_size:
        raise ValueError(
            f"offset {offset} places {arena_size}x{arena_size} arena outside "
            f"{board_size}x{board_size} board"
        )


def _embedded_mask(board_size: int, arena_size: int, offset: int) -> np.ndarray | None:
    if board_size == arena_size:
        return None
    m2 = np.zeros((board_size, board_size), dtype=bool)
    m2[offset : offset + arena_size, offset : offset + arena_size] = True
    return m2.ravel()


def _play_single_h2h(
    adapter_a: ModelAdapter,
    sims_a: int,
    off_a: int,
    adapter_b: ModelAdapter,
    sims_b: int,
    off_b: int,
    arena_size: int,
    opening: Sequence[int],
    a_color: int,
    seed: int,
    tree_reuse: bool,
) -> dict:
    validate_embedding(adapter_a.board_size, arena_size, off_a)
    validate_embedding(adapter_b.board_size, arena_size, off_b)
    pl_a = PUCTPlayer(
        adapter_a,
        sims_a,
        allowed_mask=_embedded_mask(adapter_a.board_size, arena_size, off_a),
        tree_reuse=tree_reuse,
        seed=seed * 2,
    )
    pl_b = PUCTPlayer(
        adapter_b,
        sims_b,
        allowed_mask=_embedded_mask(adapter_b.board_size, arena_size, off_b),
        tree_reuse=tree_reuse,
        seed=seed * 2 + 1,
    )
    b_arena = np.zeros(arena_size * arena_size, dtype=np.int8)
    b_a = np.zeros(adapter_a.board_size**2, dtype=np.int8)
    b_b = np.zeros(adapter_b.board_size**2, dtype=np.int8)
    h_a: list[int] = []
    h_b: list[int] = []
    to_play = 1
    plies = 0

    def apply(m_arena: int, player: int) -> None:
        nonlocal plies
        r, c = divmod(m_arena, arena_size)
        b_arena[m_arena] = player
        ma = (r + off_a) * adapter_a.board_size + (c + off_a)
        mb = (r + off_b) * adapter_b.board_size + (c + off_b)
        b_a[ma] = player
        b_b[mb] = player
        h_a.append(ma)
        h_b.append(mb)
        plies += 1

    for m in opening:
        if b_arena[m] != 0:
            raise ValueError(f"Duplicate opening move: {m}")
        apply(m, to_play)
        to_play = -to_play

    winner = 0
    border_win = False
    raw_edge_a_win = False
    t_a = t_b = 0.0
    m_a = m_b = 0
    while plies < arena_size * arena_size:
        t0 = time.perf_counter()
        if to_play == a_color:
            ma = pl_a.select_action(b_a, h_a, to_play)
            t_a += time.perf_counter() - t0
            m_a += 1
            ra, ca = divmod(ma, adapter_a.board_size)
            m_arena = (ra - off_a) * arena_size + (ca - off_a)
        else:
            mb = pl_b.select_action(b_b, h_b, to_play)
            t_b += time.perf_counter() - t0
            m_b += 1
            rb, cb = divmod(mb, adapter_b.board_size)
            m_arena = (rb - off_b) * arena_size + (cb - off_b)
        if not (0 <= m_arena < arena_size * arena_size) or b_arena[m_arena] != 0:
            raise RuntimeError(f"Illegal arena move {m_arena}")
        apply(m_arena, to_play)
        if check_win(b_arena, arena_size, m_arena, to_play):
            winner = to_play
            border_win = winning_touches_border(b_arena, arena_size, m_arena, to_play)
            raw_edge_a_win = winning_touches_border(
                b_a, adapter_a.board_size, h_a[-1], to_play
            )
            break
        to_play = -to_play

    score_a = 0.5 if winner == 0 else (1.0 if winner == a_color else 0.0)
    return {
        "score_a": score_a,
        "a_color": a_color,
        "winner": winner,
        "plies": plies,
        "border_win": border_win,
        "raw_edge_a_win": raw_edge_a_win,
        "ms_a": (t_a * 1000.0 / m_a) if m_a else 0.0,
        "ms_b": (t_b * 1000.0 / m_b) if m_b else 0.0,
    }


def play_h2h_pair(
    adapter_a: ModelAdapter,
    sims_a: int,
    off_a: int,
    adapter_b: ModelAdapter,
    sims_b: int,
    off_b: int,
    arena_size: int,
    opening: Sequence[int],
    seed: int,
    *,
    tree_reuse: bool = True,
) -> tuple[dict, dict]:
    """Play one color-swapped pair from *opening* (A as Black, then A as White)."""
    g1 = _play_single_h2h(
        adapter_a,
        sims_a,
        off_a,
        adapter_b,
        sims_b,
        off_b,
        arena_size,
        opening,
        1,
        seed * 2,
        tree_reuse,
    )
    g2 = _play_single_h2h(
        adapter_a,
        sims_a,
        off_a,
        adapter_b,
        sims_b,
        off_b,
        arena_size,
        opening,
        -1,
        seed * 2 + 1,
        tree_reuse,
    )
    return g1, g2


def summarize_match(spec: H2HSpec, rows: list[dict], wall_sec: float) -> dict:
    """Aggregate per-game rows (ordered as B/W pairs) into match statistics."""
    n_pairs = len(rows) // 2
    w = sum(1 for r in rows if r["score_a"] == 1.0)
    d = sum(1 for r in rows if r["score_a"] == 0.5)
    losses = sum(1 for r in rows if r["score_a"] == 0.0)
    wb = sum(1 for r in rows if r["a_color"] == 1 and r["score_a"] == 1.0)
    ww = sum(1 for r in rows if r["a_color"] == -1 and r["score_a"] == 1.0)
    pair_scores = [
        rows[2 * i]["score_a"] + rows[2 * i + 1]["score_a"] for i in range(n_pairs)
    ]
    pw = sum(1 for s in pair_scores if s > 1.0)
    pd = sum(1 for s in pair_scores if s == 1.0)
    pl = sum(1 for s in pair_scores if s < 1.0)
    mean_p = sum(pair_scores) / len(rows)
    var = sum((s / 2.0 - mean_p) ** 2 for s in pair_scores) / max(1, n_pairs - 1)
    se = math.sqrt(var / n_pairs)
    return {
        "label": spec.label,
        "a": spec.model_a,
        "sims_a": spec.sims_a,
        "off_a": spec.off_a,
        "b": spec.model_b,
        "sims_b": spec.sims_b,
        "off_b": spec.off_b,
        "arena": spec.arena_size,
        "games": len(rows),
        "W": w,
        "D": d,
        "L": losses,
        "W_black": wb,
        "W_white": ww,
        "pairs_W_D_L": [pw, pd, pl],
        "score_a_pct": round(100.0 * mean_p, 1),
        "se_pct": round(100.0 * se, 1),
        "sign_p": sign_p(pw, pl),
        "elo_diff": round(elo_diff(mean_p), 1),
        "border_wins_a": sum(
            1 for r in rows if r["score_a"] == 1.0 and r["border_win"]
        ),
        "border_wins_b": sum(
            1 for r in rows if r["score_a"] == 0.0 and r["border_win"]
        ),
        "raw_edge_a_wins_a": sum(
            1 for r in rows if r["score_a"] == 1.0 and r["raw_edge_a_win"]
        ),
        "raw_edge_a_wins_b": sum(
            1 for r in rows if r["score_a"] == 0.0 and r["raw_edge_a_win"]
        ),
        "ms_a": round(sum(r["ms_a"] for r in rows) / len(rows), 1),
        "ms_b": round(sum(r["ms_b"] for r in rows) / len(rows), 1),
        "avg_plies": round(sum(r["plies"] for r in rows) / len(rows), 1),
        "wall_sec": round(wall_sec, 1),
    }


_WORKER_MODELS: dict[str, ModelAdapter] = {}


def _load_model(key: str, ckpt_paths: dict[str, Path]) -> ModelAdapter:
    if key == "az_9x9":
        return AZBoardGamesAdapter(9)
    if key == "az_15x15":
        return AZBoardGamesAdapter(15)
    if key.startswith("michaelnny_"):
        return MichaelnnyAdapter(ckpt_paths[key], name=key)
    if key.startswith("junxiaosong_"):
        return JunxiaosongAdapter(ckpt_paths[key], name=key)
    raise ValueError(f"Unknown model key: {key}")


def _init_worker(keys: tuple[str, ...], ckpt_strs: dict[str, str]) -> None:
    torch.set_num_threads(1)
    paths = {k: Path(v) for k, v in ckpt_strs.items()}
    for k in keys:
        _WORKER_MODELS[k] = _load_model(k, paths)


def _worker_play(task: tuple[H2HSpec, Sequence[int], int, int]) -> dict:
    spec, opening, a_color, seed = task
    return _play_single_h2h(
        _WORKER_MODELS[spec.model_a],
        spec.sims_a,
        spec.off_a,
        _WORKER_MODELS[spec.model_b],
        spec.sims_b,
        spec.off_b,
        spec.arena_size,
        opening,
        a_color,
        seed,
        tree_reuse=True,
    )


def run_h2h_suite(
    specs: Sequence[H2HSpec],
    cache_dir: Path,
    workers: int,
    allow_download: bool,
) -> list[dict]:
    """Verify required checkpoints, then run all *specs* across worker processes."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    needed = sorted({k for s in specs for k in (s.model_a, s.model_b)})
    ckpt_paths = {
        k: ensure_checkpoint(k, cache_dir, allow_download)
        for k in needed
        if k in UPSTREAM_CHECKPOINTS
    }
    ckpt_strs = {k: str(p) for k, p in ckpt_paths.items()}
    ctx = mp.get_context("spawn")
    local_models: dict[str, ModelAdapter] = {}
    results: list[dict] = []
    for idx, spec in enumerate(specs):
        openings = make_openings(spec.arena_size, spec.pairs)
        seed_base = 800000 + idx * 1000
        tasks = [
            (spec, op, color, seed_base + oi * 2 + ci)
            for oi, op in enumerate(openings)
            for ci, color in enumerate((1, -1))
        ]
        keys = tuple(sorted({spec.model_a, spec.model_b}))
        t0 = time.perf_counter()
        if workers == 1:
            for k in keys:
                if k not in local_models:
                    local_models[k] = _load_model(k, ckpt_paths)
            rows = [
                _play_single_h2h(
                    local_models[spec.model_a],
                    spec.sims_a,
                    spec.off_a,
                    local_models[spec.model_b],
                    spec.sims_b,
                    spec.off_b,
                    spec.arena_size,
                    op,
                    color,
                    seed,
                    tree_reuse=True,
                )
                for _, op, color, seed in tasks
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(keys, ckpt_strs),
            ) as ex:
                rows = list(ex.map(_worker_play, tasks))
        rec = summarize_match(spec, rows, time.perf_counter() - t0)
        results.append(rec)
        print(
            f"[{rec['wall_sec']:5.1f}s] {rec['label']}: {rec['W']}W-{rec['D']}D-{rec['L']}L "
            f"(B:{rec['W_black']} W:{rec['W_white']} | pairs {rec['pairs_W_D_L']} p={rec['sign_p']:.4g}) "
            f"{rec['score_a_pct']:.1f}% ±{rec['se_pct']:.1f}% ΔElo={rec['elo_diff']:+.0f} "
            f"ms={rec['ms_a']:.0f}/{rec['ms_b']:.0f}",
            file=sys.stderr,
            flush=True,
        )
    return results


def format_report(report: dict, fmt: str = "markdown") -> str:
    """Format benchmark report as Markdown or JSON."""
    if fmt == "json":
        return json.dumps(report, indent=2)
    lines = [
        "| Matchup | Arena | Offset A/B | Sims A/B | W-D-L (A) | A (B/W) | Pairs (W-D-L) | Score A | Sign `p` | ΔElo | Border (A/B) | Raw edge A (A/B) | Avg ms/mv |",
        "|---|---:|---|---:|---|---|---|---:|---:|---:|---|---|---|",
    ]
    for r in report["results"]:
        pw, pd, pl = r["pairs_W_D_L"]
        lines.append(
            f"| `{r['label']}` | {r['arena']}×{r['arena']} | {r['off_a']}/{r['off_b']} | "
            f"{r['sims_a']}/{r['sims_b']} | {r['W']}-{r['D']}-{r['L']} | "
            f"{r['W_black']}/{r['W_white']} | {pw}-{pd}-{pl} | "
            f"{r['score_a_pct']:.1f}% ±{r['se_pct']:.1f}% | {r['sign_p']:.4g} | "
            f"{r['elo_diff']:+.0f} | {r['border_wins_a']}/{r['border_wins_b']} | "
            f"{r['raw_edge_a_wins_a']}/{r['raw_edge_a_wins_b']} | "
            f"{r['ms_a']:.0f}/{r['ms_b']:.0f} |"
        )
    return "\n".join(lines)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _positive_int(minimum: int):
    def _parse(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError as e:
            raise argparse.ArgumentTypeError("must be an integer") from e
        if parsed < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return parsed

    return _parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible paired H2H Gomoku benchmarks vs pinned checkpoints."
    )
    parser.add_argument("--preset", choices=("quick", "full"), default="full")
    parser.add_argument(
        "--workers", type=_positive_int(1), default=min(28, os.cpu_count() or 1)
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    specs = H2H_SPECS_QUICK if args.preset == "quick" else H2H_SPECS_FULL
    results = run_h2h_suite(specs, args.cache_dir, args.workers, not args.no_download)
    report = {
        "meta": {
            "preset": args.preset,
            "workers": args.workers,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu": platform.processor() or platform.machine(),
            "git_head": _git_head(),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "results": results,
    }
    rendered = format_report(report, args.format)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)
    return report


if __name__ == "__main__":
    main()
