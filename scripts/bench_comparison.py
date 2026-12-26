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

import hashlib
import math
import os
import pickle
import random
import sys
import urllib.request
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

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
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / spec.filename
    if target.is_file():
        verify_sha256(target, spec.sha256)
        return target
    if not allow_download:
        raise FileNotFoundError(
            f"Cached checkpoint missing under --no-download: {target}"
        )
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
        cells = [(r, c)]
        for step in (1, -1):
            nr, nc = r + step * dr, c + step * dc
            while 0 <= nr < size and 0 <= nc < size and board[nr * size + nc] == player:
                cells.append((nr, nc))
                nr += step * dr
                nc += step * dc
        if len(cells) >= 5 and any(
            rr in (0, size - 1) or cc in (0, size - 1) for rr, cc in cells
        ):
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
    return -400.0 * math.log10(1.0 / clamped - 1.0)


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
