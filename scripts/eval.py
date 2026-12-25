#!/usr/bin/python3
#  -*- coding: utf-8 -*-

"""Evaluate an AlphaZero checkpoint against Random and Pure MCTS baselines.

Pure MCTS uses standard UCT selection (``c = sqrt(2)``) with uniform shuffled
expansion and one random playout to a terminal state per expanded leaf.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import random
import sys
import time

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy  # noqa: E402
import torch  # noqa: E402

from alphazero.mcts import MCTS  # noqa: E402
from alphazero.nnet import AlphaZeroNNet  # noqa: E402
from connect4.config import Connect4Config  # noqa: E402
from connect4.game import Connect4Game  # noqa: E402
from gomoku_15_15.config import GomokuConfig as Gomoku15Config  # noqa: E402
from gomoku_15_15.game import GomokuGame as Gomoku15Game  # noqa: E402
from gomoku_9_9.config import GomokuConfig as Gomoku9Config  # noqa: E402
from gomoku_9_9.game import GomokuGame as Gomoku9Game  # noqa: E402
from tictactoe.config import TicTacToeConfig  # noqa: E402
from tictactoe.game import TicTacToeGame  # noqa: E402

GAME_REGISTRY = {
    "connect4": (Connect4Config, Connect4Game),
    "gomoku_9_9": (Gomoku9Config, Gomoku9Game),
    "gomoku_15_15": (Gomoku15Config, Gomoku15Game),
    "tictactoe": (TicTacToeConfig, TicTacToeGame),
}


@dataclass(frozen=True)
class EvalResult:
    """Summary of one head-to-head evaluation match."""

    game: str
    opponent: str
    games: int
    wins: int
    draws: int
    losses: int
    az_sims: int
    opponent_sims: int | None
    elapsed_sec: float

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def score_rate(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0


class RandomPlayer:
    """Uniform random legal-move player."""

    def __init__(self, game, rng: random.Random):
        self.game = game
        self.rng = rng

    def reset(self) -> None:
        pass

    def select_action(self, board, player) -> int:
        actions = self.game.available_actions(board)
        if not actions:
            raise ValueError("No legal actions available")
        return int(self.rng.choice(actions))


class PureMCTSPlayer:
    """Rollout-based UCT player with no neural network."""

    def __init__(
        self,
        game,
        simulation_num: int,
        c_uct: float = math.sqrt(2.0),
        rng: random.Random | None = None,
    ):
        if simulation_num < 2:
            raise ValueError("simulation_num must be at least 2")
        self.game = game
        self.simulation_num = simulation_num
        self.c_uct = c_uct
        self.rng = rng if rng is not None else random.Random()
        self.reset()

    def reset(self) -> None:
        self._actions: dict[tuple, list[int]] = {}
        self._visits: dict[tuple, list[int]] = {}
        self._values: dict[tuple, list[float]] = {}
        self._total: dict[tuple, int] = {}
        self._terminal: dict[tuple, object] = {}

    def select_action(self, board, player) -> int:
        legal = self.game.available_actions(board)
        if not legal:
            raise ValueError("No legal actions available")
        if len(legal) == 1:
            return int(legal[0])

        for _ in range(self.simulation_num):
            self._search(board, player)

        state = (board, player)
        actions = self._actions[state]
        visits = self._visits[state]
        best = max(visits)
        best_actions = [a for a, v in zip(actions, visits) if v == best]
        return int(self.rng.choice(best_actions))

    def _search(self, board, player) -> float:
        state = (board, player)
        if state not in self._actions:
            actions = list(self.game.available_actions(board))
            self.rng.shuffle(actions)
            self._actions[state] = actions
            self._visits[state] = [0] * len(actions)
            self._values[state] = [0.0] * len(actions)
            self._total[state] = 1
            return -self._rollout(board, player)

        actions = self._actions[state]
        visits = self._visits[state]
        values = self._values[state]
        log_total = math.log(self._total[state])

        best_idx = 0
        best_score = -math.inf
        for i, count in enumerate(visits):
            if count == 0:
                best_idx = i
                break
            score = values[i] / count + self.c_uct * math.sqrt(log_total / count)
            if score > best_score:
                best_score = score
                best_idx = i

        action = actions[best_idx]
        next_board, next_player = self.game.next_state(board, action, player)
        term_key = (next_board, action, player)
        if term_key not in self._terminal:
            self._terminal[term_key] = self.game.is_terminal_state(
                next_board, action, player
            )
        winner = self._terminal[term_key]
        if winner is not None:
            value = float(self.game.compute_reward(winner, player))
        else:
            value = self._search(next_board, next_player)

        values[best_idx] += value
        visits[best_idx] += 1
        self._total[state] += 1
        return -value

    def _rollout(self, board, root_player) -> float:
        current_board = board
        current_player = root_player
        while True:
            actions = self.game.available_actions(current_board)
            if not actions:
                return 0.0
            action = self.rng.choice(actions)
            next_board, next_player = self.game.next_state(
                current_board, action, current_player
            )
            winner = self.game.is_terminal_state(next_board, action, current_player)
            if winner is not None:
                return float(self.game.compute_reward(winner, root_player))
            current_board, current_player = next_board, next_player


class AlphaZeroPlayer:
    """Greedy-visit-count MCTS player backed by an AlphaZero neural network."""

    def __init__(self, game, nnet, config, rng: random.Random):
        self.game = game
        self.nnet = nnet
        self.config = config
        self.rng = rng
        self._mcts: MCTS | None = None

    def reset(self) -> None:
        self._mcts = MCTS(self.nnet, self.game, self.config)

    def select_action(self, board, player) -> int:
        if self._mcts is None:
            self.reset()
        actions, counts = self._mcts.simulate(board, player)
        if len(actions) == 0:
            raise ValueError("No legal actions available")
        best = numpy.max(counts)
        best_actions = actions[counts == best].tolist()
        return int(self.rng.choice(best_actions))


def play_game(game, first_player, second_player):
    """Play one complete game and return the winning player id or Game.DRAW."""
    board, player = game.get_initial_state()
    first_id = player
    max_moves = game.args.rows * game.args.columns
    for _ in range(max_moves + 1):
        actor = first_player if player == first_id else second_player
        action = actor.select_action(board, player)
        next_board, next_player = game.next_state(board, action, player)
        winner = game.is_terminal_state(next_board, action, player)
        if winner is not None:
            return winner
        board, player = next_board, next_player
    raise RuntimeError(f"Game exceeded maximum possible moves ({max_moves})")


def evaluate(
    game,
    candidate,
    opponent,
    opponent_name: str,
    game_name: str,
    num_games: int,
    az_sims: int,
    opponent_sims: int | None = None,
) -> EvalResult:
    """Run *num_games* alternating first player and return aggregate counts."""
    wins = draws = losses = 0
    _, first_id = game.get_initial_state()
    second_id = game.next_player(first_id)
    start = time.perf_counter()

    for idx in range(num_games):
        candidate.reset()
        opponent.reset()
        if idx % 2 == 0:
            winner = play_game(game, candidate, opponent)
            candidate_id = first_id
        else:
            winner = play_game(game, opponent, candidate)
            candidate_id = second_id

        if winner == game.DRAW:
            draws += 1
        elif winner == candidate_id:
            wins += 1
        else:
            losses += 1

    elapsed = time.perf_counter() - start
    return EvalResult(
        game=game_name,
        opponent=opponent_name,
        games=num_games,
        wins=wins,
        draws=draws,
        losses=losses,
        az_sims=az_sims,
        opponent_sims=opponent_sims,
        elapsed_sec=round(elapsed, 2),
    )


def format_results(results: list[EvalResult], fmt: str = "markdown") -> str:
    """Format evaluation results as markdown, plain text, or JSON."""
    if fmt == "json":
        payload = []
        for r in results:
            row = asdict(r)
            row["win_rate"] = round(r.win_rate, 4)
            row["score_rate"] = round(r.score_rate, 4)
            payload.append(row)
        return json.dumps(payload, indent=2)

    if fmt == "text":
        lines = []
        for r in results:
            opp = (
                f"{r.opponent} ({r.opponent_sims} sims)"
                if r.opponent_sims is not None
                else r.opponent
            )
            lines.append(
                f"{r.game} (AZ {r.az_sims} sims) vs {opp}: "
                f"{r.wins}W-{r.draws}D-{r.losses}L / {r.games} "
                f"(score {r.score_rate * 100:.1f}%, {r.elapsed_sec:.2f}s)"
            )
        return "\n".join(lines)

    lines = [
        "| Game | Opponent | Games | AZ sims | Opp sims | W / D / L | Score | Time (s) |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for r in results:
        opp_sims = str(r.opponent_sims) if r.opponent_sims is not None else "—"
        lines.append(
            f"| `{r.game}` | {r.opponent} | {r.games} | {r.az_sims} | {opp_sims} | "
            f"{r.wins} / {r.draws} / {r.losses} | {r.score_rate * 100:.1f}% | {r.elapsed_sec:.2f} |"
        )
    return "\n".join(lines)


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
        description="Evaluate an AlphaZero checkpoint vs Random and Pure MCTS."
    )
    parser.add_argument(
        "--game",
        choices=tuple(GAME_REGISTRY.keys()),
        default="connect4",
        help="Game preset to evaluate (default: %(default)s).",
    )
    parser.add_argument(
        "--opponent",
        choices=("random", "pure-mcts", "both"),
        default="both",
        help="Baseline opponent(s) to run (default: %(default)s).",
    )
    parser.add_argument(
        "--games",
        type=_positive_int(1),
        default=50,
        help="Number of games per opponent, alternating first player (default: %(default)s).",
    )
    parser.add_argument(
        "--simulation-num",
        type=_positive_int(2),
        default=100,
        help="MCTS simulations per AlphaZero move (default: %(default)s).",
    )
    parser.add_argument(
        "--pure-mcts-sims",
        type=_positive_int(2),
        default=100,
        help="Rollout simulations per Pure MCTS move (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Checkpoint path prefix or exact .pt file (defaults to preset path).",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Continue with randomly initialized weights if no checkpoint is found.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible tie-breaking and rollouts (default: %(default)s).",
    )
    parser.add_argument(
        "--threads",
        type=_positive_int(1),
        default=None,
        help="Limit PyTorch intra-op CPU threads.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "text", "json"),
        default="markdown",
        help="Output format (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> list[EvalResult]:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    random.seed(args.seed)
    numpy.random.seed(args.seed)
    rng = random.Random(args.seed)

    config_class, game_class = GAME_REGISTRY[args.game]
    config = config_class(simulation_num=args.simulation_num)
    game = game_class(config)
    nnet = AlphaZeroNNet(game, config)

    ckpt_path = args.checkpoint_path or config.save_checkpoint_path
    if not nnet.load_checkpoint(ckpt_path) and not args.allow_untrained:
        parser.error(f"could not load checkpoint matching {ckpt_path}*.pt")

    candidate = AlphaZeroPlayer(
        game, nnet, config, rng=random.Random(rng.getrandbits(64))
    )
    opponents = ("random", "pure-mcts") if args.opponent == "both" else (args.opponent,)
    results = []
    for opp_name in opponents:
        opp_rng = random.Random(rng.getrandbits(64))
        if opp_name == "random":
            opp = RandomPlayer(game, opp_rng)
            opp_sims = None
        else:
            opp = PureMCTSPlayer(game, simulation_num=args.pure_mcts_sims, rng=opp_rng)
            opp_sims = args.pure_mcts_sims
        results.append(
            evaluate(
                game=game,
                candidate=candidate,
                opponent=opp,
                opponent_name=opp_name,
                game_name=args.game,
                num_games=args.games,
                az_sims=args.simulation_num,
                opponent_sims=opp_sims,
            )
        )

    print(format_results(results, fmt=args.format))
    return results


if __name__ == "__main__":
    main()
