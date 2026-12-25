#!/usr/bin/env python3
"""Export pretrained AlphaZero PyTorch checkpoints to self-contained ONNX models."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from alphazero.config import AlphaZeroConfig  # noqa: E402
from alphazero.game import Game  # noqa: E402
from alphazero.nnet import _AlphaZeroModel  # noqa: E402
from connect4.config import Connect4Config  # noqa: E402
from connect4.game import Connect4Game  # noqa: E402
from gomoku_15_15.config import GomokuConfig as Gomoku15Config  # noqa: E402
from gomoku_15_15.game import GomokuGame as Gomoku15Game  # noqa: E402
from gomoku_9_9.config import GomokuConfig as Gomoku9Config  # noqa: E402
from gomoku_9_9.game import GomokuGame as Gomoku9Game  # noqa: E402

MAX_SUPPORTED_IR_VERSION = 10
DEFAULT_OPSET = 18
DEFAULT_ATOL = 1e-4


@dataclass(frozen=True)
class PresetSpec:
    """Metadata describing an exportable AlphaZero board-game preset."""

    id: str
    name: str
    game_type: str
    config_cls: type[AlphaZeroConfig]
    game_cls: type[Game]
    default_checkpoint_prefix: str
    browser_default_simulations: int

    @property
    def config(self) -> AlphaZeroConfig:
        return self.config_cls()

    @property
    def rows(self) -> int:
        return self.config.rows

    @property
    def columns(self) -> int:
        return self.config.columns

    @property
    def n_in_row(self) -> int:
        return int(getattr(self.config, "n_in_row"))

    @property
    def action_space_size(self) -> int:
        return self.rows * self.columns


@dataclass(frozen=True)
class ParityReport:
    """Maximum absolute numerical differences between PyTorch and ONNX Runtime."""

    preset_id: str
    num_samples: int
    atol: float
    max_logits_diff: float
    max_policy_diff: float
    max_value_diff: float

    @property
    def passed(self) -> bool:
        return (
            self.max_logits_diff <= self.atol
            and self.max_policy_diff <= self.atol
            and self.max_value_diff <= self.atol
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "numSamples": self.num_samples,
            "atol": self.atol,
            "maxLogitsDiff": float(self.max_logits_diff),
            "maxPolicyDiff": float(self.max_policy_diff),
            "maxValueDiff": float(self.max_value_diff),
        }


PRESETS: dict[str, PresetSpec] = {
    "connect4": PresetSpec(
        id="connect4",
        name="Connect4 (6×7)",
        game_type="connect4",
        config_cls=Connect4Config,
        game_cls=Connect4Game,
        default_checkpoint_prefix="connect4/data/model",
        browser_default_simulations=48,
    ),
    "gomoku_9_9": PresetSpec(
        id="gomoku_9_9",
        name="Gomoku 9×9",
        game_type="gomoku",
        config_cls=Gomoku9Config,
        game_cls=Gomoku9Game,
        default_checkpoint_prefix="gomoku_9_9/data/model",
        browser_default_simulations=32,
    ),
    "gomoku_15_15": PresetSpec(
        id="gomoku_15_15",
        name="Gomoku 15×15",
        game_type="gomoku",
        config_cls=Gomoku15Config,
        game_cls=Gomoku15Game,
        default_checkpoint_prefix="gomoku_15_15/data/model",
        browser_default_simulations=16,
    ),
}


def resolve_checkpoint_file(path_or_prefix: str | Path) -> Path:
    """Resolve an exact `.pt` checkpoint path or newest matching `<prefix>*.pt`."""
    raw = Path(path_or_prefix)
    candidates = [raw]
    if not raw.is_absolute():
        candidates.append(REPO_ROOT / raw)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    for candidate in candidates:
        matches = glob.glob(f"{candidate}*.pt")
        if matches:
            return Path(max(matches, key=os.path.getmtime)).resolve()

    raise FileNotFoundError(f"No checkpoint found for '{path_or_prefix}'")


def build_model_for_preset(spec: PresetSpec) -> _AlphaZeroModel:
    """Construct a contiguous CPU `_AlphaZeroModel` in eval mode for *spec*."""
    cfg = spec.config
    model = _AlphaZeroModel(
        cfg.rows,
        cfg.columns,
        cfg.conv_filters,
        cfg.conv_kernel,
        cfg.residual_block_num,
    )
    model.eval()
    return model


def load_model_for_preset(spec: PresetSpec, checkpoint_path: Path) -> _AlphaZeroModel:
    """Load model weights from a full or weights-only `.pt` checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model = build_model_for_preset(spec)
    model.load_state_dict(state_dict)
    model.to(memory_format=torch.contiguous_format)
    model.eval()
    return model


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _sample_canonical_states(
    spec: PresetSpec, num_samples: int, seed: int
) -> np.ndarray:
    """Generate deterministic NCHW float32 inputs from legal game positions."""
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    rng = random.Random(seed)
    game = spec.game_cls(spec.config)
    samples: list[np.ndarray] = []

    board, player = game.get_initial_state()
    samples.append(np.transpose(game.get_canonical_form(board, player), (2, 0, 1)))

    max_plies = min(20, spec.action_space_size - 1)
    while len(samples) < num_samples:
        board, player = game.get_initial_state()
        plies = rng.randint(1, max_plies)
        for _ in range(plies):
            actions = game.available_actions(board)
            if not actions:
                break
            action = rng.choice(actions)
            next_board, next_player = game.next_state(board, action, player)
            if game.is_terminal_state(next_board, action, player) is not None:
                break
            board, player = next_board, next_player
        samples.append(np.transpose(game.get_canonical_form(board, player), (2, 0, 1)))

    return np.stack(samples, axis=0).astype(np.float32, copy=False)


def export_preset(
    spec: PresetSpec,
    model: _AlphaZeroModel,
    output_path: Path,
    *,
    opset: int = DEFAULT_OPSET,
) -> tuple[int, int]:
    """Export *model* to a single self-contained ONNX file and validate it.

    Returns ``(ir_version, opset_version)``.
    """
    import onnx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = output_path.with_name(output_path.name + ".data")
    if sidecar.exists():
        sidecar.unlink()

    # Batch size 2 prevents torch.export from specializing dynamic dim 0 to 1.
    example_input = torch.zeros(2, 2, spec.rows, spec.columns, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1)

    with torch.inference_mode():
        torch.onnx.export(
            model,
            (example_input,),
            str(output_path),
            input_names=["state"],
            output_names=["policy_logits", "value"],
            opset_version=opset,
            dynamo=True,
            external_data=False,
            optimize=True,
            dynamic_shapes={"x": {0: batch_dim}},
        )

    if sidecar.exists():
        sidecar.unlink()
        raise RuntimeError(
            f"Unexpected external data sidecar emitted for {output_path}"
        )

    proto = onnx.load(str(output_path), load_external_data=False)
    onnx.checker.check_model(proto)
    if proto.ir_version > MAX_SUPPORTED_IR_VERSION:
        raise RuntimeError(
            f"Exported ONNX IR version {proto.ir_version} exceeds "
            f"MAX_SUPPORTED_IR_VERSION={MAX_SUPPORTED_IR_VERSION}"
        )
    exported_opset = next(
        (imp.version for imp in proto.opset_import if imp.domain == ""),
        opset,
    )
    return int(proto.ir_version), int(exported_opset)


def verify_parity(
    spec: PresetSpec,
    model: _AlphaZeroModel,
    onnx_path: Path,
    *,
    num_samples: int = 5,
    seed: int = 42,
    atol: float = DEFAULT_ATOL,
) -> ParityReport:
    """Compare PyTorch and ONNX Runtime outputs across realistic game states."""
    import onnxruntime as ort

    states = _sample_canonical_states(spec, num_samples=num_samples, seed=seed)
    model.eval()
    with torch.inference_mode():
        pt_logits_t, pt_value_t = model(torch.from_numpy(states))
        pt_logits = pt_logits_t.numpy()
        pt_value = pt_value_t.numpy()
    pt_policy = _softmax(pt_logits)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(2, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    # Evaluate both batched and batch=1 (matching browser MCTS usage).
    ort_logits, ort_value = session.run(None, {"state": states})
    ort_policy = _softmax(ort_logits)

    single_logits_list = []
    single_value_list = []
    for i in range(states.shape[0]):
        sl, sv = session.run(None, {"state": states[i : i + 1]})
        single_logits_list.append(sl)
        single_value_list.append(sv)
    single_logits = np.concatenate(single_logits_list, axis=0)
    single_value = np.concatenate(single_value_list, axis=0)
    single_policy = _softmax(single_logits)

    max_logits_diff = float(
        max(
            np.max(np.abs(pt_logits - ort_logits)),
            np.max(np.abs(pt_logits - single_logits)),
        )
    )
    max_policy_diff = float(
        max(
            np.max(np.abs(pt_policy - ort_policy)),
            np.max(np.abs(pt_policy - single_policy)),
        )
    )
    max_value_diff = float(
        max(
            np.max(np.abs(pt_value - ort_value)),
            np.max(np.abs(pt_value - single_value)),
        )
    )

    report = ParityReport(
        preset_id=spec.id,
        num_samples=num_samples,
        atol=atol,
        max_logits_diff=max_logits_diff,
        max_policy_diff=max_policy_diff,
        max_value_diff=max_value_diff,
    )
    if not report.passed:
        raise ValueError(
            f"ONNX parity check failed for {spec.id}: "
            f"max_logits_diff={max_logits_diff:.3e}, "
            f"max_policy_diff={max_policy_diff:.3e}, "
            f"max_value_diff={max_value_diff:.3e} (atol={atol:.3e})"
        )
    return report


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_label(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _read_onnx_versions(onnx_path: Path) -> tuple[int, int]:
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=False)
    opset = next(
        (imp.version for imp in proto.opset_import if imp.domain == ""),
        0,
    )
    return int(proto.ir_version), int(opset)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export AlphaZero PyTorch checkpoints to ONNX for browser inference."
    )
    parser.add_argument(
        "--preset",
        choices=("all", *PRESETS.keys()),
        default="all",
        help="Preset to export (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist/models"),
        help="Directory for exported .onnx files and manifest.json.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Override checkpoint file or prefix (only valid with a single preset).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help=f"ONNX opset version (default: {DEFAULT_OPSET}).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify PyTorch vs ONNX Runtime parity after export.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip export and verify existing .onnx files in --output-dir.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help=f"Absolute tolerance for parity verification (default: {DEFAULT_ATOL}).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of board states per preset during parity verification (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for parity sample generation (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.checkpoint_path is not None and args.preset == "all":
        parser.error("--checkpoint-path can only be used with a single --preset")

    preset_ids = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"

    existing_presets: dict[str, Any] = {}
    if args.preset != "all" and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_presets = dict(existing.get("presets", {}))

    manifest_presets: dict[str, Any] = dict(existing_presets)
    for preset_id in preset_ids:
        spec = PRESETS[preset_id]
        cfg = spec.config
        ckpt_source = (
            args.checkpoint_path
            if args.checkpoint_path is not None
            else spec.default_checkpoint_prefix
        )
        checkpoint_path = resolve_checkpoint_file(ckpt_source)
        model = load_model_for_preset(spec, checkpoint_path)
        onnx_path = output_dir / f"{preset_id}.onnx"

        if args.verify_only:
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Expected ONNX model at {onnx_path}")
            ir_version, opset_version = _read_onnx_versions(onnx_path)
        else:
            ir_version, opset_version = export_preset(
                spec, model, onnx_path, opset=args.opset
            )

        report: ParityReport | None = None
        if args.verify or args.verify_only:
            report = verify_parity(
                spec,
                model,
                onnx_path,
                num_samples=args.num_samples,
                seed=args.seed,
                atol=args.atol,
            )

        size_bytes = onnx_path.stat().st_size
        entry: dict[str, Any] = {
            "id": spec.id,
            "name": spec.name,
            "gameType": spec.game_type,
            "rows": spec.rows,
            "columns": spec.columns,
            "nInRow": spec.n_in_row,
            "actionSpaceSize": spec.action_space_size,
            "cPuct": float(cfg.c_puct),
            "defaultSimulations": spec.browser_default_simulations,
            "trainingSimulations": int(cfg.simulation_num),
            "convFilters": int(cfg.conv_filters),
            "residualBlocks": int(cfg.residual_block_num),
            "checkpoint": _relative_label(checkpoint_path),
            "file": onnx_path.name,
            "bytes": size_bytes,
            "sha256": _sha256_file(onnx_path),
            "opset": opset_version,
            "irVersion": ir_version,
            "inputName": "state",
            "inputShape": [1, 2, spec.rows, spec.columns],
            "policyOutputName": "policy_logits",
            "valueOutputName": "value",
        }
        if report is not None:
            entry["parity"] = report.to_dict()
            print(
                f"{preset_id}: {size_bytes / (1024 * 1024):.2f} MiB "
                f"(IR {ir_version}, opset {opset_version}) "
                f"parity OK (logits={report.max_logits_diff:.2e}, "
                f"policy={report.max_policy_diff:.2e}, "
                f"value={report.max_value_diff:.2e})"
            )
        else:
            print(
                f"{preset_id}: {size_bytes / (1024 * 1024):.2f} MiB "
                f"(IR {ir_version}, opset {opset_version})"
            )
        manifest_presets[preset_id] = entry

    if not args.verify_only:
        manifest = {
            "schemaVersion": 1,
            "presets": manifest_presets,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
