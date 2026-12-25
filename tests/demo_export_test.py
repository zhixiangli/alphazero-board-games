"""Tests for scripts/export_onnx.py and demo static web metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
import torch

from alphazero.nnet import AlphaZeroNNet
from connect4.config import Connect4Config
from connect4.game import Connect4Game
from gomoku_15_15.config import GomokuConfig as Gomoku15Config
from gomoku_15_15.game import GomokuGame as Gomoku15Game
from gomoku_9_9.config import GomokuConfig as Gomoku9Config
from gomoku_9_9.game import GomokuGame as Gomoku9Game

REPO_ROOT = Path(__file__).resolve().parent.parent


def _require_onnx_deps():
    """Import ONNX export/runtime deps, failing when DEMO_REQUIRE_ONNX=1."""
    if os.environ.get("DEMO_REQUIRE_ONNX") == "1":
        import onnx
        import onnxruntime
        import onnxscript

        return onnx, onnxscript, onnxruntime

    onnx = pytest.importorskip("onnx")
    onnxscript = pytest.importorskip("onnxscript")
    onnxruntime = pytest.importorskip("onnxruntime")
    return onnx, onnxscript, onnxruntime


@pytest.fixture(scope="module")
def exported_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export all three pretrained presets once for parity and contract tests."""
    _require_onnx_deps()
    from scripts.export_onnx import main

    out_dir = tmp_path_factory.mktemp("onnx_models")
    exit_code = main(["--preset", "all", "--output-dir", str(out_dir), "--verify"])
    assert exit_code == 0
    return out_dir


@pytest.mark.unit
def test_presets_cover_all_three_games() -> None:
    from scripts.export_onnx import PRESETS

    assert set(PRESETS) == {"connect4", "gomoku_9_9", "gomoku_15_15"}
    assert (PRESETS["connect4"].rows, PRESETS["connect4"].columns) == (6, 7)
    assert (PRESETS["gomoku_9_9"].rows, PRESETS["gomoku_9_9"].columns) == (9, 9)
    assert (PRESETS["gomoku_15_15"].rows, PRESETS["gomoku_15_15"].columns) == (15, 15)


@pytest.mark.unit
def test_resolve_checkpoint_file_handles_exact_prefix_and_missing(
    tmp_path: Path,
) -> None:
    from scripts.export_onnx import resolve_checkpoint_file

    older = tmp_path / "model.100.pt"
    newer = tmp_path / "model.200.pt"
    older.write_bytes(b"old")
    time.sleep(0.02)
    newer.write_bytes(b"new")

    assert resolve_checkpoint_file(str(older)) == older.resolve()
    assert resolve_checkpoint_file(str(tmp_path / "model")) == newer.resolve()

    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_file(str(tmp_path / "missing"))


@pytest.mark.unit
def test_load_model_tolerates_weights_only_checkpoint(tmp_path: Path) -> None:
    from scripts.export_onnx import PRESETS, load_model_for_preset

    spec = PRESETS["connect4"]
    ckpt_src = resolve_real_checkpoint("connect4")
    raw = torch.load(ckpt_src, map_location="cpu", weights_only=True)
    weights_only_path = tmp_path / "weights_only.pt"
    torch.save({"model": raw["model"]}, weights_only_path)

    model = load_model_for_preset(spec, weights_only_path)
    assert not model.training
    for param in model.parameters():
        assert param.is_contiguous()


@pytest.mark.unit
def test_cli_rejects_checkpoint_override_with_all_presets(tmp_path: Path) -> None:
    from scripts.export_onnx import main

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--preset",
                "all",
                "--checkpoint-path",
                "connect4/data/model",
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert exc.value.code != 0


def resolve_real_checkpoint(preset: str) -> Path:
    from scripts.export_onnx import PRESETS, resolve_checkpoint_file

    return resolve_checkpoint_file(PRESETS[preset].default_checkpoint_prefix)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("preset", "config_cls", "game_cls"),
    [
        ("connect4", Connect4Config, Connect4Game),
        ("gomoku_9_9", Gomoku9Config, Gomoku9Game),
        ("gomoku_15_15", Gomoku15Config, Gomoku15Game),
    ],
)
def test_exported_onnx_is_self_contained_and_matches_pytorch(
    exported_models: Path,
    preset: str,
    config_cls,
    game_cls,
) -> None:
    onnx, _, ort = _require_onnx_deps()
    from scripts.export_onnx import PRESETS, load_model_for_preset, verify_parity

    spec = PRESETS[preset]
    onnx_path = exported_models / f"{preset}.onnx"
    assert onnx_path.is_file()
    assert onnx_path.stat().st_size > 100_000
    assert not (exported_models / f"{preset}.onnx.data").exists()

    proto = onnx.load(str(onnx_path), load_external_data=False)
    onnx.checker.check_model(proto)
    assert proto.ir_version <= 10
    assert [inp.name for inp in proto.graph.input] == ["state"]
    assert [out.name for out in proto.graph.output] == ["policy_logits", "value"]

    ckpt_path = resolve_real_checkpoint(preset)
    model = load_model_for_preset(spec, ckpt_path)
    report = verify_parity(spec, model, onnx_path, num_samples=4, seed=7, atol=1e-4)
    assert report.max_logits_diff < 1e-4
    assert report.max_policy_diff < 1e-4
    assert report.max_value_diff < 1e-4

    # Cross-check against AlphaZeroNNet.predict (channels_last + JIT BN fusion)
    config = config_cls()
    game = game_cls(config)
    nnet = AlphaZeroNNet(game, config)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    nnet.model.load_state_dict(ckpt["model"])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    board, player = game.get_initial_state()
    canonical = game.get_canonical_form(board, player)
    pt_policy, pt_value = nnet.predict(canonical)
    nchw = np.transpose(canonical, (2, 0, 1))[None, ...].astype(np.float32)
    ort_logits, ort_value = session.run(None, {"state": nchw})
    shifted = ort_logits[0] - np.max(ort_logits[0])
    ort_policy = np.exp(shifted) / np.sum(np.exp(shifted))

    np.testing.assert_allclose(ort_policy, pt_policy, atol=1e-4)
    assert abs(float(ort_value[0, 0]) - float(pt_value)) < 1e-4

    # Verify dynamic batch dimension accepts batch > 1
    batch = np.repeat(nchw, 2, axis=0)
    b_logits, b_value = session.run(None, {"state": batch})
    assert b_logits.shape == (2, spec.action_space_size)
    assert b_value.shape == (2, 1)


@pytest.mark.integration
def test_manifest_records_valid_sha256_and_metadata(exported_models: Path) -> None:
    manifest_path = exported_models / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schemaVersion"] == 1
    assert set(manifest["presets"]) == {"connect4", "gomoku_9_9", "gomoku_15_15"}
    for preset_id, entry in manifest["presets"].items():
        model_file = exported_models / entry["file"]
        assert model_file.is_file()
        data = model_file.read_bytes()
        assert entry["id"] == preset_id
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["irVersion"] <= 10
        assert entry["inputName"] == "state"
        assert entry["policyOutputName"] == "policy_logits"
        assert entry["valueOutputName"] == "value"
        assert entry["parity"]["passed"] is True


@pytest.mark.integration
def test_verify_parity_detects_mismatched_weights(
    exported_models: Path,
) -> None:
    _require_onnx_deps()
    from scripts.export_onnx import PRESETS, build_model_for_preset, verify_parity

    spec = PRESETS["connect4"]
    torch.manual_seed(999)
    random_model = build_model_for_preset(spec)
    with pytest.raises(ValueError, match="parity"):
        verify_parity(
            spec,
            random_model,
            exported_models / "connect4.onnx",
            num_samples=2,
            seed=1,
            atol=1e-4,
        )


SITE_URL = "https://zhixiangli.github.io/alphazero-board-games/"
OG_IMAGE_URL = "https://zhixiangli.github.io/alphazero-board-games/og.png"
REPO_URL = "https://github.com/zhixiangli/alphazero-board-games"
WEB_DIR = REPO_ROOT / "web"


class _HeadMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_title = False
        self._in_ld = False
        self.title_parts: list[str] = []
        self.metas: dict[str, str] = {}
        self.links: list[dict[str, str]] = []
        self.json_ld_blocks: list[str] = []
        self._ld_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "title":
            self._in_title = True
        elif t == "meta":
            key = attr_map.get("name") or attr_map.get("property")
            if key and "content" in attr_map:
                self.metas[key.lower()] = attr_map["content"]
        elif t == "link":
            self.links.append(attr_map)
        elif (
            t == "script" and attr_map.get("type", "").lower() == "application/ld+json"
        ):
            self._in_ld = True
            self._ld_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "script" and self._in_ld:
            self._in_ld = False
            self.json_ld_blocks.append("".join(self._ld_buf))

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._in_ld:
            self._ld_buf.append(data)


@pytest.mark.unit
def test_web_index_seo_geo_and_json_ld() -> None:
    index_path = WEB_DIR / "index.html"
    assert index_path.is_file()
    parser = _HeadMetaParser()
    parser.feed(index_path.read_text(encoding="utf-8"))

    title = "".join(parser.title_parts).strip()
    assert 0 < len(title) <= 60, f"title length {len(title)} exceeds 60: {title!r}"

    description = parser.metas.get("description", "").strip()
    assert 0 < len(description) <= 155, (
        f"description length {len(description)} exceeds 155: {description!r}"
    )

    canonicals = [
        link.get("href") for link in parser.links if link.get("rel") == "canonical"
    ]
    assert canonicals == [SITE_URL]

    assert parser.metas.get("og:title") == title
    assert parser.metas.get("og:description") == description
    assert parser.metas.get("og:image") == OG_IMAGE_URL
    assert parser.metas.get("og:url") == SITE_URL
    assert parser.metas.get("og:type") == "website"

    assert parser.metas.get("twitter:card") == "summary_large_image"
    assert parser.metas.get("twitter:title") == title
    assert parser.metas.get("twitter:description") == description
    assert parser.metas.get("twitter:image") == OG_IMAGE_URL

    assert len(parser.json_ld_blocks) >= 1
    entities: list[dict] = []
    for block in parser.json_ld_blocks:
        parsed = json.loads(block)
        if isinstance(parsed, dict) and "@graph" in parsed:
            entities.extend(parsed["@graph"])
        elif isinstance(parsed, list):
            entities.extend(parsed)
        else:
            entities.append(parsed)

    by_type = {entity.get("@type"): entity for entity in entities}
    for required_type in ("SoftwareSourceCode", "WebApplication"):
        assert required_type in by_type, f"missing JSON-LD {required_type}"
        entity = by_type[required_type]
        assert entity.get("license")
        assert entity.get("programmingLanguage")
        assert entity.get("codeRepository") == REPO_URL
        assert entity.get("author", {}).get("name") == "Zhixiang Li"


@pytest.mark.unit
def test_web_crawl_and_llms_files() -> None:
    robots = (WEB_DIR / "robots.txt").read_text(encoding="utf-8")
    assert "User-agent: *" in robots
    assert "Allow: /" in robots
    assert f"Sitemap: {SITE_URL}sitemap.xml" in robots

    sitemap_root = ET.fromstring((WEB_DIR / "sitemap.xml").read_text(encoding="utf-8"))
    locs = [
        el.text.strip()
        for el in sitemap_root.iter()
        if el.tag.endswith("loc") and el.text
    ]
    assert SITE_URL in locs

    llms = (WEB_DIR / "llms.txt").read_text(encoding="utf-8")
    assert llms.startswith("# AlphaZero Board Games")
    assert SITE_URL in llms
    assert REPO_URL in llms
    assert "Apache-2.0" in llms


@pytest.mark.unit
def test_web_og_svg_is_valid_1280x640_text_svg() -> None:
    svg_text = (WEB_DIR / "og.svg").read_text(encoding="utf-8")
    assert "data:image/" not in svg_text.lower()
    assert not re.search(r"<script\b", svg_text, re.IGNORECASE)
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert root.attrib.get("width") == "1280"
    assert root.attrib.get("height") == "640"
    assert root.attrib.get("viewBox") == "0 0 1280 640"
