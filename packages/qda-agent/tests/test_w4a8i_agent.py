"""Tests for `qda-agent` W4A8-INT8 (`w4a8i`) support."""

from __future__ import annotations

from qda_agent.budget_source import DEFAULT_BPW
from qda_agent.judge.checks.formats import Stored, format_key
from qda_agent.judge.config import JudgeConfig
from qda_agent.prepare import FORMATS, SIZE_RATIO, _requested_format


def test_w4a8i_registered_in_prepare_and_budget():
    assert "w4a8i" in FORMATS
    assert "w4a8i" in SIZE_RATIO
    assert "w4a8i" in DEFAULT_BPW

    preset, fmt, explicit_group = _requested_format("w4a8i")
    assert preset == "w4a8i"
    assert fmt.name == "w4a8i-sym-pc"
    assert explicit_group is False

    preset2, fmt2, explicit_group2 = _requested_format("w4a8i-sym-pc")
    assert preset2 == "w4a8i"
    assert fmt2 == fmt
    assert explicit_group2 is True


def test_w4a8i_format_menu_and_judge_config():
    assert format_key("w4a8i") == "w4a8i"
    assert format_key("w4a8i-sym-pc") == "w4a8i"
    assert format_key("w4a8") == "w4a8"

    st = Stored(
        weight_bits=4,
        group_size=-1,
        symmetric=True,
        weight_type="int",
        strategy="channel",
        act=(8, "int", True),
    )
    assert st.family == "w4a8i"

    jc = JudgeConfig(kl_scorer="fakequant", kl_ref="/tmp/ref", contamination={"name": "none"})
    assert jc.kl_scorer == "fakequant"


def test_fakequant_scorer_layout_matches_default_kl_layout(tmp_path):
    import json
    from qda_agent.judge.jobs import _scorer_layout

    cfg = tmp_path / "score.yaml"
    cfg.write_text(
        json.dumps(
            {
                "checkpoint": "/tmp/ckpt",
                "reference": "/tmp/ref",
                "out": "/tmp/out",
                "scorer": {"fakequant": {}},
            }
        )
    )
    assert _scorer_layout(cfg, []) == (1, {})

