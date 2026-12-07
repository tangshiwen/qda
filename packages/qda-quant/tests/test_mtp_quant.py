"""Tests for MTP / DSpark source-only quantization in `qda-quant` compressed-tensors export."""

from __future__ import annotations

import json

import torch
from qda_quant.format import Format
from qda_quant.output.exporters import CompressedTensors
from qda_quant.output.mtp_quant import (
    classify_mtp_module,
    filter_mtp_draft_ignore,
    mtp_override_targets,
    quantize_mtp_weight,
)
from qda_quant.target import Target


def test_classify_mtp_module():
    assert classify_mtp_module("mtp.0.ffn.experts.42.w1") == "expert"
    assert classify_mtp_module("mtp.2.ffn.experts.255.w2") == "expert"
    assert classify_mtp_module("mtp.1.attn.wq_b") == "linear"
    assert classify_mtp_module("mtp.0.attn.wq_a") == "linear"
    assert classify_mtp_module("mtp.0.ffn.shared_experts.w3") == "linear"
    assert classify_mtp_module("mtp.0.main_proj") == "linear"
    # Always-float modules must return None
    assert classify_mtp_module("mtp.0.attn.wo_a") is None
    assert classify_mtp_module("mtp.0.ffn.gate") is None
    assert classify_mtp_module("mtp.2.final_correction.blocks") is None
    assert classify_mtp_module("mtp.1.confidence_head.proj") is None
    assert classify_mtp_module("layers.0.ffn.experts.0.w1") is None


def test_quantize_mtp_weight_w4a8i_and_w8a8i():
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    tgt = Target.stored("sm80")

    qp4 = quantize_mtp_weight(w, Format.parse("w4a8i"), tgt, kind="moe", clip="mse", device=torch.device("cpu"))
    assert qp4["format"] == "w4a8i-sym-pc"
    assert qp4["codes"].shape == (32, 64)
    assert qp4["scale"].shape == (32, 1)
    assert "zero_point" not in qp4

    qp8 = quantize_mtp_weight(
        w, Format.parse("w8a8i-sym-pc"), tgt, kind="dense", clip="minmax", device=torch.device("cpu")
    )
    assert qp8["format"] == "w8a8i-sym-pc"
    assert qp8["codes"].shape == (32, 64)
    assert qp8["scale"].shape == (32, 1)


def test_filter_mtp_draft_ignore_and_override_targets():
    draft = (
        "model.layers.43.attn.fused_wqa_wkv",
        "model.layers.43.attn.wq_b",
        "model.layers.43.attn.wo_a",
        "model.layers.43.attn.wo_b",
        "model.layers.43.ffn.shared_experts.gate_up_proj",
        "model.layers.43.ffn.shared_experts.down_proj",
        r"re:model\.layers\.43\.ffn\.experts\.\d+\.w[123]",
    )
    q_mtp = {
        "mtp.0.ffn.experts.0.w1",
        "mtp.0.attn.wq_a",
        "mtp.0.attn.wkv",
        "mtp.0.attn.wq_b",
        "mtp.0.ffn.shared_experts.w1",
        "mtp.0.ffn.shared_experts.w3",
        "mtp.0.ffn.shared_experts.w2",
    }
    kept = filter_mtp_draft_ignore(draft, q_mtp, num_hidden_layers=43)
    assert kept == {"model.layers.43.attn.wo_a", "model.layers.43.attn.wo_b"}

    w4 = Format.parse("w4a8i")
    w8 = Format.parse("w8a8i-sym-pc")
    overrides = mtp_override_targets(
        {
            w4.name: (w4, {"mtp.0.ffn.experts.0.w1"}),
            w8.name: (w8, {"mtp.0.attn.wq_a", "mtp.0.attn.wkv", "mtp.0.main_proj"}),
        },
        body_fmt=w4,
        num_hidden_layers=43,
    )
    assert len(overrides) == 1
    targets, fmt = overrides[0]
    assert fmt == w8
    assert "mtp.0.attn.wq_a" in targets
    assert "model.layers.43.attn.fused_wqa_wkv" in targets
    assert "mtp.0.main_proj" in targets


def test_compressed_tensors_exporter_mtp_settings():
    exp = CompressedTensors(
        quantize_mtp=True,
        mtp_expert_format="w4a8i",
        mtp_linear_format="w8a8i-sym-pc",
        mtp_clip="mse",
    )
    assert exp.quantize_mtp is True
    assert exp.mtp_expert_format == "w4a8i"
    assert exp.mtp_linear_format == "w8a8i-sym-pc"
    assert exp.mtp_clip == "mse"
