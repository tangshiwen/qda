"""Tests for DeepSeek-V4 / DeepSeek-V4-Flash block-diagonal R1 rotation (`_rotate_dsv4`)."""

from __future__ import annotations

import json

import torch
from qda_quant.steps._rotate_dsv4 import (
    _rotate_mtp_source,
    build_block_rotation,
    build_correction_blocks,
)
from safetensors.torch import save_file


def test_block_rotation_orthogonality_and_correction_identity():
    d, bs = 64, 16
    rot = build_block_rotation(d, block_size=bs, seed=42)
    eye = torch.eye(bs)
    assert (rot.blocks @ rot.blocks.transpose(-1, -2) - eye).abs().max().item() < 1e-5

    # Verify final_correction cancels main_norm and restores mtp_norm exactly:
    # u = rms_unit(Q @ m) = Q @ rms_unit(m)
    # logits = (u @ C) @ (head @ diag(gamma_main) @ Q.T).T == (gamma_mtp * rms_unit(m)) @ head.T
    torch.manual_seed(0)
    m = torch.randn(4, d, dtype=torch.float32)
    u_orig = m * torch.rsqrt(m.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    gamma_main = torch.rand(d) + 0.5
    gamma_mtp = torch.rand(d) + 0.5
    head = torch.randn(32, d)

    ref_logits = (u_orig * gamma_mtp) @ head.T

    u_rot = rot.right_apply(u_orig)  # row-vec: u_orig @ Q.T  <=> (Q @ u_orig.T).T
    corr = build_correction_blocks(rot, gamma_mtp, gamma_main).float()  # [nb, bs, bs]
    z = torch.einsum("tnb,nbc->tnc", u_rot.view(4, d // bs, bs), corr).reshape(4, d)
    head_rot = rot.right_apply(head * gamma_main.unsqueeze(0))
    got_logits = z @ head_rot.T
    # Relative error against bf16-stored correction blocks (mantissa ~4e-3)
    rel_err = (got_logits - ref_logits).abs().max().item() / ref_logits.abs().max().item()
    assert rel_err < 1e-2


def test_rotate_mtp_source_emits_final_and_context_corrections(tmp_path):
    d, bs, hc_mult, n_aux = 32, 16, 4, 3
    rot = build_block_rotation(d, block_size=bs, seed=7)
    gamma_main = torch.ones(d) * 1.5

    torch.manual_seed(1)
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v4", "hidden_size": d, "hc_mult": hc_mult})
    )
    tensors = {
        "mtp.0.attn_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.0.ffn_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.0.main_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.0.main_proj.weight": torch.randn(d, n_aux * d, dtype=torch.bfloat16),
        "mtp.0.attn.wq_a.weight": torch.randn(16, d, dtype=torch.bfloat16),
        "mtp.0.attn.wo_b.weight": torch.randn(d, 16, dtype=torch.bfloat16),
        "mtp.0.ffn.gate.weight": torch.randn(4, d, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w1.weight": torch.randn(16, d, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w2.weight": torch.randn(d, 16, dtype=torch.bfloat16),
        "mtp.0.hc_attn_fn": torch.randn(6, hc_mult * d, dtype=torch.bfloat16),
        "mtp.1.attn_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.1.ffn_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.1.norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.1.hc_head_fn": torch.randn(2, hc_mult * d, dtype=torch.bfloat16),
        "mtp.1.confidence_head.proj.weight": torch.randn(1, d + 8, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src / "model.safetensors"))

    changed, record = _rotate_mtp_source(src, rot, gamma_main, hc_mult=hc_mult, n_aux=n_aux)

    # All norms set to 1
    assert torch.equal(changed["mtp.0.attn_norm.weight"], torch.ones(d, dtype=torch.bfloat16))
    assert torch.equal(changed["mtp.0.main_norm.weight"], torch.ones(d, dtype=torch.bfloat16))
    assert torch.equal(changed["mtp.1.norm.weight"], torch.ones(d, dtype=torch.bfloat16))

    # Correction matrices synthesized with exact shape [n_blocks, bs, bs]
    assert "mtp.1.final_correction.blocks" in changed
    assert changed["mtp.1.final_correction.blocks"].shape == (d // bs, bs, bs)
    assert "mtp.0.context_correction.blocks" in changed
    assert "mtp.1.context_correction.blocks" in changed
    assert changed["mtp.0.context_correction.blocks"].shape == (d // bs, bs, bs)

    # Confidence head trailing Markov columns untouched
    assert torch.equal(
        changed["mtp.1.confidence_head.proj.weight"][:, d:],
        tensors["mtp.1.confidence_head.proj.weight"][:, d:],
    )
    assert record["final_correction"] == ["mtp.1.final_correction.blocks"]
    assert sorted(record["context_correction"]) == [
        "mtp.0.context_correction.blocks",
        "mtp.1.context_correction.blocks",
    ]


def test_rotate_dsv4_source_blocks_include_outer(tmp_path):
    from types import SimpleNamespace

    from qda_quant.steps._rotate_dsv4 import rotate_dsv4_source_blocks

    d, bs, hc_mult, n_aux = 32, 16, 4, 3
    rot = build_block_rotation(d, block_size=bs, seed=11)
    torch.manual_seed(2)
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v4", "hidden_size": d, "hc_mult": hc_mult})
    )
    tensors = {
        "embed.weight": torch.randn(16, d, dtype=torch.bfloat16),
        "head.weight": torch.randn(16, d, dtype=torch.bfloat16),
        "norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "hc_head_fn": torch.randn(2, hc_mult * d, dtype=torch.bfloat16),
        "mtp.0.attn_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.0.main_norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
        "mtp.0.main_proj.weight": torch.randn(d, n_aux * d, dtype=torch.bfloat16),
        "mtp.0.norm.weight": torch.rand(d, dtype=torch.bfloat16) + 0.5,
    }
    save_file(tensors, str(src / "model.safetensors"))

    cfg = SimpleNamespace(hc_mult=hc_mult, dspark_target_layer_ids=[0, 1, 2])
    changed, record = rotate_dsv4_source_blocks(src, cfg, rot, dtype=torch.bfloat16, include_outer=True)
    assert "embed.weight" in changed
    assert "head.weight" in changed
    assert torch.equal(changed["norm.weight"], torch.ones(d, dtype=torch.bfloat16))
    assert "hc_head_fn" in changed
    assert "mtp.0.final_correction.blocks" in changed
    assert "mtp.0.context_correction.blocks" in changed
    assert record["final_correction"] == ["mtp.0.final_correction.blocks"]
def test_is_dsv4_streaming_rotate_accepts_default_rotate():
    from types import SimpleNamespace

    from qda_quant.engine.disk import is_dsv4_streaming_rotate
    from qda_quant.steps.rotate import Rotate

    def _plan(adapter: str, rot: Rotate, segments_kinds=("model", "layers")):
        segs = []
        for k in segments_kinds:
            segs.append((k, [rot] if k == "model" else [SimpleNamespace(name="gptq")]))
        return SimpleNamespace(graph=SimpleNamespace(adapter=adapter), segments=segs)

    # Default `rotate: {}` has residual=True, value_heads=True; DeepSeek-V4 skips R2, so disk streaming accepts it.
    default_rot = Rotate()
    assert default_rot.residual is True and default_rot.value_heads is True
    assert is_dsv4_streaming_rotate(_plan("deepseek_v4", default_rot)) is default_rot

    # Explicit value_heads=False also accepted.
    r1_only = Rotate(value_heads=False, block_size=128)
    assert is_dsv4_streaming_rotate(_plan("deepseek_v4", r1_only)) is r1_only

    # residual=False cannot run streaming R1.
    no_res = Rotate(residual=False, value_heads=True)
    assert is_dsv4_streaming_rotate(_plan("deepseek_v4", no_res)) is None

    # Non-deepseek_v4 adapters and non-[model, layers] segment orders remain refused.
    assert is_dsv4_streaming_rotate(_plan("qwen3", default_rot)) is None
    assert is_dsv4_streaming_rotate(_plan("deepseek_v4", default_rot, ("layers", "model"))) is None
