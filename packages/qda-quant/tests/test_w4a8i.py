"""End-to-end tests for W4A8-INT8 (`w4a8i`: symmetric per-channel INT4 + dynamic per-token INT8)."""

from __future__ import annotations

import json

import pytest
import torch
from qda_quant import Format, Recipe, Refused, Target
from qda_quant.engine.build import build
from qda_quant.engine.execute import bank_cut
from qda_quant.engine.packed import Packed, is_packed
from qda_quant.engine.planning import compile_plan
from qda_quant.output.ct_config import ct_quantization_config


def test_w4a8i_format_parsing_and_target_plans():
    fmt = Format.parse("w4a8i")
    assert fmt == Format.parse("w4a8i-sym-pc") == Format.parse("w4a8i-sym")
    assert fmt.weight_bits == 4
    assert fmt.group_size == -1
    assert fmt.symmetric is True
    assert fmt.act == "int8_token"
    assert fmt.name == "w4a8i-sym-pc"
    assert Format.parse(fmt.name) == fmt

    for bad in ("w4a8i-asym", "w4a8i-asym-pc", "w4a8i-g128", "w4a8i-sym-g64"):
        with pytest.raises(Refused):
            Format.parse(bad)

    for tgt_name in ("sm80", "a100", "sm90"):
        tgt = Target.parse(tgt_name)
        dense_plan = tgt.plan(fmt, "dense")
        moe_plan = tgt.plan(fmt, "moe")
        assert dense_plan.act_dtype == "int8"
        assert moe_plan.act_dtype == "int8"
        assert dense_plan.zero_point is False
        assert moe_plan.zero_point is False
        assert bank_cut(moe_plan) is not None


def test_w4a8i_ct_config_shape():
    fmt = Format.parse("w4a8i")
    qc = ct_quantization_config(fmt, ignore=["lm_head"], static=False)
    assert qc["quant_method"] == "compressed-tensors"
    assert qc["format"] == "pack-quantized"
    g0 = qc["config_groups"]["group_0"]
    assert g0["weights"]["num_bits"] == 4
    assert g0["weights"]["type"] == "int"
    assert g0["weights"]["symmetric"] is True
    assert g0["weights"]["strategy"] == "channel"
    assert g0["weights"]["group_size"] is None
    assert g0["input_activations"]["num_bits"] == 8
    assert g0["input_activations"]["type"] == "int"
    assert g0["input_activations"]["symmetric"] is True
    assert g0["input_activations"]["strategy"] == "token"
    assert g0["input_activations"]["dynamic"] is True


def test_w4a8i_build_export_and_reload(tmp_path):
    """Build a tiny Llama-like model in w4a8i on sm80 (A100), export compressed-tensors, and reload via PackedModel."""
    from transformers import LlamaConfig, LlamaForCausalLM

    src = tmp_path / "src"
    out = tmp_path / "out"
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(src)

    from qda_quant.calib.sources import FileSource
    from qda_quant.steps.rtn import RTN

    calib_file = tmp_path / "calib.jsonl"
    calib_file.write_text('{"text": "hello world"}\n')
    recipe = Recipe(steps=[RTN()], calib=FileSource(path=str(calib_file), samples=1, seqlen=8))
    fmt = Format.parse("w4a8i")
    target = Target.parse("sm80")
    plan = compile_plan(str(src), recipe, fmt, target, [torch.device("cpu")])
    assert plan.fmt == fmt

    build(str(src), recipe, format=fmt, target=target, out_dir=out, devices=[torch.device("cpu")])

    assert is_packed(out)
    cfg_json = json.loads((out / "config.json").read_text())
    qc = cfg_json["quantization_config"]
    assert qc["quant_method"] == "compressed-tensors"
    assert qc["format"] == "pack-quantized"
    assert qc["config_groups"]["group_0"]["input_activations"]["type"] == "int"
    assert qc["config_groups"]["group_0"]["weights"]["strategy"] == "channel"

    pm = Packed(out)
    assert pm.fmt == fmt
    assert len(pm.stems) > 0
    q, z = pm.codes(pm.stems[0])
    assert z is None
    assert q.min().item() >= -8 and q.max().item() <= 7


def test_w8a8i_ct_config_and_mixed_w4a8i_w8a8i_config():
    w4 = Format.parse("w4a8i")
    w8 = Format.parse("w8a8i")

    qc_w8 = ct_quantization_config(w8, ignore=["lm_head"], static=False)
    assert qc_w8["format"] == "int-quantized"
    g0 = qc_w8["config_groups"]["group_0"]
    assert g0["format"] == "int-quantized"
    assert g0["weights"]["num_bits"] == 8
    assert g0["weights"]["type"] == "int"
    assert g0["weights"]["symmetric"] is True
    assert g0["weights"]["strategy"] == "channel"
    assert g0["input_activations"]["type"] == "int"
    assert g0["input_activations"]["num_bits"] == 8

    qc_mix = ct_quantization_config(
        w4,
        ignore=["lm_head"],
        static=False,
        overrides=[(["model.layers.0.self_attn.o_proj"], w8)],
    )
    assert qc_mix["format"] == "mixed-precision"
    assert qc_mix["config_groups"]["group_0"]["format"] == "pack-quantized"
    assert qc_mix["config_groups"]["group_0"]["weights"]["num_bits"] == 4
    assert qc_mix["config_groups"]["group_1"]["format"] == "int-quantized"
    assert qc_mix["config_groups"]["group_1"]["weights"]["num_bits"] == 8
    assert qc_mix["config_groups"]["group_1"]["input_activations"]["type"] == "int"


def test_w8a8i_build_export_and_reload(tmp_path):
    """Build a tiny Llama-like model in w8a8i on sm80, export int-quantized, and reload via Packed."""
    from transformers import LlamaConfig, LlamaForCausalLM

    src = tmp_path / "src"
    out = tmp_path / "out"
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(src)

    from qda_quant.calib.sources import FileSource
    from qda_quant.engine.packed import load_float
    from qda_quant.steps.rtn import RTN

    calib_file = tmp_path / "calib.jsonl"
    calib_file.write_text('{"text": "hello world"}\n')
    recipe = Recipe(steps=[RTN()], calib=FileSource(path=str(calib_file), samples=1, seqlen=8))
    fmt = Format.parse("w8a8i")
    target = Target.parse("sm80")

    build(str(src), recipe, format=fmt, target=target, out_dir=out, devices=[torch.device("cpu")])

    assert is_packed(out)
    cfg_json = json.loads((out / "config.json").read_text())
    qc = cfg_json["quantization_config"]
    assert qc["format"] == "int-quantized"
    assert qc["config_groups"]["group_0"]["format"] == "int-quantized"
    assert qc["config_groups"]["group_0"]["weights"]["num_bits"] == 8

    pm = Packed(out)
    assert pm.fmt == fmt
    assert len(pm.stems) == 7  # q,k,v,o + gate,up,down
    stem = pm.stems[0]
    assert f"{stem}.weight" in pm.where
    assert f"{stem}.weight_scale" in pm.where
    assert f"{stem}.weight_packed" not in pm.where
    assert f"{stem}.weight_shape" not in pm.where
    w = pm.tensor(f"{stem}.weight")
    s = pm.tensor(f"{stem}.weight_scale")
    assert w.dtype == torch.int8
    assert s.dtype == torch.bfloat16
    assert s.shape == (w.shape[0], 1)

    q, z = pm.codes(stem)
    assert z is None
    assert q.dtype == torch.int8
    assert q.min().item() >= -128 and q.max().item() <= 127

    reloaded = load_float(pm, torch.device("cpu"))
    assert reloaded is not None


def test_w4a8i_plus_w8a8i_mixed_precision_export_and_reload(tmp_path):
    """Build a mixed w4a8i body + w8a8i override model on sm80, verify mixed-precision export and reload."""
    from transformers import LlamaConfig, LlamaForCausalLM

    src = tmp_path / "src"
    out = tmp_path / "out"
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(src)

    from qda_quant.calib.sources import FileSource
    from qda_quant.engine.packed import load_float
    from qda_quant.steps.rtn import RTN

    calib_file = tmp_path / "calib.jsonl"
    calib_file.write_text('{"text": "hello world"}\n')
    recipe = Recipe(steps=[RTN()], calib=FileSource(path=str(calib_file), samples=1, seqlen=8))
    w4 = Format.parse("w4a8i")
    w8 = Format.parse("w8a8i")
    target = Target.parse("sm80")

    build(
        str(src),
        recipe,
        format=w4,
        format_overrides=[("re:model\\.layers\\.0\\.self_attn\\..*", "w8a8i")],
        target=target,
        out_dir=out,
        devices=[torch.device("cpu")],
    )

    assert is_packed(out)
    cfg_json = json.loads((out / "config.json").read_text())
    qc = cfg_json["quantization_config"]
    assert qc["format"] == "mixed-precision"
    assert qc["config_groups"]["group_0"]["format"] == "pack-quantized"
    assert qc["config_groups"]["group_0"]["weights"]["num_bits"] == 4
    assert qc["config_groups"]["group_1"]["format"] == "int-quantized"
    assert qc["config_groups"]["group_1"]["weights"]["num_bits"] == 8

    pm = Packed(out)
    assert pm.fmt == w4
    w8_stems = [s for s in pm.stems if pm.format_of(s) == w8]
    w4_stems = [s for s in pm.stems if pm.format_of(s) == w4]
    assert len(w8_stems) == 4  # layer 0 q/k/v/o
    assert len(w4_stems) == 10  # layer 0 mlp (3) + layer 1 attn (4) + mlp (3)

    for s in w8_stems:
        assert f"{s}.weight" in pm.where
        assert f"{s}.weight_scale" in pm.where
        assert f"{s}.weight_packed" not in pm.where
        assert pm.tensor(f"{s}.weight").dtype == torch.int8
        assert pm.tensor(f"{s}.weight_scale").dtype == torch.bfloat16

    for s in w4_stems:
        assert f"{s}.weight_packed" in pm.where
        assert f"{s}.weight_scale" in pm.where
        q, z = pm.codes(s)
        assert z is None
        assert q.min().item() >= -8 and q.max().item() <= 7

    reloaded = load_float(pm, torch.device("cpu"))
    assert reloaded is not None


def test_w8a8i_moe_target_plans():
    fmt = Format.parse("w8a8i")
    for tgt_name in ("sm80", "a100", "sm89", "sm90"):
        tgt = Target.parse(tgt_name)
        dense_plan = tgt.plan(fmt, "dense")
        moe_plan = tgt.plan(fmt, "moe")
        assert dense_plan.act_dtype == "int8"
        assert moe_plan.act_dtype == "int8"
        assert moe_plan.kernel == "W8A8Int8Experts"
        assert moe_plan.zero_point is False
        assert "static" in dense_plan.act_order
        assert "static" in moe_plan.act_order
        assert bank_cut(moe_plan) is not None


def test_w8a8i_moe_build_export_and_reload(tmp_path):
    """Build a tiny Qwen3-MoE model in w8a8i, export int-quantized, and reload via Packed."""
    from qda_quant.calib.sources import FileSource
    from qda_quant.engine.packed import load_float
    from qda_quant.steps.rtn import RTN

    from .engine_util import save_tiny_tokenizer, tiny_qwen3_moe

    src = tmp_path / "src_moe"
    out = tmp_path / "out_moe_w8a8i"
    tiny_qwen3_moe(layers=1, hidden=64, inter=32).save_pretrained(src)
    save_tiny_tokenizer(src)

    calib_file = tmp_path / "calib.jsonl"
    calib_file.write_text('{"text": "hello world"}\n')
    recipe = Recipe(steps=[RTN()], calib=FileSource(path=str(calib_file), samples=1, seqlen=8))
    fmt = Format.parse("w8a8i")
    target = Target.parse("sm80")

    build(str(src), recipe, format=fmt, target=target, out_dir=out, devices=[torch.device("cpu")])

    assert is_packed(out)
    cfg_json = json.loads((out / "config.json").read_text())
    qc = cfg_json["quantization_config"]
    assert qc["format"] == "int-quantized"

    pm = Packed(out)
    assert pm.fmt == fmt
    expert_stems = [s for s in pm.stems if ".experts." in s]
    assert len(expert_stems) == 24  # 8 experts * (gate, up, down)
    for s in expert_stems:
        assert f"{s}.weight" in pm.where
        assert f"{s}.weight_scale" in pm.where
        assert f"{s}.weight_packed" not in pm.where
        assert pm.tensor(f"{s}.weight").dtype == torch.int8
        assert pm.tensor(f"{s}.weight_scale").dtype == torch.bfloat16

    reloaded = load_float(pm, torch.device("cpu"))
    assert reloaded is not None

