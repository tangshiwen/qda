"""MTP / DSpark source-only weight quantization helpers for `qda-quant` compressed-tensors export.

DeepSeek-V4 checkpoints carry ``mtp.{0,1,2}.*`` layers (used by vLLM / SGLang speculative decoding / DSpark)
that `DeepseekV4ForCausalLM` does not instantiate in the main model graph. Without explicit MTP quantization,
`Writer.finish()` decodes those native FP4/FP8 tensors to BF16 (~39.7 GB for DeepSeek-V4-Flash).

This module quantizes MTP 2-D weights on export (preserving R1 rotation and synthesized ``*.correction.blocks``):
- Routed experts (``mtp.<i >.ffn.experts.<e>.w{1,2,3}``): quantized to ``mtp_expert_format`` (default: body
  format, e.g. ``w4a8i-sym-pc``), shrinking MTP from ~39.7 GB down to ~10.5 GB.
- Other MTP linears (``attn.{wq_a,wkv,wq_b,wo_b}``, ``ffn.shared_experts.w{1,2,3}``, ``main_proj``):
  optionally quantized to ``mtp_linear_format`` (e.g. ``w8a8i-sym-pc`` or ``w4a8i-sym-pc``); ``None`` keeps
  them BF16.
- Norms, hyper-connections (``hc_*``), routers (``ffn.gate``), ``confidence_head``, ``wo_a`` (grouped linear),
  and ``*correction.blocks`` always stay float.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from ..clips import CLIPS
from ..format import Format
from ..solve.grid import DEFAULT_GRID
from ..solve.quant import Quantizer
from ..target import Target

_MTP_EXPERT_RE = re.compile(r"^mtp\.\d+\.ffn\.experts\.\d+\.(?:w[123]|gate_proj|up_proj|down_proj)$")
_MTP_LINEAR_RE = re.compile(
    r"^mtp\.\d+\.(?:attn\.(?:wq_a|wkv|wq_b|wo_b|q_a_proj|kv_proj|q_b_proj|o_b_proj)"
    r"|ffn\.shared_experts\.(?:w[123]|gate_proj|up_proj|down_proj)"
    r"|main_proj)$"
)


def classify_mtp_module(mod: str) -> str | None:
    """Return ``'expert'``, ``'linear'``, or ``None`` for a checkpoint module name under ``mtp.*``."""
    if not mod.startswith("mtp."):
        return None
    if _MTP_EXPERT_RE.match(mod):
        return "expert"
    if _MTP_LINEAR_RE.match(mod):
        return "linear"
    return None


@torch.no_grad()
def quantize_mtp_weight(
    w: torch.Tensor,
    fmt: Format,
    target: Target,
    *,
    kind: str = "moe",
    clip: str = "minmax",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Quantize one 2-D weight matrix via RTN with `clip` (`minmax` or `mse`) and return its qparams."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    q = Quantizer.of(fmt, target.plan(fmt, kind), DEFAULT_GRID)  # type: ignore[arg-type]
    wf = w.detach().to(dev, dtype=torch.float32)
    scale, zero = CLIPS[clip].choose(q, wf)
    codes = q.quantize(wf, scale, zero)
    qp: dict[str, Any] = {
        "codes": q.stored_codes(codes),
        "scale": q.stored_scale(scale),
        "format": fmt.name,
    }
    if zero is not None:
        qp["zero_point"] = q.stored_zero(zero)
    return qp


def filter_mtp_draft_ignore(
    draft_ignore: tuple[str, ...] | set[str],
    quantized_mtp: set[str],
    num_hidden_layers: int,
) -> set[str]:
    """Drop `draft_ignore` entries whose underlying `mtp.{i}.*` weights were quantized.

    `DeepSeekV4Adapter.draft_ignore()` emits vLLM runtime aliases at ``model.layers.{n+i}.*`` for each MTP
    layer so BF16 MTP weights are ignored. When MTP routed experts or linears are quantized, keeping their
    draft_ignore entries would cause vLLM to load them as BF16 instead of quantized.
    """
    if not quantized_mtp:
        return set(draft_ignore)
    q_experts_layers: set[int] = set()
    q_suffixes_by_layer: dict[int, set[str]] = {}
    for mod in quantized_mtp:
        m = re.match(r"^mtp\.(\d+)\.(.+)$", mod)
        if not m:
            continue
        idx, rest = int(m.group(1)), m.group(2)
        if ".experts." in rest:
            q_experts_layers.add(idx)
        else:
            q_suffixes_by_layer.setdefault(idx, set()).add(rest)

    kept: set[str] = set()
    for entry in draft_ignore:
        # Expert regex: re:model\.layers\.{first + i}\.ffn\.experts\.\d+\.w[123]
        me = re.match(r"^re:model\\\.layers\\\.(\d+)\\\.ffn\\\.experts\\\.", entry)
        if me and (int(me.group(1)) - num_hidden_layers) in q_experts_layers:
            continue
        # Linear alias: model.layers.{first + i}.{suffix}
        ml = re.match(r"^model\.layers\.(\d+)\.(.+)$", entry)
        if ml:
            idx = int(ml.group(1)) - num_hidden_layers
            suf = ml.group(2)
            q_sufs = q_suffixes_by_layer.get(idx, set())
            if suf in q_sufs:
                continue
            if suf == "attn.fused_wqa_wkv" and {"attn.wq_a", "attn.wkv"} <= q_sufs:
                continue
            if suf == "ffn.shared_experts.gate_up_proj" and {
                "ffn.shared_experts.w1",
                "ffn.shared_experts.w3",
            } <= q_sufs:
                continue
            if suf == "ffn.shared_experts.down_proj" and "ffn.shared_experts.w2" in q_sufs:
                continue
        kept.add(entry)
    return kept


def mtp_override_targets(
    quantized_by_fmt: dict[str, tuple[Format, set[str]]],
    body_fmt: Format,
    num_hidden_layers: int,
) -> list[tuple[list[str], Format]]:
    """Build extra `config_groups` override entries for MTP modules quantized in a non-body format (e.g. W8A8)."""
    out: list[tuple[list[str], Format]] = []
    for fmt_name, (fmt, mods) in sorted(quantized_by_fmt.items()):
        if fmt_name == body_fmt.name or not mods:
            continue
        targets: set[str] = set()
        has_experts = any(".experts." in m for m in mods)
        if has_experts:
            targets.add(r"re:.*mtp\.\d+\.ffn\.experts\..*$")
            # vLLM MTP draft runtime names
            mtp_layers = sorted({int(m.split(".")[1]) for m in mods if ".experts." in m})
            for i in mtp_layers:
                targets.add(rf"re:model\.layers\.{num_hidden_layers + i}\.ffn\.experts\.\d+\.w[123]$")
        for m in sorted(mods):
            if ".experts." in m:
                continue
            targets.add(m)
            # Also add vLLM runtime alias for MTP draft
            mm = re.match(r"^mtp\.(\d+)\.(.+)$", m)
            if mm:
                idx, rest = int(mm.group(1)), mm.group(2)
                layer_prefix = f"model.layers.{num_hidden_layers + idx}"
                targets.add(f"{layer_prefix}.{rest}")
                if rest in ("attn.wq_a", "attn.wkv"):
                    targets.add(f"{layer_prefix}.attn.fused_wqa_wkv")
                elif rest in ("ffn.shared_experts.w1", "ffn.shared_experts.w3"):
                    targets.add(f"{layer_prefix}.ffn.shared_experts.gate_up_proj")
                elif rest == "ffn.shared_experts.w2":
                    targets.add(f"{layer_prefix}.ffn.shared_experts.down_proj")
        out.append((sorted(targets), fmt))
    return out
