"""DeepSeek-V4 / DeepSeek-V4-Flash (DSpark) block-diagonal R1 Hadamard rotation.

Ported from ``kunlun_compressor.rotation.architectures.dsv4_pro`` so QDA's ``rotate`` step can rotate
DeepSeek-V4 / DeepSeek-V4-Flash models end-to-end:

* In-memory main model (HF naming):
  - ``model.embed_tokens.weight`` (output side / right-apply ``Q.T``)
  - ``model.norm.weight`` folded into ``lm_head.weight`` then set to 1; ``lm_head.weight`` gets ``@ Q.T``
  - ``model.hc_head.hc_fn`` (``hc_apply`` with ``hc_mult``)
  - Per decoder layer ``model.layers.{k}``:
    - ``input_layernorm.weight`` folded into all attention readers (``q_a_proj``, ``kv_proj``,
      ``compressor.kv_proj``, ``compressor.gate_proj``, ``compressor.indexer.kv_proj``,
      ``compressor.indexer.gate_proj``, ``compressor.indexer.scorer.weights_proj``) + ``@ Q.T``
    - ``post_attention_layernorm.weight`` folded into all FFN readers (``gate``, ``shared_experts.gate_proj``,
      ``shared_experts.up_proj``, ``experts.gate_up_proj``) + ``@ Q.T``
    - Output writers (``o_b_proj``, ``shared_experts.down_proj``, ``experts.down_proj``) left-multiplied by ``Q``
    - Hyper-connection parameters ``attn_hc.fn`` / ``ffn_hc.fn`` rotated via ``hc_apply``
* Unloaded source blocks (native naming under ``mtp.*``, plus optional vision ``aligner.w2`` / ``image_*``):
  - Decodes encoded source weights (e.g. FP8 block / FP4 block) into bf16 before rotation
  - Applies the exact ``dsv4_pro`` rules to every ``mtp.{k}`` block:
    - ``attn_norm`` / ``ffn_norm`` + all input/output linears + ``hc_*_fn``
    - ``e_proj`` / ``h_proj`` (two-sided with ``enorm`` / ``hnorm``)
    - ``main_proj`` (DSpark n-way split with ``n_aux = len(dspark_target_layer_ids)``)
    - ``confidence_head.proj`` (leading ``d`` columns rotated on input side)
    - Synthesizes per-block ``mtp.{k}.final_correction.blocks`` (``Q @ diag(gamma_mtp / gamma_main) @ Q.T``)
      and per-draft-layer ``mtp.{k}.context_correction.blocks`` (``Q @ diag(gamma_main_norm / gamma_attn_norm) @ Q.T``)
  - Emits all rotated/synthesized tensors into ``run.tensors`` so ``Writer.add_source_tensors`` writes them
    directly into the exported checkpoint (retiring any old source scales for decoded weights).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open
from torch import nn

from ..arch import ModelGraph
from ..arch.derive import text_config
from ..intake.probe import _headers, _weight_map
from ..intake.source import codec_for
from ..step import Refused

__all__ = [
    "BlockRotation",
    "apply_dsv4_r1",
    "build_block_rotation",
    "build_correction_blocks",
    "rotate_dsv4_layer",
    "rotate_dsv4_outer",
    "rotate_dsv4_source_blocks",
]

_DEFAULT_BLOCK_SIZE = 128


def _sylvester_hadamard(n: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"block_size must be a power of two, got {n}")
    h = torch.tensor([[1.0]], dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h


@dataclass
class BlockRotation:
    """Block-diagonal randomized Hadamard ``Q = block_diag(H_0, ..., H_{n-1})``."""

    blocks: torch.Tensor  # [n_blocks, bs, bs], fp32
    dim: int
    block_size: int

    @property
    def n_blocks(self) -> int:
        return self.blocks.shape[0]

    def _on(self, device: torch.device) -> torch.Tensor:
        return self.blocks.to(device) if self.blocks.device != device else self.blocks

    def right_apply(self, w: torch.Tensor) -> torch.Tensor:
        """Return ``W @ Q.T`` along the last axis (``(..., d)``)."""
        orig = w.dtype
        wf = w.to(torch.float32).view(*w.shape[:-1], self.n_blocks, self.block_size)
        b = self._on(wf.device)
        out = torch.einsum("...nb,ntb->...nt", wf, b)
        return out.reshape(*w.shape).to(orig)

    def left_apply(self, w: torch.Tensor) -> torch.Tensor:
        """Return ``Q @ W`` along axis 0 (``(d, ...)``)."""
        orig = w.dtype
        tail = w.shape[1:]
        wf = w.to(torch.float32).view(self.n_blocks, self.block_size, -1)
        b = self._on(wf.device)
        out = torch.einsum("nab,nbc->nac", b, wf)
        return out.reshape(self.dim, *tail).to(orig)

    def hc_apply(self, hc_fn: torch.Tensor, hc_mult: int) -> torch.Tensor:
        """Rotate ``hc_fn`` of shape ``[mix, hc_mult * d]`` by applying ``Q.T`` to each ``d``-slice."""
        mix, total = hc_fn.shape
        d = total // hc_mult
        if d * hc_mult != total or d != self.dim:
            raise ValueError(f"hc_fn shape {(mix, total)} incompatible with hc_mult={hc_mult}, dim={self.dim}")
        view = hc_fn.view(mix, hc_mult, d)
        return self.right_apply(view).reshape(mix, total).to(hc_fn.dtype)


def build_block_rotation(
    dim: int,
    *,
    block_size: int = _DEFAULT_BLOCK_SIZE,
    seed: int = 42,
    random_signs: bool = True,
) -> BlockRotation:
    """Build a block-diagonal randomized Hadamard rotation matching ``kunlun_compressor``."""
    if dim % block_size != 0:
        raise Refused(f"rotate (deepseek_v4): hidden_size={dim} is not divisible by block_size={block_size}")
    n_blocks = dim // block_size
    h = _sylvester_hadamard(block_size, dtype=torch.float32) / (block_size**0.5)
    if random_signs:
        g = torch.Generator().manual_seed(seed)
        signs = (torch.randint(0, 2, (n_blocks, block_size), generator=g, dtype=torch.int8) * 2 - 1).float()
    else:
        signs = torch.ones(n_blocks, block_size, dtype=torch.float32)
    blocks = (h.unsqueeze(0) * signs.unsqueeze(1)).contiguous()
    return BlockRotation(blocks=blocks, dim=dim, block_size=block_size)


def _absorb_input(w: torch.Tensor, rot: BlockRotation, gamma: torch.Tensor | None) -> torch.Tensor:
    wf = w.to(torch.float32)
    if gamma is not None:
        wf = wf * gamma.to(wf.device, torch.float32).view(*([1] * (wf.dim() - 1)), -1)
    return rot.right_apply(wf).to(w.dtype)


def _absorb_output(w: torch.Tensor, rot: BlockRotation) -> torch.Tensor:
    if w.dim() == 2:
        return rot.left_apply(w.to(torch.float32)).to(w.dtype)
    if w.dim() == 3:
        # Stacked MoE down_proj: [E, d, inter] -> left_apply on axis 1
        wf = w.to(torch.float32).transpose(0, 1).contiguous()
        return rot.left_apply(wf).transpose(0, 1).contiguous().to(w.dtype)
    raise ValueError(f"unsupported output weight rank {w.dim()} for shape {tuple(w.shape)}")


def _absorb_two_sided(w: torch.Tensor, rot: BlockRotation, gamma: torch.Tensor | None) -> torch.Tensor:
    wf = w.to(torch.float32)
    if gamma is not None:
        wf = wf * gamma.to(wf.device, torch.float32).view(1, -1)
    wf = rot.right_apply(wf)
    wf = rot.left_apply(wf)
    return wf.to(w.dtype)


def _absorb_nway_split(w: torch.Tensor, rot: BlockRotation, n: int) -> torch.Tensor:
    d = rot.dim
    if w.dim() != 2 or w.shape != (d, n * d):
        raise Refused(f"rotate (deepseek_v4): main_proj shape {tuple(w.shape)} != ({d}, {n * d})")
    chunks = [rot.right_apply(w[:, i * d : (i + 1) * d].to(torch.float32)) for i in range(n)]
    return rot.left_apply(torch.cat(chunks, dim=1)).to(w.dtype)


def _absorb_input_prefix(w: torch.Tensor, rot: BlockRotation) -> torch.Tensor:
    d = rot.dim
    if w.dim() != 2 or w.shape[1] < d:
        raise Refused(f"rotate (deepseek_v4): prefix weight shape {tuple(w.shape)} has fewer than {d} cols")
    wf = w.to(torch.float32)
    left = rot.right_apply(wf[:, :d])
    return torch.cat([left, wf[:, d:]], dim=1).to(w.dtype)


def build_correction_blocks(
    rot: BlockRotation,
    gamma_num: torch.Tensor,
    gamma_den: torch.Tensor | None,
) -> torch.Tensor:
    """Build block-diagonal ``Q @ diag(gamma_num / gamma_den) @ Q.T`` as ``[n_blocks, bs, bs]`` bf16."""
    g = gamma_num.to(torch.float64).cpu()
    if gamma_den is not None:
        g = g / gamma_den.to(torch.float64).cpu()
    blocks = rot.blocks.to(torch.float64).cpu()
    bs = rot.block_size
    out = torch.empty(rot.n_blocks, bs, bs, dtype=torch.float64)
    for j in range(rot.n_blocks):
        gj = g[j * bs : (j + 1) * bs]
        bj = blocks[j]
        out[j] = bj @ torch.diag(gj) @ bj.T
    return out.to(torch.bfloat16).contiguous()


# ---------------------------------------------------------------------------
# In-memory DeepSeek-V4 model rotation (HF module names)
# ---------------------------------------------------------------------------

_ATTN_READER_SUFFIXES = (
    ".self_attn.q_a_proj",
    ".self_attn.kv_proj",
    ".self_attn.compressor.kv_proj",
    ".self_attn.compressor.gate_proj",
    ".self_attn.compressor.indexer.kv_proj",
    ".self_attn.compressor.indexer.gate_proj",
    ".self_attn.compressor.indexer.scorer.weights_proj",
)

_FFN_READER_SUFFIXES = (
    ".mlp.gate",
    ".mlp.shared_experts.gate_proj",
    ".mlp.shared_experts.up_proj",
)

_OUTPUT_WRITER_SUFFIXES = (
    ".self_attn.o_b_proj",
    ".mlp.shared_experts.down_proj",
)


@torch.no_grad()
def rotate_dsv4_outer(
    model: nn.Module,
    graph: ModelGraph,
    rot: BlockRotation,
    hc_mult: int,
) -> torch.Tensor:
    """Rotate DeepSeek-V4 outer modules (embed, final_norm -> lm_head, hc_head.hc_fn) in place.

    Returns the original final norm gamma (fp32 CPU) before zeroing it to 1.
    """
    emb = cast(torch.Tensor, model.get_submodule(graph.embed).weight)
    emb.data.copy_(rot.right_apply(emb.data))

    final_norm = cast(torch.Tensor, model.get_submodule(graph.final_norm).weight)
    gamma_main = final_norm.detach().to(torch.float32).cpu().clone()
    head = cast(torch.Tensor, model.get_submodule(graph.lm_head).weight)
    head.data.copy_(_absorb_input(head.data, rot, final_norm.data))
    final_norm.data.fill_(1.0)

    # Top-level hc_head
    for name, param in model.named_parameters():
        if name.endswith("hc_head.hc_fn") and not param.is_meta:
            param.data.copy_(rot.hc_apply(param.data, hc_mult))

    return gamma_main


@torch.no_grad()
def rotate_dsv4_layer(
    layer: nn.Module,
    rot: BlockRotation,
    hc_mult: int,
) -> None:
    """Rotate one loaded DeepSeek-V4 decoder layer in place (on its current device)."""
    modules = dict(layer.named_modules())

    # 1. Attention pre-norm + readers
    attn_norm_mod = modules.get("input_layernorm")
    if attn_norm_mod is not None:
        gamma_a = cast(torch.Tensor, attn_norm_mod.weight).data.clone()
        for suf in _ATTN_READER_SUFFIXES:
            m = modules.get(suf.lstrip("."))
            if m is not None and hasattr(m, "weight") and m.weight is not None:
                w = cast(torch.Tensor, m.weight)
                w.data.copy_(_absorb_input(w.data, rot, gamma_a))
        cast(torch.Tensor, attn_norm_mod.weight).data.fill_(1.0)

    # 2. FFN pre-norm + readers (dense + fused routed experts)
    ffn_norm_mod = modules.get("post_attention_layernorm")
    if ffn_norm_mod is not None:
        gamma_f = cast(torch.Tensor, ffn_norm_mod.weight).data.clone()
        for suf in _FFN_READER_SUFFIXES:
            m = modules.get(suf.lstrip("."))
            if m is not None and hasattr(m, "weight") and m.weight is not None:
                w = cast(torch.Tensor, m.weight)
                w.data.copy_(_absorb_input(w.data, rot, gamma_f))
        experts = modules.get("mlp.experts")
        if experts is not None and hasattr(experts, "gate_up_proj"):
            gu = cast(torch.Tensor, experts.gate_up_proj)
            # Chunk over experts so we never materialize a full 16+ GiB fp32 copy on GPU at once.
            for s in range(0, gu.shape[0], 16):
                sl = gu.data[s : s + 16]
                sl.copy_(_absorb_input(sl, rot, gamma_f))
        cast(torch.Tensor, ffn_norm_mod.weight).data.fill_(1.0)

    # 3. Output writers (dense + fused routed experts)
    for suf in _OUTPUT_WRITER_SUFFIXES:
        m = modules.get(suf.lstrip("."))
        if m is not None and hasattr(m, "weight") and m.weight is not None:
            w = cast(torch.Tensor, m.weight)
            w.data.copy_(_absorb_output(w.data, rot))
    experts = modules.get("mlp.experts")
    if experts is not None and hasattr(experts, "down_proj"):
        dp = cast(torch.Tensor, experts.down_proj)
        for s in range(0, dp.shape[0], 16):
            sl = dp.data[s : s + 16]
            sl.copy_(_absorb_output(sl, rot))

    # 4. Per-layer HC parameters
    for hc_name in ("attn_hc", "ffn_hc"):
        hc_mod = modules.get(hc_name)
        if hc_mod is not None and hasattr(hc_mod, "fn"):
            fn = cast(torch.Tensor, hc_mod.fn)
            fn.data.copy_(rot.hc_apply(fn.data, hc_mult))


@torch.no_grad()
def _rotate_main_model(
    model: nn.Module,
    graph: ModelGraph,
    rot: BlockRotation,
    hc_mult: int,
) -> torch.Tensor:
    """Rotate the in-memory DeepSeek-V4 main model in place; return the original final norm gamma (fp32 CPU)."""
    gamma_main = rotate_dsv4_outer(model, graph, rot, hc_mult)
    for g in graph.layers:
        rotate_dsv4_layer(model.get_submodule(g.module), rot, hc_mult)
    return gamma_main


# ---------------------------------------------------------------------------
# Unloaded source MTP / DSpark / Vision block rotation (native checkpoint keys)
# ---------------------------------------------------------------------------

_MTP_PREFIX = r"mtp\.\d+"
_RE_MTP_ATTN_NORM = re.compile(rf"^{_MTP_PREFIX}\.attn_norm\.weight$")
_RE_MTP_FFN_NORM = re.compile(rf"^{_MTP_PREFIX}\.ffn_norm\.weight$")
_RE_MTP_NORM = re.compile(rf"^{_MTP_PREFIX}\.norm\.weight$")
_RE_MTP_ENORM = re.compile(rf"^{_MTP_PREFIX}\.enorm\.weight$")
_RE_MTP_HNORM = re.compile(rf"^{_MTP_PREFIX}\.hnorm\.weight$")
_RE_MTP_MAIN_NORM = re.compile(rf"^{_MTP_PREFIX}\.main_norm\.weight$")

_RE_MTP_ATTN_IN = (
    re.compile(rf"^{_MTP_PREFIX}\.attn\.wq_a\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.attn\.wkv\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.attn\.compressor\.wkv\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.attn\.compressor\.wgate\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.attn\.indexer\.compressor\.wkv\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.attn\.indexer\.compressor\.wgate\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.attn\.indexer\.weights_proj\.weight$"),
)

_RE_MTP_FFN_IN = (
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.gate\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.shared_experts\.w1\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.shared_experts\.w3\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.experts\.\d+\.w1\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.experts\.\d+\.w3\.weight$"),
)

_RE_MTP_OUT = (
    re.compile(rf"^{_MTP_PREFIX}\.attn\.wo_b\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.shared_experts\.w2\.weight$"),
    re.compile(rf"^{_MTP_PREFIX}\.ffn\.experts\.\d+\.w2\.weight$"),
)

_RE_MTP_E_PROJ = re.compile(rf"^{_MTP_PREFIX}\.e_proj\.weight$")
_RE_MTP_H_PROJ = re.compile(rf"^{_MTP_PREFIX}\.h_proj\.weight$")
_RE_MTP_MAIN_PROJ = re.compile(rf"^{_MTP_PREFIX}\.main_proj\.weight$")
_RE_MTP_CONF_PROJ = re.compile(rf"^{_MTP_PREFIX}\.confidence_head\.proj\.weight$")
_RE_MTP_HC_FN = re.compile(rf"^{_MTP_PREFIX}\.hc_(?:attn|ffn|head)_fn$")


def _load_logical_weight(
    src: Path,
    where: dict[str, str],
    meta: dict[str, Any],
    cfg: dict[str, Any],
    key: str,
    dtype: torch.dtype,
    handles: dict[str, Any],
) -> torch.Tensor:
    """Read a source tensor, decoding FP8/FP4 encoded weights via QDA's source codec."""
    def _get(part: str) -> torch.Tensor:
        fname = where[part]
        if fname not in handles:
            handles[fname] = safe_open(src / fname, "pt")
        return handles[fname].get_tensor(part)

    if not key.endswith(".weight"):
        return _get(key)
    codec = codec_for(cfg, meta, key)
    parts_names = tuple(p for p in codec.parts(key) if p in meta)
    if parts_names == (key,):
        return _get(key)
    parts = {p: _get(p) for p in parts_names}
    return codec.decode(parts, dtype)


@torch.no_grad()
def _rotate_mtp_source(
    source: Path,
    rot: BlockRotation,
    gamma_main: torch.Tensor,
    hc_mult: int,
    n_aux: int | None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Rotate all ``mtp.*`` tensors from ``source`` and synthesize correction blocks."""
    where = _weight_map(source)
    mtp_phys = sorted(k for k in where if k.startswith("mtp."))
    if not mtp_phys:
        return {}, {}

    meta = _headers(source, {where[k] for k in mtp_phys})
    cfg = json.loads((source / "config.json").read_text())

    # Collect logical keys under mtp.* (ignoring codec auxiliary parts like .scale)
    logical: list[str] = []
    seen_logical: set[str] = set()
    for k in mtp_phys:
        if k.endswith(".scale"):
            wkey = k.removesuffix(".scale") + ".weight"
            if wkey in where:
                continue
        if k not in seen_logical:
            seen_logical.add(k)
            logical.append(k)

    handles: dict[str, Any] = {}
    changed: dict[str, torch.Tensor] = {}
    gammas: dict[str, torch.Tensor] = {}

    # 1. Load all MTP norm gammas first
    norm_keys = [
        k
        for k in logical
        if (
            _RE_MTP_ATTN_NORM.match(k)
            or _RE_MTP_FFN_NORM.match(k)
            or _RE_MTP_NORM.match(k)
            or _RE_MTP_ENORM.match(k)
            or _RE_MTP_HNORM.match(k)
            or _RE_MTP_MAIN_NORM.match(k)
        )
    ]
    for nk in norm_keys:
        t = _load_logical_weight(source, where, meta, cfg, nk, dtype, handles)
        gammas[nk] = t.to(torch.float32)
        changed[nk] = torch.ones_like(t)

    # 2. Rotate each matched MTP weight
    n_in = n_out = n_two = n_hc = n_nway = n_prefix = 0
    for k in logical:
        if any(r.match(k) for r in _RE_MTP_ATTN_IN):
            block = k.split(".attn.", 1)[0]
            gkey = f"{block}.attn_norm.weight"
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_input(t, rot, gammas[gkey])
            n_in += 1
        elif any(r.match(k) for r in _RE_MTP_FFN_IN):
            block = k.split(".ffn.", 1)[0]
            gkey = f"{block}.ffn_norm.weight"
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_input(t, rot, gammas[gkey])
            n_in += 1
        elif any(r.match(k) for r in _RE_MTP_OUT):
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_output(t, rot)
            n_out += 1
        elif _RE_MTP_E_PROJ.match(k):
            block = k[: -len(".e_proj.weight")]
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_two_sided(t, rot, gammas[f"{block}.enorm.weight"])
            n_two += 1
        elif _RE_MTP_H_PROJ.match(k):
            block = k[: -len(".h_proj.weight")]
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_two_sided(t, rot, gammas[f"{block}.hnorm.weight"])
            n_two += 1
        elif _RE_MTP_MAIN_PROJ.match(k):
            if n_aux is None:
                raise Refused(
                    f"rotate (deepseek_v4): {k} present but config has no dspark_target_layer_ids"
                )
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_nway_split(t, rot, n_aux)
            n_nway += 1
        elif _RE_MTP_CONF_PROJ.match(k):
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = _absorb_input_prefix(t, rot)
            n_prefix += 1
        elif _RE_MTP_HC_FN.match(k):
            t = _load_logical_weight(source, where, meta, cfg, k, dtype, handles)
            changed[k] = rot.hc_apply(t, hc_mult)
            n_hc += 1

    # 3. Synthesize final_correction.blocks for each mtp.{k}.norm.weight
    final_corr_keys: list[str] = []
    for k in logical:
        if _RE_MTP_NORM.match(k):
            block = k[: -len(".norm.weight")]
            ckey = f"{block}.final_correction.blocks"
            changed[ckey] = build_correction_blocks(rot, gammas[k], gamma_main)
            final_corr_keys.append(ckey)

    # 4. Synthesize context_correction.blocks for DSpark (main_proj + main_norm)
    context_corr_keys: list[str] = []
    if n_nway > 0:
        main_norm_keys = [k for k in logical if _RE_MTP_MAIN_NORM.match(k)]
        if len(main_norm_keys) != 1:
            raise Refused(
                f"rotate (deepseek_v4): expected 1 mtp.*.main_norm.weight, found {main_norm_keys!r}"
            )
        main_norm_key = main_norm_keys[0]
        for k in logical:
            if _RE_MTP_ATTN_NORM.match(k):
                block = k[: -len(".attn_norm.weight")]
                ckey = f"{block}.context_correction.blocks"
                changed[ckey] = build_correction_blocks(rot, gammas[main_norm_key], gammas[k])
                context_corr_keys.append(ckey)

    record = {
        "block_size": rot.block_size,
        "hc_mult": hc_mult,
        "input_side": n_in,
        "output_side": n_out,
        "two_sided": n_two,
        "hc_params": n_hc,
        "nway_split": n_nway,
        "input_prefix": n_prefix,
        "norms_zeroed": len(norm_keys),
        "final_correction": final_corr_keys,
        "context_correction": context_corr_keys,
    }
    return changed, record


@torch.no_grad()
def rotate_dsv4_source_blocks(
    source: Path,
    cfg: Any,
    rot: BlockRotation,
    *,
    dtype: torch.dtype = torch.bfloat16,
    include_outer: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Rotate unloaded DeepSeek-V4 source tensors (and optionally outer embed/head/norm/hc_head) from disk.

    Used by `residency: disk` so rank 0 can emit rotated outer weights + rotated ``mtp.*`` + synthesized
    ``final_correction.blocks`` / ``context_correction.blocks`` directly to `Writer.add_source_tensors`
    without ever materializing the full 530 GiB model in host RAM.
    """
    hc_mult = int(getattr(cfg, "hc_mult", 4))
    dspark_ids = getattr(cfg, "dspark_target_layer_ids", None)
    n_aux = len(dspark_ids) if dspark_ids is not None else None

    where = _weight_map(source)
    needed_files = {where[k] for k in ("embed.weight", "head.weight", "norm.weight", "hc_head_fn") if k in where}
    meta = _headers(source, needed_files) if needed_files else {}
    src_cfg = json.loads((source / "config.json").read_text())
    handles: dict[str, Any] = {}

    if "norm.weight" not in where:
        raise Refused(f"rotate (deepseek_v4): {source} has no norm.weight")
    norm_t = _load_logical_weight(source, where, meta, src_cfg, "norm.weight", dtype, handles)
    gamma_main = norm_t.to(torch.float32).cpu().clone()

    changed: dict[str, torch.Tensor] = {}
    if include_outer:
        if "embed.weight" in where:
            emb_t = _load_logical_weight(source, where, meta, src_cfg, "embed.weight", dtype, handles)
            changed["embed.weight"] = rot.right_apply(emb_t).cpu()
        if "head.weight" in where:
            head_t = _load_logical_weight(source, where, meta, src_cfg, "head.weight", dtype, handles)
            changed["head.weight"] = _absorb_input(head_t, rot, gamma_main).cpu()
        changed["norm.weight"] = torch.ones_like(norm_t).cpu()
        if "hc_head_fn" in where:
            hc_t = _load_logical_weight(source, where, meta, src_cfg, "hc_head_fn", dtype, handles)
            changed["hc_head_fn"] = rot.hc_apply(hc_t, hc_mult).cpu()

    mtp_changed, mtp_record = _rotate_mtp_source(
        source, rot, gamma_main, hc_mult=hc_mult, n_aux=n_aux, dtype=dtype
    )
    changed.update(mtp_changed)
    return changed, mtp_record


@torch.no_grad()
def apply_dsv4_r1(
    model: nn.Module,
    graph: ModelGraph,
    run: Any,
    *,
    seed: int = 42,
    block_size: int = _DEFAULT_BLOCK_SIZE,
) -> None:
    """Apply DeepSeek-V4 block-diagonal R1 rotation to both the main model and unloaded MTP source blocks."""
    cfg = text_config(model)
    d = int(cfg.hidden_size)
    hc_mult = int(getattr(cfg, "hc_mult", 4))
    dspark_ids = getattr(cfg, "dspark_target_layer_ids", None)
    n_aux = len(dspark_ids) if dspark_ids is not None else None

    rot = build_block_rotation(d, block_size=block_size, seed=seed, random_signs=True)
    gamma_main = _rotate_main_model(model, graph, rot, hc_mult)

    source = getattr(getattr(run, "plan", None), "source", None) if run is not None else None
    tensors = getattr(run, "tensors", None) if run is not None else None
    if source is not None and tensors is not None:
        src_path = Path(source)
        # Also write model.hc_head.hc_fn via run.tensors because Writer.add_model only writes embed/final_norm/lm_head
        for name, param in model.named_parameters():
            if name.endswith("hc_head.hc_fn"):
                tensors[name] = param.detach().cpu().clone()
        mtp_changed, mtp_record = _rotate_mtp_source(
            src_path,
            rot,
            gamma_main,
            hc_mult=hc_mult,
            n_aux=n_aux,
            dtype=next(model.parameters()).dtype,
        )
        tensors.update(mtp_changed)
        if run is not None and mtp_record:
            run.info.setdefault("dsv4_rotation", {}).update(mtp_record)
