"""Layer-streaming PyTorch forward engine for large checkpoints (native FP8/FP4 or packed W4A8-INT8).

Used by:
- ``qda-kl ref --backend torch``: teacher-forces prompts in PyTorch on cards where vLLM cannot run the
  architecture (e.g. DeepSeek-V4 on A100 SM80 whose vLLM mHC kernel requires DeepGEMM SM90+).
- ``FakeQuantScorer``: scores large packed checkpoints (e.g. DeepSeek-V4 W4A8-INT8, ~530 GiB unpacked)
  without materializing the entire dequantized model in host RAM or GPU VRAM.
"""

from __future__ import annotations

import contextlib
import copy
import gc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from qda_quant.engine.disk import _Reader, _drop, _loaded
from qda_quant.engine.packed import Packed, is_packed
from qda_quant.engine.runner import recorders, to_device, tree
from qda_quant.solve.quant import ACT_CUTS


def _dequant_packed_stem(packed: Packed, stem: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Dequantize one compressed-tensors packed module `stem` on `device` (GPU-accelerated unpack)."""
    from qda_quant.solve.packing import unpack

    f = packed.format_of(stem)
    s = packed.tensor(f"{stem}.weight_scale").to(device)
    if f.weight_type == "fp8" or (f.weight_type == "int" and f.weight_bits == 8 and f"{stem}.weight" in packed.where):
        q_d = packed.tensor(f"{stem}.weight").to(device)
        return (q_d.float() * s.float()).to(dtype)
    if f.weight_type == "e2m1":
        from qda_quant.solve import nvfp4

        q, _ = packed.codes(stem)
        step = s.float() / packed.global_scale(stem).to(device).float()
        return nvfp4.dequant(q.to(device), step).to(dtype)

    # Unpack int4/int8 codes directly on `device` (10x faster than CPU unpack on 256-expert MoE layers).
    raw_packed = packed.tensor(f"{stem}.weight_packed").to(device)
    shape = torch.Size(packed.tensor(f"{stem}.weight_shape").tolist())
    q_f = unpack(raw_packed, f.weight_bits, shape, packed_dim=1).float()
    if f"{stem}.weight_zero_point" in packed.where:
        z_raw = packed.tensor(f"{stem}.weight_zero_point").to(device)
        z = unpack(z_raw, f.weight_bits, s.shape, packed_dim=0).float()
        g = q_f.shape[1] // z.shape[1]
        q_f = q_f - z.repeat_interleave(g, dim=1)
    if s.shape[1] == 1:
        w = q_f * s.float()
    else:
        g = q_f.shape[1] // s.shape[1]
        w = q_f * s.float().repeat_interleave(g, dim=1)
    return w.to(dtype)


class _PackedReader(_Reader):
    """Like `qda_quant.engine.disk._Reader`, but also unpacks compressed-tensors `weight_packed` tensors."""

    def __init__(
        self,
        source: str,
        model: Any,
        layers: list[str],
        dtype: torch.dtype,
        preserved: tuple[str, ...] = (),
        host_tensors: tuple[str, ...] = (),
    ) -> None:
        from qda_quant.intake.source_names import SourceNames, model_rules
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

        self.src, self.dtype = Path(source), dtype
        self.host_tensors = host_tensors
        self._model_ref = model
        self.buffers = {n: b for n, b in model.named_buffers(remove_duplicate=False) if not b.is_meta}
        self.packed = Packed(self.src)
        names = SourceNames(self.src)
        self.where = names.where
        self.host_files = {self.where[k] for k in self.where if names.memory(k) in host_tensors}
        self.coded = {}

        aux_suffixes = (
            ".weight_packed",
            ".weight_scale",
            ".weight_zero_point",
            ".weight_shape",
            ".weight_global_scale",
        )
        self._packed_logical: dict[str, str] = {f"{stem}.weight": stem for stem in self.packed.stems}
        logical = [
            k
            for k in self.where
            if not k.endswith(aux_suffixes) and k not in self._packed_logical
        ] + list(self._packed_logical)

        self.mapping = cast(list[WeightConverter | WeightRenaming], model_rules(model))
        self.dtype_plan = model._get_dtype_plan(dtype)
        renamings = [m for m in self.mapping if isinstance(m, WeightRenaming)]
        converters = [m for m in self.mapping if isinstance(m, WeightConverter)]
        meta = model.state_dict()
        prefixes = sorted(((name + ".", name) for name in layers), reverse=True)
        self.keys: dict[str, list[str]] = {}
        self.int8_modules: set[str] = set()
        self.int8_bank_modules: set[str] = set()

        for key in logical:
            target, _ = rename_source_key(key, renamings, converters, model.base_model_prefix, meta)
            if target not in meta:
                continue
            owner = next((name for p, name in prefixes if target.startswith(p)), "")
            self.keys.setdefault(owner, []).append(key)
            if key in self._packed_logical:
                stem = self._packed_logical[key]
                if self.packed.format_of(stem).act == "int8_token":
                    if target.endswith(".weight"):
                        self.int8_modules.add(target[: -len(".weight")])
                    elif target.endswith((".gate_up_proj", ".down_proj", ".up_proj")):
                        self.int8_bank_modules.add(target.rsplit(".", 1)[0])

    @property
    def model(self) -> Any:
        return self._model_ref

    def load(self, owner: str, device: torch.device) -> None:
        from safetensors import safe_open
        from transformers.core_model_loading import convert_and_load_state_dict_in_model
        from transformers.modeling_utils import LoadStateDictConfig
        from transformers.utils import logging as hf_logging

        keys = self.keys.get(owner, [])
        plain_keys = [k for k in keys if k not in self._packed_logical]
        files = sorted({self.where[k] for k in plain_keys})
        quiet = not hf_logging.is_progress_bar_enabled()
        with contextlib.ExitStack() as stack:
            handles = {
                f: stack.enter_context(safe_open(self.src / f, framework="pt", device="cpu"))
                for f in files
            }
            state: dict[str, Any] = {}
            for k in keys:
                if k in self._packed_logical:
                    stem = self._packed_logical[k]
                    state[k] = _dequant_packed_stem(self.packed, stem, self.dtype, device)
                else:
                    state[k] = handles[self.where[k]].get_slice(k)
            config = LoadStateDictConfig(
                device_map={"": device, **dict.fromkeys(self.host_tensors, "cpu")},
                dtype=self.dtype,
                dtype_plan=self.dtype_plan,
                weight_mapping=copy.deepcopy(self.mapping),
            )
            hf_logging.disable_progress_bar()
            try:
                info, _ = convert_and_load_state_dict_in_model(self.model, state, config)
            finally:
                if not quiet:
                    hf_logging.enable_progress_bar()
        errors = [
            *info.error_msgs,
            *map(str, info.mismatched_keys),
            *map(str, info.conversion_errors.items()),
        ]
        if errors:
            raise RuntimeError(f"{self.src}: loading {owner or 'the non-layer modules'} failed: {errors[:3]}")


def _install_layer_int8_hooks(
    layer: torch.nn.Module,
    layer_name: str,
    int8_modules: set[str],
    int8_bank_modules: set[str],
) -> tuple[list[torch.utils.hooks.RemovableHandle], list[tuple[torch.nn.Module, Any]]]:
    """Attach dynamic per-token INT8 activation fake-quant hooks to a loaded layer (dense + fused MoE)."""
    cut = ACT_CUTS["int8"]
    assert cut is not None
    qdq = cut.qdq

    def _pre_hook(_mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
        if args and isinstance(args[0], torch.Tensor):
            return (qdq(args[0]), *args[1:]), kwargs
        if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            return args, {**kwargs, "hidden_states": qdq(kwargs["hidden_states"])}
        return None

    handles: list[torch.utils.hooks.RemovableHandle] = []
    patched_banks: list[tuple[torch.nn.Module, Any]] = []

    for sub_name, mod in layer.named_modules():
        full_name = f"{layer_name}.{sub_name}" if sub_name else layer_name
        if isinstance(mod, torch.nn.Linear) and full_name in int8_modules:
            handles.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        elif full_name in int8_bank_modules and hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            orig_forward = mod.forward

            def _make_bank_forward(bank: Any):
                def _bank_forward(
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    final = torch.zeros_like(hidden_states)
                    with torch.no_grad():
                        mask = F.one_hot(top_k_index, num_classes=bank.num_experts + 1).permute(2, 1, 0)
                        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                    for expert_idx in hit:
                        e = expert_idx[0]
                        if e == bank.num_experts:
                            continue
                        top_k_pos, token_idx = torch.where(mask[e])
                        x_in = qdq(hidden_states[token_idx])
                        current = bank._apply_gate(F.linear(x_in, bank.gate_up_proj[e]))
                        current = qdq(current)
                        current = F.linear(current, bank.down_proj[e]) * top_k_weights[token_idx, top_k_pos, None]
                        final.index_add_(0, token_idx, current.to(final.dtype))
                    return final

                return _bank_forward

            mod.forward = _make_bank_forward(mod)  # type: ignore[method-assign]
            patched_banks.append((mod, orig_forward))

    return handles, patched_banks


def _restore_layer_hooks(
    handles: list[torch.utils.hooks.RemovableHandle],
    patched_banks: list[tuple[torch.nn.Module, Any]],
) -> None:
    for h in handles:
        h.remove()
    for mod, orig_forward in patched_banks:
        mod.forward = orig_forward  # type: ignore[method-assign]


def _apply_final_head(model: torch.nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Apply final hyper-connection head (if present), final norm, and lm_head to hidden states `h`."""
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise RuntimeError(f"{type(model).__name__}: cannot locate base model (.model or .transformer)")
    if hasattr(base, "hc_head") and base.hc_head is not None:
        h = base.hc_head(h)
    norm = getattr(base, "norm", None) or getattr(base, "final_layernorm", None) or getattr(base, "ln_f", None)
    if norm is not None:
        h = norm(h)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise RuntimeError(f"{type(model).__name__}: cannot locate lm_head")
    return lm_head(h)


def stream_teacher_force(
    model_path: str | Path,
    sequences: Sequence[tuple[str, list[int], int]],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda:0",
    on_logits: Callable[[str, torch.Tensor], None],
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Stream layers from disk one at a time and invoke `on_logits(seq_id, pred_logits)` for every sequence."""
    from accelerate import init_empty_weights
    from qda_quant.arch.derive import text_config
    from qda_quant.intake.loading import load_model

    src = Path(model_path)
    dev = torch.device(device)
    packed_mode = is_packed(src)

    with init_empty_weights(include_buffers=False):
        model = load_model(src, weights=False, dtype=dtype).eval()

    cfg = text_config(model)
    vocab = int(cfg.vocab_size)
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    layers_attr = "layers" if hasattr(base, "layers") else "h"
    base_name = "model" if hasattr(model, "model") else "transformer"
    num_layers = len(getattr(base, layers_attr))
    layer_names = [f"{base_name}.{layers_attr}.{i}" for i in range(num_layers)]

    if packed_mode:
        reader: _Reader = _PackedReader(src.as_posix(), model, layer_names, dtype)
    else:
        reader = _Reader(src.as_posix(), model, layer_names, dtype)
    _drop(model)

    class _LayerStub:
        def __init__(self, module: str) -> None:
            self.module = module

    class _GraphStub:
        def __init__(self, names: list[str]) -> None:
            self.layers = [_LayerStub(n) for n in names]
            self.adapter = getattr(cfg, "model_type", "")

    graph_stub = _GraphStub(layer_names)

    if log:
        log(f"torch-stream: loading outer modules from {src} onto {dev} ({len(sequences)} sequences)")
    reader.load("", dev)
    model.tie_weights()
    with recorders(model, cast(Any, graph_stub), {}):
        reader.restore(model, "", dev)
        _loaded(model, "the non-layer modules")

    seq_states: list[tuple[str, torch.Tensor, list[tuple[tuple, dict]], int, int]] = []
    sink: dict[Any, Any] = {}
    with recorders(model, cast(Any, graph_stub), sink), torch.inference_mode():
        for seq_id, toks, start in sequences:
            if len(toks) < 2 or start >= len(toks):
                continue
            sink.clear()
            input_ids = torch.tensor([toks[:-1]], dtype=torch.long, device=dev)
            with contextlib.suppress(Exception):
                model(input_ids=input_ids, use_cache=False)
            if "h" not in sink:
                raise RuntimeError(f"torch-stream: failed to capture layer-0 input for {seq_id}")
            h_cpu = sink["h"].detach().to("cpu")
            calls_cpu = [tree(sink[i], lambda t: t.detach().to("cpu")) for i in range(num_layers)]
            seq_states.append((seq_id, h_cpu, calls_cpu, max(1, start), len(toks)))

    with recorders(model, cast(Any, graph_stub), {}):
        _drop(model)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    int8_mods = getattr(reader, "int8_modules", set())
    int8_banks = getattr(reader, "int8_bank_modules", set())

    with torch.inference_mode():
        for i, lname in enumerate(layer_names):
            layer = model.get_submodule(lname)
            reader.load(lname, dev)
            reader.restore(layer, lname, dev)
            _loaded(layer, lname)
            handles, patched = (
                _install_layer_int8_hooks(layer, lname, int8_mods, int8_banks)
                if packed_mode and (int8_mods or int8_banks)
                else ([], [])
            )
            try:
                for idx in range(len(seq_states)):
                    seq_id, h_cpu, calls_cpu, start, n_tok = seq_states[idx]
                    rest_cpu, kw_cpu = calls_cpu[i]
                    h_gpu = h_cpu.to(dev)
                    rest_gpu = to_device(rest_cpu, dev)
                    kw_gpu = to_device(kw_cpu, dev)
                    out = layer(h_gpu, *rest_gpu, **kw_gpu)
                    if isinstance(out, tuple):
                        out = out[0]
                    seq_states[idx] = (seq_id, out.detach().to("cpu"), calls_cpu, start, n_tok)
                    calls_cpu[i] = ((), {})
                    del h_gpu, rest_gpu, kw_gpu, out
            finally:
                _restore_layer_hooks(handles, patched)
                _drop(layer)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            if log and ((i + 1) % 5 == 0 or i == num_layers - 1):
                log(f"torch-stream: layer {i + 1}/{num_layers} done")

    if log:
        log("torch-stream: computing final logits...")
    reader.load("", dev)
    model.tie_weights()
    with recorders(model, cast(Any, graph_stub), {}):
        reader.restore(model, "", dev)
        _loaded(model, "the non-layer modules")

    with torch.inference_mode():
        for seq_id, h_cpu, _, start, n_tok in seq_states:
            h_slice = h_cpu[:, start - 1 : n_tok - 1].to(dev)
            pred_logits = _apply_final_head(model, h_slice)[0]
            on_logits(seq_id, pred_logits)
            del h_slice, pred_logits
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    with recorders(model, cast(Any, graph_stub), {}):
        _drop(model)
    del seq_states
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {"vocab": vocab, "dtype": str(dtype).removeprefix("torch."), "packed": packed_mode}
