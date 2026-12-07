"""PyTorch fake-quant KL scorer for checkpoints without a native serving kernel on the local card.

Primarily built for W4A8-INT8 (`w4a8i`: symmetric per-channel INT4 weights + dynamic per-token symmetric
INT8 activations) on A100, where stock vLLM has no native W4A8-INT8 MoE CUDA kernel. It loads the
compressed-tensors checkpoint with `qda_quant.engine.packed.PackedModel` (unpacking INT4 weights back to
the exact quantized grid `q * scale`), attaches per-token symmetric INT8 activation cuts
(`qda_quant.solve.quant.int8_token`) on every quantized linear (dense and routed experts), runs teacher-forced
forward passes in PyTorch, and computes the exact same top-k KL (`qda_kl.topk.kl_topk`) and `Score` schema
as `TopKScorer`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from pydantic import Field
from qda_quant.engine.packed import Packed, is_packed
from qda_quant.solve.quant import ACT_CUTS
from qda_quant.step import Refused

from qda_kl.reference import model_identity, versions
from qda_kl.score import Score, sums_of
from qda_kl.scorers import KLScorer, Outcome
from qda_kl.serve import ServeSettings
from qda_kl.store import Reference
from qda_kl.tally import reading
from qda_kl.topk import CHUNK, chunks, kl_topk, log_softmax


def _install_int8_act_hooks(model: torch.nn.Module, packed: Packed) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach dynamic per-token INT8 activation fake-quant hooks to every module quantized with `int8_token`."""
    cut = ACT_CUTS["int8"]
    assert cut is not None
    qdq = cut.qdq

    def _pre_hook(_mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):  # noqa: ANN202
        if args and isinstance(args[0], torch.Tensor):
            return (qdq(args[0]), *args[1:]), kwargs
        if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            return args, {**kwargs, "hidden_states": qdq(kwargs["hidden_states"])}
        return None

    handles: list[torch.utils.hooks.RemovableHandle] = []
    for name, mod in model.named_modules():
        if not name or not isinstance(mod, torch.nn.Linear):
            continue
        if name not in packed._stems:
            continue
        fmt = packed.format_of(name)
        if fmt.act == "int8_token":
            handles.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
    return handles


def _dequant_stem(packed: Packed, stem: str, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize one packed module `stem` on CPU using its stored codes and scales."""
    f = packed.format_of(stem)
    q, z = packed.codes(stem)
    s = packed.tensor(f"{stem}.weight_scale")
    if f.weight_type == "fp8":
        w = q.float() * s.float()
    elif f.weight_type == "e2m1":
        from qda_quant.solve import nvfp4

        step = s.float() / packed.global_scale(stem).float()
        w = nvfp4.dequant(q, step)
    else:
        q_f = q.float()
        if z is not None:
            g = q_f.shape[1] // z.shape[1]
            q_f = q_f - z.float().repeat_interleave(g, dim=1)
        g = q_f.shape[1] // s.shape[1]
        w = q_f * s.float().repeat_interleave(g, dim=1)
    return w.to(dtype)


def _load_fakequant_model(
    checkpoint: str,
    *,
    dtype: torch.dtype,
    device_map: str,
    trust_remote_code: bool,
) -> tuple[torch.nn.Module, list[torch.utils.hooks.RemovableHandle], dict[str, list[str]]]:
    """Load a compressed-tensors checkpoint as a dequantized HF model + activation fake-quant hooks."""
    from transformers import AutoConfig, AutoModelForCausalLM

    ckpt = Path(checkpoint)
    if not is_packed(ckpt):
        raise Refused(f"{checkpoint}: fakequant scorer expects a local compressed-tensors checkpoint")

    packed = Packed(ckpt)
    cfg = AutoConfig.from_pretrained(checkpoint, trust_remote_code=trust_remote_code)
    # Remove quantization_config so transformers loads plain nn.Linear modules we populate from PackedModel.
    if hasattr(cfg, "quantization_config"):
        cfg.quantization_config = None
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "quantization_config"):
        cfg.text_config.quantization_config = None

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, trust_remote_code=trust_remote_code)

    # Materialize weights by unpacking compressed-tensors shards into plain tensors.
    state: dict[str, torch.Tensor] = {}
    for stem in packed.stems:
        state[f"{stem}.weight"] = _dequant_stem(packed, stem, dtype)
    for key in packed.where:
        if key.endswith(
            (".weight_packed", ".weight_scale", ".weight_zero_point", ".weight_shape", ".weight_global_scale")
        ):
            continue
        if key in state:
            continue
        t = packed.tensor(key)
        state[key] = t.to(dtype) if t.is_floating_point() else t

    model.load_state_dict(state, strict=False, assign=True)
    # Materialize any remaining non-persistent meta buffers (e.g. rotary_emb inv_freq) on CPU.
    for mod in model.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.is_meta:
                mod.register_buffer(bname, torch.empty_like(buf, device="cpu"), persistent=bname not in mod._non_persistent_buffers_set)
    # Recompute rotary embeddings if present so inv_freq has real values rather than uninitialized memory.
    for mod in model.modules():
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
            inv_freq, attention_scaling = mod.rope_init_fn(mod.config, device="cpu")
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attention_scaling
    # Tie embeddings if lm_head is tied and missing from state_dict
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    del state

    if device_map == "auto" and torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            from accelerate import dispatch_model, infer_auto_device_map

            dmap = infer_auto_device_map(model, dtype=dtype)
            model = dispatch_model(model, device_map=dmap)
        else:
            model = model.to("cuda:0")
    elif device_map != "cpu" and torch.cuda.is_available():
        model = model.to(device_map)
    else:
        model = model.to("cpu")

    model.eval()
    handles = _install_int8_act_hooks(model, packed)

    # Summarize bound fake-quant kernels for provenance
    build_json = ckpt / "build.json"
    kernels: dict[str, list[str]] = {"dense": ["FakeQuantW4A8Int8"]}
    if build_json.is_file():
        try:
            meta = json.loads(build_json.read_text())
            serve_kernels = meta.get("serve", {}).get("kernels") or {}
            if isinstance(serve_kernels, dict) and serve_kernels:
                kernels = {
                    k: ([v] if isinstance(v, str) else list(v)) for k, v in serve_kernels.items()
                }
        except (OSError, ValueError):
            pass
    return model, handles, kernels


class FakeQuantScorer(KLScorer):
    """Score teacher-forced top-k KL in PyTorch with unpacked weights + INT8 activation fake-quant.

    Attributes:
        dtype: PyTorch compute dtype (``bfloat16`` or ``float16``).
        device_map: ``auto`` (all visible CUDA cards via accelerate, or single CUDA card), ``cuda:0``, or ``cpu``.
        trust_remote_code: pass ``trust_remote_code=True`` to ``transformers``.
        stream: stream layers from disk one at a time (required for huge checkpoints like DeepSeek-V4);
            ``None`` enables streaming automatically when checkpoint has >20 safetensors shards or is ``deepseek_v4``.
    """

    name: ClassVar[str] = "fakequant"
    dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = False
    repeat: int = Field(default=1, ge=1)
    stream: bool | None = None

    def _should_stream(self, checkpoint: str) -> bool:
        if self.stream is not None:
            return self.stream
        ckpt = Path(checkpoint)
        cfg_path = ckpt / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text())
                if cfg.get("model_type") == "deepseek_v4":
                    return True
            except (OSError, ValueError):
                pass
        return len(list(ckpt.glob("*.safetensors"))) > 20

    def _score_stream(self, checkpoint: str, ref: Reference, torch_dtype: torch.dtype) -> Outcome:
        import sys

        from qda_kl.torch_stream import stream_teacher_force

        ckpt = Path(checkpoint)
        build_json = ckpt / "build.json"
        kernels: dict[str, list[str]] = {"dense": ["FakeQuantW4A8Int8"]}
        if build_json.is_file():
            try:
                meta = json.loads(build_json.read_text())
                serve_kernels = meta.get("serve", {}).get("kernels") or {}
                if isinstance(serve_kernels, dict) and serve_kernels:
                    kernels = {
                        k: ([v] if isinstance(v, str) else list(v)) for k, v in serve_kernels.items()
                    }
            except (OSError, ValueError):
                pass

        dev = self.device_map if self.device_map not in ("auto", "") else ("cuda:0" if torch.cuda.is_available() else "cpu")
        seq_map = {s.id: s for s in ref.sequences}
        seq_list = [
            (s.id, ref.tokens(s), max(1, s.start))
            for s in ref.sequences
            if len(ref.tokens(s)) >= 2 and s.n_scored > 0
        ]

        def _log(msg: str) -> None:
            print(f"qda-kl: {msg}", file=sys.stderr, flush=True)

        readings: list[Score] = []
        for _ in range(self.repeat):
            t0 = time.time()
            per_pos: dict[str, dict[str, np.ndarray]] = {}

            def _on_logits(seq_id: str, pred_logits: torch.Tensor) -> None:
                seq = seq_map[seq_id]
                toks = ref.tokens(seq)
                start = max(1, seq.start)
                end = start + seq.n_scored
                pred_logits = pred_logits[: seq.n_scored]
                targets = torch.tensor(toks[start:end], dtype=torch.long, device=pred_logits.device)
                anchor = ref.topk(seq, device=pred_logits.device)
                kl_parts: list[torch.Tensor] = []
                flip_parts: list[torch.Tensor] = []
                tgt_parts: list[torch.Tensor] = []
                for sl in chunks(pred_logits.shape[0], CHUNK):
                    lp = log_softmax(pred_logits[sl])
                    anc_sl = type(anchor)(anchor.topv[sl], anchor.topi[sl], anchor.log_rest[sl])
                    kl_parts.append(kl_topk(anc_sl, lp))
                    top1 = lp.argmax(dim=-1)
                    flip_parts.append(top1 != anchor.topi[sl, 0].long())
                    tgt_parts.append(lp.gather(1, targets[sl].unsqueeze(1)).squeeze(1))
                per_pos[seq_id] = {
                    "kl": torch.cat(kl_parts).cpu().numpy(),
                    "flip": torch.cat(flip_parts).cpu().numpy(),
                    "tgt": torch.cat(tgt_parts).cpu().numpy(),
                }

            stream_teacher_force(
                ckpt,
                seq_list,
                dtype=torch_dtype,
                device=dev,
                on_logits=_on_logits,
                log=_log,
            )

            rd = reading(ref.sequences, sums_of(per_pos))
            if rd.tokens == 0:
                raise Refused(f"{ref.path}: no answer tokens scored; a reading needs the anchor's answers")
            wall = time.time() - t0
            m = ref.manifest
            readings.append(
                Score(
                    **rd.model_dump(),
                    kernels=kernels,
                    kernels_from="fakequant",
                    vllm="fakequant-stream",
                    vllm_mismatch=None,
                    wall_s=round(wall, 2),
                    dtype=self.dtype,
                    dtype_from="scorer.fakequant",
                    allow_dtype_mismatch=True,
                    serve=ServeSettings(kernels=kernels),
                    tp=1,
                    checkpoint=model_identity(checkpoint),
                    tokenizer_sha256="",
                    tokenizer_config={},
                    reference={
                        "subset": ref.subset,
                        "path": str(ref.path),
                        "content_sha256": ref.content_sha256,
                        "k": m.k,
                        "positions": m.positions,
                        "model": m.model,
                        "tail_mass": m.tail_mass,
                    },
                    validate_max_abs_diff=0.0,
                    seconds={"load": 0.0, "score": round(wall, 1)},
                    versions=versions(),
                )
            )

        from qda_kl.score import combine

        result = combine(readings) if len(readings) > 1 else readings[0]
        return Outcome(readings, result, None)

    def run(self, checkpoint: str, reference: Path, *, subset: str | None = None) -> Outcome:
        """Load ``checkpoint`` with fake-quant hooks and score against ``reference``."""
        t_load0 = time.time()
        ref = Reference(reference, subset=subset)
        torch_dtype = getattr(torch, self.dtype, None)
        if not isinstance(torch_dtype, torch.dtype):
            raise Refused(f"scorer.fakequant.dtype {self.dtype!r}: not a torch.dtype")
        if self._should_stream(checkpoint):
            return self._score_stream(checkpoint, ref, torch_dtype)

        model, handles, kernels = _load_fakequant_model(
            checkpoint,
            dtype=torch_dtype,
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
        )
        load_s = time.time() - t_load0

        try:
            readings: list[Score] = []
            for _ in range(self.repeat):
                t0 = time.time()
                per_pos: dict[str, dict[str, np.ndarray]] = {}
                first_device = next(model.parameters()).device
                with torch.inference_mode():
                    for seq in ref.sequences:
                        toks = ref.tokens(seq)
                        if len(toks) < 2 or seq.n_scored == 0:
                            continue
                        input_ids = torch.tensor([toks[:-1]], dtype=torch.long, device=first_device)
                        out = model(input_ids=input_ids, use_cache=False)
                        logits = out.logits[0]  # [T-1, V]
                        # Positions corresponding to target tokens toks[start : start + n_scored]
                        # Target token at index p is predicted from logits[p - 1].
                        start = max(1, seq.start)
                        end = start + seq.n_scored
                        pred_logits = logits[start - 1 : end - 1]
                        targets = torch.tensor(toks[start:end], dtype=torch.long, device=pred_logits.device)
                        anchor = ref.topk(seq, device=pred_logits.device)

                        kl_parts: list[torch.Tensor] = []
                        flip_parts: list[torch.Tensor] = []
                        tgt_parts: list[torch.Tensor] = []
                        for sl in chunks(pred_logits.shape[0], CHUNK):
                            lp = log_softmax(pred_logits[sl])
                            anc_sl = type(anchor)(
                                anchor.topv[sl], anchor.topi[sl], anchor.log_rest[sl]
                            )
                            kl_parts.append(kl_topk(anc_sl, lp))
                            top1 = lp.argmax(dim=-1)
                            flip_parts.append(top1 != anchor.topi[sl, 0].long())
                            tgt_parts.append(lp.gather(1, targets[sl].unsqueeze(1)).squeeze(1))

                        per_pos[seq.id] = {
                            "kl": torch.cat(kl_parts).cpu().numpy(),
                            "flip": torch.cat(flip_parts).cpu().numpy(),
                            "tgt": torch.cat(tgt_parts).cpu().numpy(),
                        }

                rd = reading(ref.sequences, sums_of(per_pos))
                if rd.tokens == 0:
                    raise Refused(f"{ref.path}: no answer tokens scored; a reading needs the anchor's answers")
                wall = time.time() - t0
                m = ref.manifest
                readings.append(
                    Score(
                        **rd.model_dump(),
                        kernels=kernels,
                        kernels_from="fakequant",
                        vllm="fakequant",
                        vllm_mismatch=None,
                        wall_s=round(wall, 2),
                        dtype=self.dtype,
                        dtype_from="scorer.fakequant",
                        allow_dtype_mismatch=True,
                        serve=ServeSettings(kernels=kernels),
                        tp=max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1,
                        checkpoint=model_identity(checkpoint),
                        tokenizer_sha256="",
                        tokenizer_config={},
                        reference={
                            "subset": ref.subset,
                            "path": str(ref.path),
                            "content_sha256": ref.content_sha256,
                            "k": m.k,
                            "positions": m.positions,
                            "model": m.model,
                            "tail_mass": m.tail_mass,
                        },
                        validate_max_abs_diff=0.0,
                        seconds={"load": round(load_s, 1), "score": round(wall, 1)},
                        versions=versions(),
                    )
                )
        finally:
            for h in handles:
                h.remove()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        from qda_kl.score import combine

        result = combine(readings) if len(readings) > 1 else readings[0]
        return Outcome(readings, result, None)

    def summary(self, reading: Any) -> dict[str, Any]:
        """Return the same summary fields as `TopKScorer`."""
        keys = (
            "kl",
            "domains",
            "kl_text",
            "tokens",
            "flip_rate",
            "vllm",
            "kernels",
            "dtype",
            "tp",
            "wall_s",
            "validate_max_abs_diff",
        )
        d = reading.model_dump(mode="json")
        return {k: d[k] for k in keys}
