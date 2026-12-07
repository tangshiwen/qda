"""Tests for `qda_kl.fakequant.FakeQuantScorer` on W4A8-INT8 (`w4a8i`) checkpoints."""

from __future__ import annotations

import numpy as np
import torch
from qda_kl.fakequant import FakeQuantScorer
from qda_kl.scorers import SCORERS, parse_scorer
from qda_kl.store import ReferenceWriter
from qda_kl.topk import anchor_topk, log_softmax
from qda_quant import Format, Recipe, Target
from qda_quant.engine.build import build
from transformers import LlamaConfig, LlamaForCausalLM


def test_fakequant_scorer_registered_and_scores_w4a8i(tmp_path):
    assert "fakequant" in SCORERS
    scorer = parse_scorer({"fakequant": {"device_map": "cpu", "dtype": "bfloat16"}})
    assert isinstance(scorer, FakeQuantScorer)

    src = tmp_path / "src"
    ckpt = tmp_path / "ckpt"
    ref_dir = tmp_path / "ref"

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
    # Build a W4A8-INT8 checkpoint on sm80
    build(
        str(src),
        Recipe(steps=[RTN()], calib=FileSource(path=str(calib_file), samples=1, seqlen=8)),
        format=Format.parse("w4a8i"),
        target=Target.parse("sm80"),
        out_dir=ckpt,
        devices=[torch.device("cpu")],
    )

    # Create a tiny reference from the original float model
    toks = [1, 5, 12, 23, 7, 19, 31, 4]
    start = 3
    n_scored = len(toks) - start
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([toks[:-1]])).logits[0]
        lp = log_softmax(logits[start - 1 : start + n_scored - 1])
        tk = anchor_topk(lp, k=16)

    writer = ReferenceWriter(
        out=ref_dir,
        k=16,
        vocab=64,
        model={"path": str(src), "dtype": "bfloat16"},
        build={},
    )
    writer.add("s0", "test", toks, start, tk)
    writer.close()

    outcome = scorer.run(str(ckpt), ref_dir)
    assert outcome.refused is None
    assert outcome.result.tokens == n_scored
    assert outcome.result.kl >= 0.0
    assert np.isfinite(outcome.result.kl)
    summary = scorer.summary(outcome.result)
    assert "kl" in summary and summary["vllm"] == "fakequant"
