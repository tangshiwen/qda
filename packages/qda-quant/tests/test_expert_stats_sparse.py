"""Sparse expert-statistics accumulation must match the fp32 per-expert reference under a skewed router.

Regression coverage for the `residency: disk` OOM where the dense `[span, cmax, ...]` padded stacks in
`observe_experts` / `ExpertStats._flush` blew up when one expert received most of a sample's tokens.
"""

from __future__ import annotations

import torch
from qda_quant.arch import describe
from qda_quant.engine.stats import LayerStats, observe_experts, reference_expert_stats

from .test_arch_deepseek_v41 import tiny_v41


def test_skewed_router_matches_fp32_reference():
    """90% of tokens routed to one expert: stats identical to `reference_expert_stats`."""
    torch.manual_seed(0)
    model = tiny_v41()
    layer = model.model.layers[0]
    experts = layer.ffn.experts
    graph = describe(model, verify=False)
    lg = graph.layers[0]

    x = (torch.randn(256, layer.config.hidden_size) * 5).to(torch.bfloat16)
    weights, indices = layer.ffn.gate(x)
    E = indices.shape[-1]
    # Skew the router: 90% of tokens' every top-k pick goes to expert 0
    picks = indices.clone()
    n = picks.shape[0]
    picks[: int(n * 0.9)] = 0

    stats = LayerStats(layer, lg, frozenset({"expert_hessian"}), torch.device("cpu"))
    bank_stats = stats.banks[lg.banks[0].router]
    with torch.no_grad():
        observe_experts(experts, x, picks, weights, bank_stats)
    got = bank_stats.result()

    ref = reference_expert_stats(experts, x, picks, weights)
    hin, hd, counts = got["hessian"]["in"], got["hessian"]["down"], got["n_tokens"]
    assert counts.tolist() == ref["n_tokens"].tolist()
    # bf16 accumulation vs fp32 reference: only a small relative slack, never a structural gap
    torch.testing.assert_close(hin, ref["in"], rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(hd, ref["down"], rtol=1e-2, atol=1e-3)

    # Sanity: the skewed expert dominates, and empty experts stay empty
    assert int(counts.argmax()) == 0
    assert counts[0] > 0.8 * counts.sum()
