from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2rl.model import _sum_token_projections, packed_candidate_meta, packed_meta


@pytest.mark.parametrize("a,b", [
    ([3, 3, -1, 5, 7], [0, 8, 5, -1, 8]),
    ([-1, -1], [-1, -1]),
    ([], []),
])
def test_compact_candidate_table_matches_context_raw_and_missing_refs(a, b):
    core_idx = np.array([[0, 0], [3, 0]])
    packed = packed_meta(core_idx, np.array([[True, False], [True, False]]))
    batch = SimpleNamespace(tok_ints=np.empty((5, 5)), cand_a=np.array(a, dtype=np.int64),
                            cand_b=np.array(b, dtype=np.int64))
    compact = packed_candidate_meta(batch, packed)
    encoded = np.arange(packed["pk_T"])
    raw = np.arange(5) + 100
    contextual = np.zeros(5, dtype=np.int64)
    contextual[packed["pk_core_tok"]] = encoded[packed["pk_dest_core"]]
    dense = np.r_[contextual, raw, -99]
    small = np.r_[encoded[compact["pk_ref_core"]], raw[compact["pk_ref_raw"]], -99]
    np.testing.assert_array_equal(small[compact["pk_ref_slots"]], dense[np.r_[batch.cand_a, batch.cand_b]])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="NVIDIA learner")
def test_fused_token_sums_preserve_rounding_and_mixed_dtype_gradients():
    from sts2rl.cuda_token_sum import ordered_sum

    values = [-1.9336575269699097, -0.11767578125, 0., 0.125, 0.]
    terms = [torch.full((513, 3), v, device="cuda", dtype=torch.bfloat16 if i else torch.float32,
                        requires_grad=True) for i, v in enumerate(values)]
    actual = ordered_sum(_sum_token_projections, *terms)
    expected = _sum_token_projections(*terms)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.linspace(-1, 1, expected.numel(), device="cuda").reshape_as(expected)
    for left, right in zip(torch.autograd.grad(actual, terms, gradient),
                           torch.autograd.grad(expected, terms, gradient), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
