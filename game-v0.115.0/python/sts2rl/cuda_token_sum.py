"""Ordered FP32 sums for the packed CUDA learner's per-token feature projections."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _add_kernel(output, count, inputs, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    value = tl.load(inputs[0] + index, mask=valid, other=0)
    for i in tl.static_range(1, len(inputs)):
        term = tl.load(inputs[i] + index, mask=valid, other=0)
        # Separate eager additions round after each term. Preserve that rounding under fusion.
        value = libdevice.add_rn(value, term.to(tl.float32))
    tl.store(output + index, value, mask=valid)


class _OrderedAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *terms):
        ctx.input_dtypes = tuple(term.dtype for term in terms)
        result = torch.empty_like(terms[0])
        count = result.numel()
        if count:
            with torch.cuda.device(result.device):
                _add_kernel[(triton.cdiv(count, 512),)](result, count, terms, BLOCK=512)
        return result

    @staticmethod
    def backward(ctx, gradient):
        # Several projections share a dtype. Their gradients need only one conversion.
        by_dtype = {dtype: gradient.to(dtype) for dtype in set(ctx.input_dtypes)}
        return tuple(by_dtype[dtype] for dtype in ctx.input_dtypes)


def ordered_sum(eager, first, *terms):
    if (first.is_cuda and first.dtype == torch.float32 and first.is_contiguous()
            and all(t.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    and t.shape == first.shape and t.device == first.device and t.is_contiguous() for t in terms)):
        return _OrderedAdd.apply(first, *terms)
    return eager(first, *terms)
