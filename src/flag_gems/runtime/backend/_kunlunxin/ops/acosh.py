# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# Elements per program. The kernel is a plain 1-D masked map: the
# pointwise_dynamic codegen miscomputed a fraction of the outputs for this
# log/sqrt formula at larger element counts (the same formula in a flat kernel
# matches the fp64 reference), so the operator carries its own launch.
BLOCK_SIZE = 1024


@libentry()
@triton.jit
def acosh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=1.0).to(tl.float32)
    # Two guards vs the naive log(x + sqrt(x*x - 1)):
    # 1. Domain: sqrt(x-1)*sqrt(x+1) is NaN for every x < 1 (including the
    #    large negative inputs where x + sqrt(x^2-1) rounds to 0 and would
    #    give -inf instead of ATen's NaN).
    # 2. Overflow: for x > 1e19 the product overflows fp32; there
    #    acosh(x) == log(x) + log(2) to well below fp32 precision.
    rad = tl.sqrt(x - 1.0) * tl.sqrt(x + 1.0)
    small = tl.log(x + rad)
    big = tl.log(x) + 0.6931471805599453
    r = tl.where(x > 1.0e19, big, small)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(x, out):
    n_elements = x.numel()
    if n_elements == 0:
        return out
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    with torch_device_fn.device(x.device):
        acosh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class AcoshFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        out = torch.empty_like(input)
        return _launch(input, out)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        from flag_gems.ops.acosh import acosh_backward

        return acosh_backward(grad_output, input)


def acosh(A):
    logger.debug("GEMS_KUNLUNXIN ACOSH")
    if torch.is_grad_enabled() and A.requires_grad and not A.is_complex():
        return AcoshFunction.apply(A)
    A = A.contiguous()
    if A.dtype.is_floating_point:
        out = torch.empty_like(A)
    else:
        out = torch.empty(A.shape, dtype=torch.get_default_dtype(), device=A.device)
    return _launch(A, out)


def _check_acosh_inplace(A):
    if torch.is_grad_enabled() and A.requires_grad:
        if A.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if A._base is not None and A._base.is_leaf and A._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if any(size > 1 and stride == 0 for size, stride in zip(A.shape, A.stride())):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )
    # ATen rejects in-place acosh on integer and bool inputs.
    if not A.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{A.dtype}"
        )


class AcoshInplaceFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.mark_dirty(input)
        saved = input.clone() if ctx.needs_input_grad[0] else None
        if input.is_contiguous():
            _launch(input, input)
        else:
            tmp = torch.empty_like(input, memory_format=torch.contiguous_format)
            _launch(input.contiguous(), tmp)
            input.copy_(tmp)
        if saved is not None:
            ctx.save_for_backward(saved)
        return input

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None
        (saved,) = ctx.saved_tensors
        from flag_gems.ops.acosh import acosh_backward

        return acosh_backward(grad_output, saved)


def acosh_(A):
    logger.debug("GEMS_KUNLUNXIN ACOSH_")
    _check_acosh_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return AcoshInplaceFunction.apply(A)
    if A.is_contiguous():
        _launch(A, A)
    else:
        tmp = torch.empty_like(A, memory_format=torch.contiguous_format)
        _launch(A.contiguous(), tmp)
        A.copy_(tmp)
    return A
