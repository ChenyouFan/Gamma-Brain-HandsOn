"""Wan RoPE without materializing FP64 Q/K; arithmetic stays in FP64."""

import torch

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _rotate_kernel(
        X,
        PHASE,
        OUT,
        TOTAL: tl.constexpr,
        WIDTH: tl.constexpr,
        TOKENS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < TOTAL
        d = i % HEAD_DIM
        token = i // WIDTH % TOKENS
        phase = (token * (HEAD_DIM // 2) + d // 2) * 2
        x = tl.load(X + i, valid, 0).to(tl.float64)
        partner = tl.load(X + (i ^ 1), valid, 0).to(tl.float64)
        cosine = tl.load(PHASE + phase, valid, 0).to(tl.float64)
        sine = tl.load(PHASE + phase + 1, valid, 0).to(tl.float64)
        signed_partner = tl.where(d % 2 == 0, -partner, partner)
        result = x * cosine + signed_partner * sine
        # PyTorch converts double to half/bfloat16 through float32.
        tl.store(OUT + i, result.to(tl.float32), valid)


def rope_apply(x, phase, heads):
    if not x.is_cuda:
        pairs = x.double().unflatten(-1, (heads, -1, 2))
        rotated = torch.view_as_complex(pairs) * phase
        return torch.view_as_real(rotated).flatten(2).to(x.dtype)
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or phase.device != x.device
        or phase.dtype != torch.complex128
        or not phase.is_contiguous()
        or phase.shape != (x.shape[1], 1, x.shape[-1] // heads // 2)
    ):
        raise ValueError("Unexpected CUDA RoPE tensor layout")
    out = torch.empty_like(x)
    _rotate_kernel[(triton.cdiv(x.numel(), 256),)](
        x,
        torch.view_as_real(phase),
        out,
        x.numel(),
        x.shape[-1],
        x.shape[1],
        x.shape[-1] // heads,
        BLOCK=256,
        enable_fp_fusion=False,
    )
    return out
