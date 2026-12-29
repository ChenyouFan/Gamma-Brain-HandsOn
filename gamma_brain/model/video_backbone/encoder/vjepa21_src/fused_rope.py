"""Fused frozen-encoder RoPE rotation; keep PyTorch's original phase values."""

import torch

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _rotate_qk_kernel(
        Q,
        K,
        DS,
        DC,
        HS,
        HC,
        WS,
        WC,
        QO,
        KO,
        TOTAL: tl.constexpr,
        HEADS: tl.constexpr,
        TOKENS: tl.constexpr,
        DIM: tl.constexpr,
        AXIS: tl.constexpr,
        S0: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < TOTAL
        d = i % DIM
        n = i // DIM % TOKENS
        h = i // (DIM * TOKENS) % HEADS
        b = i // (DIM * TOKENS * HEADS)
        base = b * S0 + h * S1 + n * S2
        rotate = valid & (d < 3 * AXIS)
        phase = n * (AXIS // 2) + (d % AXIS) // 2
        ds = tl.load(DS + phase, rotate & (d < AXIS), 0)
        dc = tl.load(DC + phase, rotate & (d < AXIS), 0)
        hs = tl.load(HS + phase, rotate & (d >= AXIS) & (d < 2 * AXIS), 0)
        hc = tl.load(HC + phase, rotate & (d >= AXIS) & (d < 2 * AXIS), 0)
        ws = tl.load(WS + phase, rotate & (d >= 2 * AXIS), 0)
        wc = tl.load(WC + phase, rotate & (d >= 2 * AXIS), 0)
        sine = ds + hs + ws
        cosine = dc + hc + wc
        q = tl.load(Q + base + d * S3, valid, 0).to(tl.float32)
        k = tl.load(K + base + d * S3, valid, 0).to(tl.float32)
        qp = tl.load(Q + base + (d ^ 1) * S3, rotate, 0).to(tl.float32)
        kp = tl.load(K + base + (d ^ 1) * S3, rotate, 0).to(tl.float32)
        qr = q * cosine + tl.where(d % 2 == 0, -qp, qp) * sine
        kr = k * cosine + tl.where(d % 2 == 0, -kp, kp) * sine
        tl.store(QO + i, tl.where(rotate, qr, q), valid)
        tl.store(KO + i, tl.where(rotate, kr, k), valid)


def phase_tables(x):
    """Interpolate a pretrained 16 x 16 grid onto one 14 x 24 tubelet per view."""
    ids = torch.arange(14 * 24, device=x.device)
    positions = (torch.zeros_like(ids).float(), (ids // 24).float() * 15 / 13, (ids % 24).float() * 15 / 23)
    omega = torch.arange(10, dtype=x.dtype, device=x.device)
    omega /= 10.0
    omega = 1.0 / 10000**omega
    tables = []
    for pos in positions:
        freq = torch.einsum("..., f -> ... f", pos, omega)
        tables.extend((freq.sin(), freq.cos()))
    return tuple(tables)


def rotate_qk_frozen(q, k, tables):
    # Rotate 20 channels per axis. The last four channels pass through.
    if not q.is_cuda:
        sine = torch.cat(tables[::2], dim=-1).repeat_interleave(2, dim=-1)
        cosine = torch.cat(tables[1::2], dim=-1).repeat_interleave(2, dim=-1)

        def rotate(x):
            a, b = x[..., :60].unflatten(-1, (-1, 2)).unbind(dim=-1)
            partner = torch.stack((-b, a), dim=-1).flatten(-2)
            y = x[..., :60] * cosine + partner * sine
            return torch.cat((y.to(x.dtype), x[..., 60:]), dim=-1)

        return rotate(q), rotate(k)

    if q.dtype != torch.bfloat16 or q.shape[1:] != (22, 336, 64) or q.stride() != k.stride():
        raise ValueError("Unexpected V-JEPA rotation inputs")
    qo, ko = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k))
    _rotate_qk_kernel[(triton.cdiv(q.numel(), 256),)](
        q,
        k,
        *tables,
        qo,
        ko,
        q.numel(),
        22,
        336,
        64,
        20,
        *q.stride(),
        BLOCK=256,
        enable_fp_fusion=False,
    )
    return qo, ko
