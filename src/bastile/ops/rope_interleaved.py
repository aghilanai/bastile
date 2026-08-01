"""CuTile RoPE for the interleaved (Cohere-style) rotary layout.

Cohere models (cohere, cohere2, cohere2_moe) use the interleaved RoPE variant:

    rotate_half(x) = stack(-x[..., 1::2], x[..., ::2], dim=-1).flatten(-2)

and cos/sin are built with ``repeat_interleave(freqs, 2, dim=-1)`` so that
``cos[..., 2i] == cos[..., 2i + 1]``. Adjacent lane pairs (2i, 2i + 1) form the
rotation pairs:

    out[2i]     = x[2i]     * cos_i - x[2i + 1] * sin_i
    out[2i + 1] = x[2i + 1] * cos_i + x[2i]     * sin_i

The kernel loads each (heads, head_dim) row as one fully contiguous tile and
splits even/odd lanes in registers (ct.extract on a (heads, half, 2) view of
the tile), then re-interleaves with ct.cat before one contiguous store. This
avoids the stride-2 global loads/stores of the naive layout (ncu: 77us ->
47us at B=1 T=8192 q32h/k4h D=128 on GB200; the op is DRAM-latency bound, so
occupancy=8 is requested to keep more loads in flight). Only the even lanes
of cos/sin are used (they are pairwise duplicated). Like upstream, the
rotation is computed in float32 and cast back to the input dtype. One launch
handles q and k together.

The backward pass is a rotation by -theta of the output grads
(dq = dq_out * cos - rotate_half(dq_out) * sin), i.e. the forward kernel with
``sin`` negated. cos/sin receive no gradient (built under no_grad upstream).
"""

import cuda.tile as ct
import torch

from .utils import next_power_of_2

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel(occupancy=8)
def _rope_interleaved_kernel(
    q,
    k,
    cos,
    sin,
    q_out,
    k_out,
    cos_bs: ConstInt,
    seq_len: ConstInt,
    TILE_QH: ConstInt,
    TILE_KH: ConstInt,
    TILE_HALF: ConstInt,
):
    """Rotate interleaved lane pairs of q and k by (cos, sin) in fp32.

    q/k/q_out/k_out are (B, H, T, D); cos/sin are (B_cos, T, D). Each block
    handles one (batch, t) row: the full D extent is loaded contiguously and
    the even/odd lanes are separated in registers (ct.extract) instead of via
    stride-2 global accesses. Pass -sin for the inverse rotation (backward).
    """
    bid = ct.bid(0)
    batch_idx = bid // seq_len
    row_idx = bid % seq_len
    cos_batch_idx = 0 if cos_bs == 1 else batch_idx
    TILE_D: ConstInt = TILE_HALF * 2

    # cos/sin lanes are pairwise duplicated -> keep the even lanes only.
    cs = ct.astype(
        ct.load(
            cos,
            index=(cos_batch_idx, row_idx, 0),
            shape=(1, 1, TILE_D),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((1, TILE_HALF, 2))
    sn = ct.astype(
        ct.load(
            sin,
            index=(cos_batch_idx, row_idx, 0),
            shape=(1, 1, TILE_D),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((1, TILE_HALF, 2))
    c = ct.extract(cs, (0, 0, 0), (1, TILE_HALF, 1))
    s = ct.extract(sn, (0, 0, 0), (1, TILE_HALF, 1))

    qt = ct.astype(
        ct.load(
            q,
            index=(batch_idx, 0, row_idx, 0),
            shape=(1, TILE_QH, 1, TILE_D),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((TILE_QH, TILE_HALF, 2))
    qe = ct.extract(qt, (0, 0, 0), (TILE_QH, TILE_HALF, 1))
    qo = ct.extract(qt, (0, 0, 1), (TILE_QH, TILE_HALF, 1))
    q_res = ct.cat((qe * c - qo * s, qo * c + qe * s), axis=2)
    ct.store(
        q_out,
        index=(batch_idx, 0, row_idx, 0),
        tile=ct.astype(q_res, q_out.dtype).reshape((1, TILE_QH, 1, TILE_D)),
    )

    kt = ct.astype(
        ct.load(
            k,
            index=(batch_idx, 0, row_idx, 0),
            shape=(1, TILE_KH, 1, TILE_D),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((TILE_KH, TILE_HALF, 2))
    ke = ct.extract(kt, (0, 0, 0), (TILE_KH, TILE_HALF, 1))
    ko = ct.extract(kt, (0, 0, 1), (TILE_KH, TILE_HALF, 1))
    k_res = ct.cat((ke * c - ko * s, ko * c + ke * s), axis=2)
    ct.store(
        k_out,
        index=(batch_idx, 0, row_idx, 0),
        tile=ct.astype(k_res, k_out.dtype).reshape((1, TILE_KH, 1, TILE_D)),
    )


def _launch(q, k, cos, sin):
    """Launch the kernel over (B * T) rows, return new q/k tensors."""
    batch_size, n_q_head, seq_len, head_dim = q.shape
    n_kv_head = k.shape[1]
    half = head_dim // 2

    # cuTile loads handle strided tensors, so the transposed (B, H, T, D)
    # views Cohere passes (BTHD storage) are consumed directly — no
    # .contiguous() copy (130us -> 45us for the transposed path at B=1
    # T=8192 q32h/k4h D=128). Only truly exotic layouts (innermost dim not
    # dense) are copied first; that copy is private, so the kernel may then
    # rotate it in place (aliasing in==out is safe: each block stores exactly
    # the tile it loaded), skipping the cold output buffer's write-allocate
    # traffic (47us -> 25us).
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    q_out = q_c if q_c is not q else torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = k_c if k_c is not k else torch.empty(k.shape, dtype=k.dtype, device=k.device)
    q = q_c
    k = k_c

    ct.launch(
        torch.cuda.current_stream(),
        (batch_size * seq_len, 1, 1),
        _rope_interleaved_kernel,
        (
            q,
            k,
            cos,
            sin,
            q_out,
            k_out,
            cos.shape[0],
            seq_len,
            next_power_of_2(n_q_head),
            next_power_of_2(n_kv_head),
            next_power_of_2(half),
        ),
    )
    return q_out, k_out


class InterleavedRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        q_out, k_out = _launch(q, k, cos, sin)
        ctx.save_for_backward(cos, sin)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        # Inverse rotation: rotate the output grads by -theta.
        dq_in, dk_in = _launch(dq, dk, cos, -sin)
        return dq_in, dk_in, None, None


def _rotate_half_interleaved(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def _apply_rotary_pos_emb_eager(q, k, cos, sin, unsqueeze_dim=1):
    """Reference (upstream Cohere) implementation, used as CPU/odd-shape fallback."""
    dtype = q.dtype
    q = q.float()
    k = k.float()
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half_interleaved(q) * sin)
    k_embed = (k * cos) + (_rotate_half_interleaved(k) * sin)
    return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Drop-in replacement for Cohere-style (interleaved) apply_rotary_pos_emb."""
    if (
        unsqueeze_dim != 1
        or not q.is_cuda
        or q.dim() != 4
        or cos.dim() != 3
        or q.shape[-1] % 2 != 0
        or cos.shape[-1] != q.shape[-1]
    ):
        return _apply_rotary_pos_emb_eager(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
    return InterleavedRoPEFunction.apply(q, k, cos, sin)
