"""CuTile RoPE for the interleaved (Cohere-style) rotary layout.

Cohere models (cohere, cohere2, cohere2_moe) use the interleaved RoPE variant:

    rotate_half(x) = stack(-x[..., 1::2], x[..., ::2], dim=-1).flatten(-2)

and cos/sin are built with ``repeat_interleave(freqs, 2, dim=-1)`` so that
``cos[..., 2i] == cos[..., 2i + 1]``. Adjacent lane pairs (2i, 2i + 1) form the
rotation pairs:

    out[2i]     = x[2i]     * cos_i - x[2i + 1] * sin_i
    out[2i + 1] = x[2i + 1] * cos_i + x[2i]     * sin_i

The kernel views the head dim as (half, 2), loads the even/odd lanes as two
(heads, half) tiles, and only reads the even lanes of cos/sin (they are
pairwise duplicated). Like upstream, the rotation is computed in float32 and
cast back to the input dtype. One launch handles q and k together.

The backward pass is a rotation by -theta of the output grads
(dq = dq_out * cos - rotate_half(dq_out) * sin), i.e. the forward kernel with
``sin`` negated. cos/sin receive no gradient (built under no_grad upstream).
"""

import cuda.tile as ct
import torch

from .utils import next_power_of_2

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel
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

    q/k/q_out/k_out are viewed as (B, H, T, half, 2); cos/sin as
    (B_cos, T, half, 2). Pass -sin for the inverse rotation (backward).
    """
    bid = ct.bid(0)
    batch_idx = bid // seq_len
    row_idx = bid % seq_len
    cos_batch_idx = 0 if cos_bs == 1 else batch_idx

    # cos/sin rows are pairwise duplicated -> load the even lanes only.
    c = ct.astype(
        ct.load(
            cos,
            index=(cos_batch_idx, row_idx, 0, 0),
            shape=(1, 1, TILE_HALF, 1),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((1, TILE_HALF))
    s = ct.astype(
        ct.load(
            sin,
            index=(cos_batch_idx, row_idx, 0, 0),
            shape=(1, 1, TILE_HALF, 1),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((1, TILE_HALF))

    qe = ct.astype(
        ct.load(
            q,
            index=(batch_idx, 0, row_idx, 0, 0),
            shape=(1, TILE_QH, 1, TILE_HALF, 1),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((TILE_QH, TILE_HALF))
    qo = ct.astype(
        ct.load(
            q,
            index=(batch_idx, 0, row_idx, 0, 1),
            shape=(1, TILE_QH, 1, TILE_HALF, 1),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((TILE_QH, TILE_HALF))

    ct.store(
        q_out,
        index=(batch_idx, 0, row_idx, 0, 0),
        tile=ct.astype(qe * c - qo * s, q_out.dtype).reshape((1, TILE_QH, 1, TILE_HALF, 1)),
    )
    ct.store(
        q_out,
        index=(batch_idx, 0, row_idx, 0, 1),
        tile=ct.astype(qo * c + qe * s, q_out.dtype).reshape((1, TILE_QH, 1, TILE_HALF, 1)),
    )

    ke = ct.astype(
        ct.load(
            k,
            index=(batch_idx, 0, row_idx, 0, 0),
            shape=(1, TILE_KH, 1, TILE_HALF, 1),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((TILE_KH, TILE_HALF))
    ko = ct.astype(
        ct.load(
            k,
            index=(batch_idx, 0, row_idx, 0, 1),
            shape=(1, TILE_KH, 1, TILE_HALF, 1),
            padding_mode=PAD_ZERO,
        ),
        ct.float32,
    ).reshape((TILE_KH, TILE_HALF))

    ct.store(
        k_out,
        index=(batch_idx, 0, row_idx, 0, 0),
        tile=ct.astype(ke * c - ko * s, k_out.dtype).reshape((1, TILE_KH, 1, TILE_HALF, 1)),
    )
    ct.store(
        k_out,
        index=(batch_idx, 0, row_idx, 0, 1),
        tile=ct.astype(ko * c + ke * s, k_out.dtype).reshape((1, TILE_KH, 1, TILE_HALF, 1)),
    )


def _launch(q, k, cos, sin):
    """View tensors as lane pairs, launch the kernel, return new q/k tensors."""
    batch_size, n_q_head, seq_len, head_dim = q.shape
    n_kv_head = k.shape[1]
    half = head_dim // 2

    q5 = q.reshape(batch_size, n_q_head, seq_len, half, 2)
    k5 = k.reshape(batch_size, n_kv_head, seq_len, half, 2)
    cos4 = cos.reshape(cos.shape[0], seq_len, half, 2)
    sin4 = sin.reshape(sin.shape[0], seq_len, half, 2)

    q_out = torch.empty((batch_size, n_q_head, seq_len, half, 2), dtype=q.dtype, device=q.device)
    k_out = torch.empty((batch_size, n_kv_head, seq_len, half, 2), dtype=k.dtype, device=k.device)

    ct.launch(
        torch.cuda.current_stream(),
        (batch_size * seq_len, 1, 1),
        _rope_interleaved_kernel,
        (
            q5,
            k5,
            cos4,
            sin4,
            q_out,
            k_out,
            cos.shape[0],
            seq_len,
            next_power_of_2(n_q_head),
            next_power_of_2(n_kv_head),
            next_power_of_2(half),
        ),
    )
    return (
        q_out.view(batch_size, n_q_head, seq_len, head_dim),
        k_out.view(batch_size, n_kv_head, seq_len, head_dim),
    )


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
