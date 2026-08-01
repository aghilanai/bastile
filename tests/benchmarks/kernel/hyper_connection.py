"""
DeepSeek-V4 mHC hyper-connection benchmark: upstream eager chain vs the fused
CuTile kernels, per HC site.

One "site" = DeepseekV4HyperConnection.forward (flat fp32 RMSNorm over
hc_mult*hidden dims + F.linear to 24 mix logits + sigmoid/softmax +
hc_sinkhorn_iters Sinkhorn normalizations + stream collapse) plus the decoder
layer's residual combine. Reports forward and forward+backward time per site
and CUDA kernel-launch counts.

Run:  python -m tests.benchmarks.kernel.hyper_connection
"""

import argparse

import torch


def _build_upstream(D, H, iters):
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HyperConnection

    class _Cfg:
        hidden_size = D
        hc_mult = H
        hc_sinkhorn_iters = iters
        hc_eps = 1e-6
        rms_norm_eps = 1e-6

    mod = DeepseekV4HyperConnection(_Cfg()).to("cuda")
    with torch.no_grad():
        mod.fn.normal_(0, 0.02)
        mod.base.normal_(0, 0.5)
        mod.scale.fill_(1.0)
    return mod


def _upstream_site(mod, hs, sub_grad_only=False):
    dtype = hs.dtype
    post, comb, collapsed = mod(hs)
    # stand-in for the sublayer output so the combine is part of the site
    sub = collapsed
    return post.to(dtype).unsqueeze(-1) * sub.unsqueeze(-2) + torch.matmul(comb.to(dtype).transpose(-1, -2), hs)


def _fused_site(mod, hs):
    from bastile.ops.hyper_connection import fused_hc_combine, fused_hyper_connection

    post, comb, collapsed = fused_hyper_connection(
        hs, mod.fn, mod.base, mod.scale, mod.hc_mult, mod.hc_sinkhorn_iters, mod.input_norm.eps, mod.hc_eps
    )
    return fused_hc_combine(post, comb, collapsed, hs)


def _time(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters  # us


def _launches(fn):
    from torch.profiler import ProfilerActivity, profile

    fn()  # warm
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    n = 0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and "memcpy" not in e.name.lower():
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--hc-mult", type=int, default=4)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    B, S, D, H = args.batch, args.seq_len, args.hidden, args.hc_mult
    print(f"HC site benchmark: B={B} S={S} D={D} hc_mult={H} sinkhorn_iters={args.iters} {args.dtype}")
    print(f"device: {torch.cuda.get_device_name()}")

    mod = _build_upstream(D, H, args.iters)
    hs = torch.randn(B, S, H, D, device="cuda", dtype=dtype)

    variants = {
        "upstream": lambda h: _upstream_site(mod, h),
        "fused": lambda h: _fused_site(mod, h),
    }

    results = {}
    for name, site in variants.items():
        h_inf = hs.clone()

        def fwd(site=site, h=h_inf):
            with torch.no_grad():
                site(h)

        t_fwd = _time(fwd)
        n_fwd = _launches(fwd)

        h_tr = hs.clone().requires_grad_(True)
        g = torch.randn(B, S, H, D, device="cuda", dtype=dtype)

        def fwdbwd(site=site, h=h_tr, g=g):
            if h.grad is not None:
                h.grad = None
            mod.fn.grad = mod.base.grad = mod.scale.grad = None
            out = site(h)
            out.backward(g)

        t_fb = _time(fwdbwd)
        n_fb = _launches(fwdbwd)
        results[name] = (t_fwd, n_fwd, t_fb, n_fb)
        print(f"  {name:9s}: fwd {t_fwd:9.1f} us ({n_fwd:3d} launches) | fwd+bwd {t_fb:9.1f} us ({n_fb:3d} launches)")

    up, fu = results["upstream"], results["fused"]
    print(f"  speedup: fwd {up[0] / fu[0]:.2f}x | fwd+bwd {up[2] / fu[2]:.2f}x")
    print(f"  launch reduction: fwd {up[1]}->{fu[1]} | fwd+bwd {up[3]}->{fu[3]}")


if __name__ == "__main__":
    main()
