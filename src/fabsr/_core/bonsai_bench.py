"""Clean throughput benchmark for Fabsr on Ternary-Bonsai 2 / 2.5 GGUF (bonsai2_gguf.py), no evals mixed in.

  python bonsai_bench.py --gguf M.gguf --data code_train.npy --mode train --layers 4      # tokens/s of a real fine-tune step
  python bonsai_bench.py --gguf M.gguf --data code_train.npy --mode fwd                   # prefill tokens/s, whole model
  python bonsai_bench.py ... --profile                                                     # top CUDA ops of 3 steps
  python bonsai_bench.py ... --fast all                                                    # bonsai_fast.py speedups (see there)

train step = frozen layers 0..lo-1 forward without grad (new data every step, nothing cached), layers lo..n-1 with
checkpointing + Fabsr flips, final norm + head + cross-entropy, backward.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import bonsai2_gguf as B2

DEV = B2.DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["train", "fwd"], default="train")
    ap.add_argument("--layers", type=int, default=4, help="trainable tail layers (train mode)")
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--fast", default="", help="bonsai_fast features, e.g. 'all' or 'all,int8' (default: none, the plain path)")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(0)

    model = B2.Bonsai2(args.gguf, args.stream)
    cfg, dtype = model.cfg, torch.bfloat16
    feats = B2.enable_fast(model, args.fast)
    toks = np.load(args.data).astype(np.int64)
    rng = np.random.default_rng(0)
    T = args.window

    def batch():
        s = rng.integers(0, len(toks) - T - 1, args.micro)
        return torch.from_numpy(np.stack([toks[i:i + T + 1] for i in s])).to(DEV)

    lo = cfg.n_layer - args.layers if args.mode == "train" else cfg.n_layer
    if args.stream:
        assert args.mode == "train", "--stream bench: train mode only (tail resident, prefix streamed per step is not a real use)"
    pre = None
    if args.stream:  # like `adapt`: the frozen prefix runs once, layer-major, then only the resident tail is timed
        n_b = args.warmup + 3 + args.steps  # timed steps index from warmup + 3
        ws = [batch() for _ in range(n_b)]
        with torch.no_grad():
            hs = [h for w in ws for h in model.embed(w[:, :-1], dtype).cpu()]
            hs = model.run_layers(hs, 0, lo, dtype, batch=4)
        pre = [(torch.stack(hs[i * args.micro:(i + 1) * args.micro]), ws[i]) for i in range(n_b)]
    for L in model.layers[lo:]:
        model.layer_to(L, DEV)
        for mod in L.packed():
            mod.frozen = False
    cos, sin = B2.rope_tables(T, cfg, DEV)
    if args.mode == "train":
        tune = B2.set_fabsr(1.5e-5, every=4, gamma=0.025, beta2v=0.01)

    def step(i):
        w = batch()
        if args.mode == "fwd":
            with torch.no_grad():
                h = model.embed(w[:, :-1], dtype)
                for L in model.layers:
                    h = L(h, cos, sin)
                return float(model.head_logits(h[:, -1:]).float().max())  # prefill: last-position logits only
        tune.CTL["step"], tune.CTL["rate"] = i + 1, 1.5e-5
        if pre is not None:
            h, w = pre[i][0].to(DEV, dtype), pre[i][1]
        else:
            with torch.no_grad():
                h = model.embed(w[:, :-1], dtype)
                for L in model.layers[:lo]:
                    h = L(h, cos, sin)
        h = h.detach().requires_grad_(True)
        for L in model.layers[lo:]:
            h = checkpoint(L, h, cos, sin, use_reentrant=False)
        loss = model.ce_loss(h, w[:, 1:]) if hasattr(model, "ce_loss") else \
            F.cross_entropy(model.head_logits(h).float().view(-1, model.n_vocab), w[:, 1:].reshape(-1))
        loss.backward()
        return loss.item()

    for i in range(args.warmup):
        step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if args.profile:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for i in range(3):
                step(args.warmup + i)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=60), flush=True)
    t0 = time.time()
    losses = [step(args.warmup + 3 + i) for i in range(args.steps)]
    torch.cuda.synchronize()
    dt = time.time() - t0
    ntok = args.steps * args.micro * T
    res = dict(model=os.path.basename(args.gguf), mode=args.mode, layers=args.layers if args.mode == "train" else 0,
               micro=args.micro, window=T, fast=feats, tok_s=ntok / dt, s_step=dt / args.steps,
               peak_gb=torch.cuda.max_memory_allocated() / 2**30, loss_last=losses[-1])
    print(json.dumps(res), flush=True)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
