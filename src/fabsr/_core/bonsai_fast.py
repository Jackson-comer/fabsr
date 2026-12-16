"""Speedups for Fabsr on Ternary-Bonsai (bonsai2_gguf.Bonsai2). Nothing changes unless enable() is called; each feature is
its own switch.

  dequant    one Triton pass codes + fp32 group scales -> bf16 weights, replacing bonsai2_gguf.dense_rows' six kernels
             (unpack, convert, scale, cast...). Bit-identical: t * s is exact in fp32, then one round-to-nearest-even cast.
  head_cache keep the frozen LM head dequantised (bf16) instead of rebuilding 248k x d rows 3x per step. 4B: +1.27 GB.
  ce         cross-entropy over vocab chunks with no full (tokens x 248k) fp32 logits: the bf16 logits (exactly what the
             base path makes before .float()) are kept for the forward only, the gradient w.r.t. h is built right
             there, so the head does 2 matmuls per step instead of 3 and nothing big is held during the tail backward.
             fp32 softmax as before; only summation order differs.
  hadamard   H(D x) on tensor cores: bf16 x * (+-1) @ (+-1) with fp32 accumulate, then * 1/sqrt(B) in fp32 and one cast.
             Products are exact, so it equals the fp32 path up to summation order.
  compile    torch.compile the elementwise glue (rmsnorm, rope, l2norm) and the chunked gated delta rule, so their
             fp32 casts fuse into a few kernels. Rounding can differ by 1 bf16 ulp (fused fp32 vs separate ops).
  fla        gated delta rule from flash-linear-attention (fla-core, Triton) instead of HF's torch chunked rule: same
             semantics (log gate, scale dk^-0.5), 4.2x faster fwd+bwd than the compiled HF rule at 4B shapes. Error vs
             the step-by-step fp32 reference 3.4e-3 (HF 1.7e-3); grads agree with HF to 3e-3. Skipped if not installed.

  int8       (not in 'all': changes numerics) forward matmuls on int8 tensor cores straight from the 2-bit codes, with
             activations quantised per (token, 128-group) like llama.cpp's q8_1. Backward stays the exact bf16 path.
  head_cache (not in 'all') keep the frozen head dequantised in bf16. Measured slower on 8 GB (+1.27 GB pushes WDDM).

  import bonsai_fast; bonsai_fast.enable(model, "all")      # or "dequant,ce"
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import bonsai2_gguf as B2

FEATURES = ("dequant", "ce", "hadamard", "compile", "fla", "int8", "head_cache")
ALL = ("dequant", "ce", "hadamard", "compile", "fla")
_ORIG = {}


# ---------------------------------------------------------------- fused dequant
@triton.jit
def _dequant_kernel(pk_ptr, s_ptr, out_ptr, n_bytes, bpr, gpr, BLOCK: tl.constexpr):
    """Flattened codes (rows x bpr bytes); 32 bytes = one 128-weight group with scale s[row, group]."""
    bi = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 4)
    m = bi < n_bytes
    byte = tl.load(pk_ptr + bi, m, other=85).to(tl.int32)
    row = bi // bpr
    grp = (bi % bpr) // 32
    s = tl.load(s_ptr + row * gpr + grp, m, other=0.0)
    t = (((byte[:, None] >> (lane[None, :] * 2)) & 3) - 1).to(tl.float32)
    w = t * s[:, None]
    tl.store(out_ptr + bi[:, None] * 4 + lane[None, :], w.to(out_ptr.dtype.element_ty), m[:, None] & (lane[None, :] < 4))


def dequant(codes, s, dtype):
    """(rows, n_in/4) uint8 codes + (rows, n_in/128) fp32 scales on the GPU -> (rows, n_in) `dtype`, = fp32(t * s).to(dtype)."""
    codes, s = codes.contiguous(), s.contiguous()
    rows, bpr = codes.shape
    out = torch.empty((rows, bpr * 4), dtype=dtype, device=codes.device)
    n = codes.numel()
    _dequant_kernel[(triton.cdiv(n, 1024),)](codes, s, out, n, bpr, s.shape[1], BLOCK=1024, num_warps=4)
    return out


def fast_dense_rows(mod, r0, r1, dtype):
    c = mod.codes[r0:r1].to(B2.DEV, non_blocking=True)
    s = mod.s[r0:r1].to(B2.DEV, non_blocking=True)
    return dequant(c, s, dtype)


# ---------------------------------------------------------------- int8 forward GEMM on the packed codes
# y[m, n] = sum_g xs[m, g] * s[n, g] * sum_{k in g} xq[m, k] * t[n, k]: activations int8 per (token, 128-group) with
# absmax/127 scales (like ggml's q8_1 activations), weights = the 2-bit codes expanded to int8 in registers, int32
# tensor-core dots per group, fp32 rescale. Within a group xq is stored permuted (k = 4*i + j -> j*32 + i) so it lines up
# with the byte-major code expansion.
@triton.jit
def _quant_x_kernel(x_ptr, q_ptr, s_ptr, sum_ptr, K, G):
    r = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    j = tl.arange(0, 4)
    i = tl.arange(0, 32)
    x = tl.load(x_ptr + r * K + g * 128 + i[None, :] * 4 + j[:, None]).to(tl.float32)   # (4, 32) = [j, i]
    am = tl.max(tl.max(tl.abs(x), 1), 0)
    inv = tl.where(am > 0, 127.0 / am, 0.0)
    q = libdevice.rint(x * inv)          # round half to even
    tl.store(q_ptr + r * K + g * 128 + j[:, None] * 32 + i[None, :], q.to(tl.int8))
    tl.store(s_ptr + r * G + g, am / 127.0)
    tl.store(sum_ptr + r * G + g, tl.sum(tl.sum(q.to(tl.int32), 1), 0))


def quant_x(x2):
    """(M, K) -> int8 (M, K) permuted within each 128-group, fp32 scales (M, K/128), int32 group sums (M, K/128)."""
    M, K = x2.shape
    G = K // 128
    q = torch.empty((M, K), dtype=torch.int8, device=x2.device)
    s = torch.empty((M, G), dtype=torch.float32, device=x2.device)
    sm = torch.empty((M, G), dtype=torch.int32, device=x2.device)
    _quant_x_kernel[(M, G)](x2, q, s, sm, K, G, num_warps=1)
    return q, s, sm


def _i8_configs():
    out = []
    for bm, bn, w, st in [(64, 128, 4, 2), (64, 128, 4, 3), (128, 64, 4, 2), (128, 128, 8, 2), (64, 64, 4, 3),
                          (32, 128, 4, 2), (16, 128, 4, 2), (16, 64, 4, 3)]:
        out.append(triton.Config({"BM": bm, "BN": bn}, num_warps=w, num_stages=st))
    return out


@triton.autotune(configs=_i8_configs(), key=["MB", "N", "K"])
@triton.jit
def _i8_mm_kernel(xq_ptr, xs_ptr, xsum_ptr, c_ptr, ws_ptr, y_ptr, M, N, K, G, MB, BM: tl.constexpr, BN: tl.constexpr):
    """Codes c in {0,1,2} go into the int8 dot as-is (byte ops only); sum x (c - 1) = dot(x, c) - sum x."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    mm = rm < M
    mn = rn < N
    ii = tl.arange(0, 32)
    acc = tl.zeros((BM, BN), tl.float32)
    xp = xq_ptr + rm[:, None] * K + ii[None, :]
    cp = c_ptr + rn[None, :] * (K // 4) + ii[:, None]
    for g in range(0, G):
        cb = tl.load(cp + g * 32, mn[None, :], other=85)                                # (32, BN) bytes
        x0 = tl.load(xp + g * 128, mm[:, None], other=0)
        x1 = tl.load(xp + g * 128 + 32, mm[:, None], other=0)
        x2 = tl.load(xp + g * 128 + 64, mm[:, None], other=0)
        x3 = tl.load(xp + g * 128 + 96, mm[:, None], other=0)
        d = tl.dot(x0, (cb & 3).to(tl.int8), out_dtype=tl.int32)
        d = tl.dot(x1, ((cb >> 2) & 3).to(tl.int8), d, out_dtype=tl.int32)
        d = tl.dot(x2, ((cb >> 4) & 3).to(tl.int8), d, out_dtype=tl.int32)
        d = tl.dot(x3, (cb >> 6).to(tl.int8), d, out_dtype=tl.int32)
        xs = tl.load(xs_ptr + rm * G + g, mm, other=0.0)
        xsum = tl.load(xsum_ptr + rm * G + g, mm, other=0)
        ws = tl.load(ws_ptr + rn * G + g, mn, other=0.0)
        acc += (d - xsum[:, None]).to(tl.float32) * xs[:, None] * ws[None, :]
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(y_ptr.dtype.element_ty), mm[:, None] & mn[None, :])


def i8_linear(x, mod):
    """x (..., K) -> (..., N) via the int8 kernel; mod.codes (N, K/4) uint8, mod.s (N, K/128) fp32 on the GPU."""
    N, K = mod.shape
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    xq, xs, xsum = quant_x(x2)
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    MB = 1 << max(4, (M - 1).bit_length())  # bucket M for autotune
    grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))
    _i8_mm_kernel[grid](xq, xs, xsum, mod.codes, mod.s, y, M, N, K, K // 128, MB)
    return y.reshape(*x.shape[:-1], N)


class _I8ScaleFn(torch.autograd.Function):
    """bonsai2_gguf._ScaleFn with the forward on int8 tensor cores; backward identical to the base (bf16 dense)."""

    @staticmethod
    def forward(ctx, x, mod):
        ctx.mod = mod
        ctx.save_for_backward(x)
        return i8_linear(x, mod)

    backward = staticmethod(B2._ScaleFn.backward)


# ---------------------------------------------------------------- chunked cross-entropy (frozen head)
@triton.jit
def _lse_kernel(lg_ptr, m_ptr, se_ptr, n_cols, stride, BLOCK: tl.constexpr):
    """One row of a bf16 logit chunk -> running (max, sum exp) merged into m, se (fp32)."""
    r = tl.program_id(0).to(tl.int64)
    m_old = tl.load(m_ptr + r)
    se_old = tl.load(se_ptr + r)
    mx = tl.full((BLOCK,), -float("inf"), tl.float32)
    for c0 in range(0, n_cols, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        mx = tl.maximum(mx, tl.load(lg_ptr + r * stride + c, c < n_cols, other=-float("inf")).to(tl.float32))
    nm = tl.maximum(m_old, tl.max(mx, 0))
    acc = tl.zeros((BLOCK,), tl.float32)
    for c0 in range(0, n_cols, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        x = tl.load(lg_ptr + r * stride + c, c < n_cols, other=-float("inf")).to(tl.float32)
        acc += tl.exp(x - nm)
    tl.store(se_ptr + r, se_old * tl.exp(m_old - nm) + tl.sum(acc, 0))
    tl.store(m_ptr + r, nm)


@triton.jit
def _softmax_grad_kernel(lg_ptr, lse_ptr, tgt_ptr, out_ptr, n_cols, stride, c_off, scale, BLOCK: tl.constexpr):
    """out[r, c] = bf16((exp(lg[r, c] - lse[r]) - [c + c_off == tgt[r]]) * scale), in place allowed."""
    r = tl.program_id(0).to(tl.int64)
    lse = tl.load(lse_ptr + r)
    t = tl.load(tgt_ptr + r) - c_off
    for c0 in range(0, n_cols, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        mk = c < n_cols
        x = tl.load(lg_ptr + r * stride + c, mk, other=0.0).to(tl.float32)
        p = tl.exp(x - lse) - tl.where(c == t, 1.0, 0.0)
        tl.store(out_ptr + r * stride + c, (p * scale).to(out_ptr.dtype.element_ty), mk)


class _ChunkedCE(torch.autograd.Function):
    """mean over tokens of logsumexp(h W^T) - (h W^T)[target], W given as a row-chunk function; no grad for W.
    store=True: bf16 logit chunks live through the forward only and dL/dh is built there (2 head matmuls total)."""

    @staticmethod
    def forward(ctx, h, tgt, rows_fn, n_vocab, chunk, store=True):
        N = h.shape[0]
        m = torch.full((N,), -float("inf"), device=h.device)
        se = torch.zeros(N, device=h.device)
        tl_ = torch.zeros(N, device=h.device)
        keep = []
        for r0 in range(0, n_vocab, chunk):
            r1 = min(n_vocab, r0 + chunk)
            lg = h @ rows_fn(r0, r1, h.dtype).t()
            _lse_kernel[(N,)](lg, m, se, r1 - r0, lg.stride(0), BLOCK=1024, num_warps=4)
            inr = (tgt >= r0) & (tgt < r1)
            idx = (tgt - r0).clamp(0, r1 - r0 - 1)
            tl_ = torch.where(inr, lg.gather(1, idx[:, None])[:, 0].float(), tl_)
            if store:
                keep.append((r0, r1, lg))
        lse = m + torch.log(se)
        ctx.n_vocab, ctx.chunk, ctx.store, ctx.dt = n_vocab, chunk, store, h.dtype
        if store:  # dL/dh for upstream grad 1; backward only rescales it
            gh = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
            for r0, r1, lg in keep:
                _softmax_grad_kernel[(N,)](lg, lse, tgt, lg, r1 - r0, lg.stride(0), r0, 1.0 / N, BLOCK=1024, num_warps=4)
                gh += torch.mm(lg, rows_fn(r0, r1, h.dtype), out_dtype=torch.float32)
            del keep
            ctx.save_for_backward(gh)
        else:
            ctx.save_for_backward(h, tgt, lse)
            ctx.rows_fn = rows_fn
        return (lse - tl_).mean()

    @staticmethod
    def backward(ctx, g):
        if ctx.store:
            (gh,) = ctx.saved_tensors
            return (gh * g.float()).to(ctx.dt), None, None, None, None, None
        h, tgt, lse = ctx.saved_tensors
        N = h.shape[0]
        gh = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
        for r0 in range(0, ctx.n_vocab, ctx.chunk):
            r1 = min(ctx.n_vocab, r0 + ctx.chunk)
            W = ctx.rows_fn(r0, r1, h.dtype)
            lg = h @ W.t()
            _softmax_grad_kernel[(N,)](lg, lse, tgt, lg, r1 - r0, lg.stride(0), r0, float(g) / N, BLOCK=1024, num_warps=4)
            gh += torch.mm(lg, W, out_dtype=torch.float32)
        return gh.to(h.dtype), None, None, None, None, None


# ---------------------------------------------------------------- Hadamard on tensor cores
def fast_hadamard(had):
    """Replace had.fwd (H(D x)) for bf16 inputs; other dtypes keep the fp32 path."""
    if not had.on:
        return
    orig = had.fwd
    B = had.B
    # one B-wide bf16 mm with fp32 output. A Kronecker split (H_hi (x) H_lo) was measured slower:
    # the op is memory-bound, and the split adds an fp32 round trip (n=9216: 1.07 vs 1.5 ms).
    Hn = (had.H * B ** 0.5).round()                                 # exact +-1
    Hb = Hn.to(torch.bfloat16).contiguous()
    sg = {w: v.to(torch.bfloat16) for w, v in had.signs.items()}   # exact +-1
    c = 1.0 / B ** 0.5

    def blocks(x):  # bf16 (..., n) -> fp32 H-blocks, fp32 accumulate
        return (torch.mm(x.reshape(-1, B), Hb, out_dtype=torch.float32) * c).view(x.shape)

    class _Had(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return blocks(x * sg[x.shape[-1]]).to(x.dtype)

        @staticmethod
        def backward(ctx, gy):  # H symmetric orthogonal: d/dx H(D x) = D H gy (fp32 like the base path's autograd)
            return (blocks(gy.contiguous()) * had.signs[gy.shape[-1]]).to(gy.dtype)

    def fwd(x):
        return _Had.apply(x) if x.dtype == torch.bfloat16 else orig(x)
    had.fwd = fwd


# ---------------------------------------------------------------- enable
def enable(model, spec="all"):
    feats = []
    for f in (f.strip() for f in spec.split(",")):  # "all" expands in place, e.g. "all,int8"
        feats += [a for a in (ALL if f in ("all", "1", "on") else [f] if f else []) if a not in feats]
    for f in feats:
        assert f in FEATURES, f"unknown bonsai_fast feature {f}; have {FEATURES}"
    if "dequant" in feats and "dense_rows" not in _ORIG:
        _ORIG["dense_rows"] = B2.dense_rows
        B2.dense_rows = fast_dense_rows  # _ScaleFn and head_logits look it up at call time
    if "hadamard" in feats:
        fast_hadamard(model.had)
    if "int8" in feats and "_ScaleFn" not in _ORIG:
        _ORIG["_ScaleFn"] = B2._ScaleFn
        B2._ScaleFn = _I8ScaleFn  # Layer.mm looks it up at call time
    if "compile" in feats and "rmsnorm" not in _ORIG:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        for n in ("rmsnorm", "rope", "l2norm"):
            _ORIG[n] = getattr(B2, n)
            setattr(B2, n, torch.compile(_ORIG[n], dynamic=False))
        B2.CHUNK_RULE = torch.compile(B2._delta_rule_fn(), dynamic=False)
    if "fla" in feats:  # after compile: overrides the compiled HF rule
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        except ImportError as e:
            print(f"bonsai_fast: fla not importable ({e}); keeping the HF delta rule")
            feats.remove("fla")
        else:
            def fla_rule(q, k, v, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                         use_qk_l2norm_in_kernel=False):
                return chunk_gated_delta_rule(q, k, v, g, beta, initial_state=initial_state,
                                              output_final_state=output_final_state,
                                              use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
            B2.CHUNK_RULE = fla_rule
    if "head_cache" in feats:
        head = model.head
        assert head.frozen, "head_cache needs a frozen head"
        model.head_dense = B2.dense_rows(head, 0, head.shape[0], torch.bfloat16)
    rows = (lambda r0, r1, dt: model.head_dense[r0:r1]) if "head_cache" in feats else \
        (lambda r0, r1, dt: B2.dense_rows(model.head, r0, r1, dt))
    if "head_cache" in feats:
        def head_logits(h, chunk=32768):
            h = B2.rmsnorm(h, model.out_norm, model.cfg.eps)
            if model.head_fold:
                h = model.had.fwd(h)
            return h @ model.head_dense.t() if h.dtype == torch.bfloat16 else h @ model.head_dense.to(h.dtype).t()
        model.head_logits = head_logits
    if "ce" in feats:
        def ce_loss(h, tgt, chunk=32768, store=None):
            h = B2.rmsnorm(h, model.out_norm, model.cfg.eps)
            if model.head_fold:
                h = model.had.fwd(h)
            h2 = h.reshape(-1, h.shape[-1])
            if store is None:  # bf16 logits of all chunks held through the forward: keep under ~1.5 GB
                store = h2.shape[0] * model.n_vocab * 2 < 1.5 * 2**30
            return _ChunkedCE.apply(h2, tgt.reshape(-1).to(h2.device).contiguous(), rows, model.n_vocab, chunk, store)
        model.ce_loss = ce_loss
    return feats
