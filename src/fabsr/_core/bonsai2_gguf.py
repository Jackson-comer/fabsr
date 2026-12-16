"""Ternary-Bonsai 2 / 2.5 (PrismML GGUF, PTQ1_0, Hadamard-folded Qwen3.5 hybrid) as Fabsr packed layers.

The GGUF stores every projection as PTQ1_0: 128 ternary weights + one fp16 scale per block, i.e. exactly our
2-bit codes + one fp32 scale per 128 inputs (PackedGroupLinear below). The weights are stored "folded":
W_f = W * D * H (D: +-1 signs per input width, H: normalized block Walsh-Hadamard), so every folded matmul reads
H(D x) instead of x. Fabsr flips act on W_f directly (the trit pattern the file holds). The token table is stored
latent (h = D H z after the lookup); Bonsai 2 ties the head to it, Bonsai 2.5 has its own folded output.weight.

  python bonsai2_gguf.py check  --gguf M.gguf --ref ref.bin        # logit parity vs llama-perplexity --kl-divergence-base
  python bonsai2_gguf.py adapt  --gguf M.gguf --train a.npy --val b.npy --layers 4 --steps 150
  python bonsai2_gguf.py selftest                                  # chunked delta rule vs a step-by-step reference

--stream keeps the packed codes in CPU RAM and moves one layer at a time to the GPU (Bonsai 2.5 27B on 8 GB).
Runs go layer by layer over all sequences at once, so each layer is moved to the GPU once per pass.
"""
import argparse
import json
import math
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("BENCH_DIR", os.path.join(HERE, "..", "bench")))
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import packed_ternary as PT
from . import tune

DEV = "cuda"
GROUP = 128
PTQ1_0, F32, F16 = 143, 0, 1
POW3 = (1, 3, 9, 27, 81, 243)


# ---------------------------------------------------------------- GGUF
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_NP = {0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.uint32, 5: np.int32, 6: np.float32, 7: np.bool_,
       10: np.uint64, 11: np.int64, 12: np.float64}


class GGUF:
    """Header + tensor table; tensor bytes are read on demand with plain file reads (no mmap)."""

    def __init__(self, path):
        self.path, self.meta, self.tensors = path, {}, {}
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF", path
            _, nt, nk = struct.unpack("<IQQ", f.read(20))
            for _ in range(nk):
                k = self._str(f)
                self.meta[k] = self._val(f, struct.unpack("<I", f.read(4))[0])
            for _ in range(nt):
                name = self._str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                shape = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                ty, off = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (shape, ty, off)
            a = int(self.meta.get("general.alignment", 32))
            self.base = (f.tell() + a - 1) // a * a

    @staticmethod
    def _str(f):
        return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

    def _val(self, f, t):
        if t in _SCALAR:
            return struct.unpack(_SCALAR[t], f.read(struct.calcsize(_SCALAR[t])))[0]
        if t == 8:
            return self._str(f)
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et in _NP:
                return np.frombuffer(f.read(np.dtype(_NP[et]).itemsize * n), _NP[et]).copy()
            return [self._val(f, et) for _ in range(n)]
        raise ValueError(f"gguf value type {t}")

    def nbytes(self, name):
        shape, ty, _ = self.tensors[name]
        n = int(np.prod(shape))
        return {F32: 4 * n, F16: 2 * n, PTQ1_0: n // GROUP * 28}[ty]

    def raw(self, name):
        with open(self.path, "rb") as f:
            f.seek(self.base + self.tensors[name][2])
            return f.read(self.nbytes(name))

    def f32(self, name):
        shape, ty, _ = self.tensors[name]
        assert ty == F32, (name, ty)
        return torch.from_numpy(np.frombuffer(self.raw(name), np.float32).copy()).view(*reversed(shape))


# ---------------------------------------------------------------- PTQ1_0
def _trits(x, npow):
    """uint8 (nb, c) -> int8 (nb, npow * c), n-major: trit n of byte b is ((b * 3^n mod 256) * 3) >> 8, minus 1."""
    p = torch.tensor(POW3[:npow], device=x.device, dtype=torch.int32)
    q = (x.to(torch.int32)[:, None, :] * p[None, :, None]) & 255
    return (((q * 3) >> 8) - 1).to(torch.int8).flatten(1)


def decode_ptq1(blocks):
    """uint8 (nb, 28) PTQ1_0 blocks -> trits int8 (nb, 128) in ggml dequant order, scales fp32 (nb,)."""
    t = torch.cat([_trits(blocks[:, 0:16], 5), _trits(blocks[:, 16:24], 5), _trits(blocks[:, 24:26], 4)], 1)
    d = blocks[:, 26:28].contiguous().view(torch.float16).float().view(-1)
    return t, d


def _pack_trits(t, npow):
    """int8 (nb, npow * c) n-major trits -> uint8 (nb, c), ggml quantize_row_tq1_0 rule: base-3 digits, first trit most
    significant, a 4-trit group padded with one zero digit, then ceil(v * 256 / 243)."""
    nb = t.shape[0]
    d = (t.to(torch.int32) + 1).view(nb, npow, -1)
    v = torch.zeros_like(d[:, 0])
    for n in range(npow):
        v = v * 3 + d[:, n]
    if npow == 4:
        v = v * 3
    return ((v * 256 + 242) // 243).to(torch.uint8)


def encode_ptq1(t, d):
    """Inverse of decode_ptq1: trits int8 (nb, 128) + scales (nb,) -> uint8 (nb, 28) PTQ1_0 blocks."""
    d16 = d.to(torch.float16).contiguous().view(torch.uint8).view(-1, 2)
    return torch.cat([_pack_trits(t[:, :80], 5), _pack_trits(t[:, 80:120], 5), _pack_trits(t[:, 120:], 4), d16], 1)


def raw_from_packed(codes, s, rows=4096):
    """Fabsr 2-bit codes (n_out, n_in/4) + scales (n_out, n_in/128) -> PTQ1_0 bytes (ggml ne=[n_in, n_out])."""
    n_out = codes.shape[0]
    out = []
    for r in range(0, n_out, rows):
        t = PT.unpack(codes[r:r + rows].to(DEV), torch.float32).to(torch.int8)
        out.append(encode_ptq1(t.view(-1, GROUP), s[r:r + rows].to(DEV).reshape(-1)).cpu())
    return torch.cat(out).numpy().tobytes()


def packed_from_raw(raw, n_in, n_out, dev, store, rows=4096):
    """PTQ1_0 bytes (ggml ne=[n_in, n_out]) -> Fabsr 2-bit codes (n_out, n_in/4) + scales (n_out, n_in/128) on `store`."""
    nbr = n_in // GROUP
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(n_out, nbr * 28)
    codes = torch.empty((n_out, n_in // 4), dtype=torch.uint8, device=store)
    s = torch.empty((n_out, nbr), dtype=torch.float32, device=store)
    for r in range(0, n_out, rows):
        b = buf[r:r + rows].to(dev).view(-1, 28)
        t, d = decode_ptq1(b)
        n = t.shape[0] // nbr
        codes[r:r + n] = PT.pack(t.view(n, n_in)).to(store)
        s[r:r + n] = d.view(n, nbr).to(store)
    return codes, s


class PackedGroupLinear(PT.PackedTLinear):
    """Fabsr 2-bit codes (out, in/4) with one fp32 scale per GROUP inputs (out, in/GROUP); matmuls go through _ScaleFn."""

    def __init__(self, codes, s, shape):
        super().__init__(torch.zeros(1, GROUP), torch.ones(1, 1), "out")  # tiny placeholder, replaced right below
        self.group = GROUP
        self.codes, self.s, self.shape = codes, s, tuple(shape)

    def forward(self, x):
        return _ScaleFn.apply(x, self)


def make_packed(codes, s, shape):
    """PackedGroupLinear around existing codes/scales (no full-size int8 temporary)."""
    return PackedGroupLinear(codes, s, shape)


def dense_rows(mod, r0, r1, dtype):
    """Dequantised rows r0:r1 of a packed layer: bf16/fp32(t * s_fp32), computed in fp32 like ggml."""
    c = mod.codes[r0:r1].to(DEV, non_blocking=True)
    s = mod.s[r0:r1].to(DEV, non_blocking=True)
    W = PT.unpack(c, torch.float32)
    n_in = W.shape[1]
    return W.view(-1, n_in // GROUP, GROUP).mul_(s[:, :, None]).view(-1, n_in).to(dtype)


class _ScaleFn(torch.autograd.Function):
    """y = x @ W^T with W = t * s (scale applied in fp32, rounded once). Backward: grad_x, and the dense weight
    gradient goes to the Fabsr update unless the matrix is frozen."""

    @staticmethod
    def forward(ctx, x, mod):
        ctx.mod = mod
        ctx.save_for_backward(x)
        return F.linear(x, dense_rows(mod, 0, mod.shape[0], x.dtype))

    @staticmethod
    def backward(ctx, gy):
        mod = ctx.mod
        (x,) = ctx.saved_tensors
        W = dense_rows(mod, 0, mod.shape[0], gy.dtype)
        if mod.needs_wgrad():
            PT.mod_update(mod, (gy.reshape(-1, mod.shape[0]).t() @ x.reshape(-1, mod.shape[1])).contiguous())
        return gy @ W, None


# ---------------------------------------------------------------- Hadamard
class Hadamard:
    def __init__(self, g, dev):
        m = g.meta
        self.on = "prism.hadamard.block_size" in m
        if not self.on:
            self.folded, self.inverse, self.tied = set(), set(), False
            return
        assert m["prism.hadamard.transform"] == "normalized-sylvester-walsh-hadamard"
        assert m["prism.hadamard.axis"] == "input-last-dimension"
        assert m.get("prism.hadamard.sign_mode", "explicit") == "explicit"
        self.B = B = int(m["prism.hadamard.block_size"])
        idx = torch.arange(B, device=dev)
        a = idx[:, None] & idx[None, :]
        par = torch.zeros_like(a)
        for b in range(int(math.log2(B))):
            par ^= (a >> b) & 1
        self.H = ((1 - 2 * par).float() / math.sqrt(B)).contiguous()
        vals = torch.from_numpy(np.asarray(m["prism.hadamard.sign_values"], np.float32))
        self.signs, off = {}, 0
        for w in np.asarray(m["prism.hadamard.sign_widths"]).tolist():
            self.signs[int(w)] = vals[off:off + w].to(dev)
            off += w
        assert off == vals.numel()
        self.folded = set(m["prism.hadamard.weight_names"])
        self.inverse = set(m.get("prism.hadamard.inverse_weight_names", []))
        self.tied = bool(m.get("prism.hadamard.tied_output", False))
        self.gdn_v_grouped = bool(m.get("prism.hadamard.gdn_v_grouped", False))

    def _blocks(self, x):
        y = x.float()
        return (y.reshape(*y.shape[:-1], -1, self.B) @ self.H).reshape(y.shape)

    def fwd(self, x):
        """Input of a folded weight: H(D x)."""
        return self._blocks(x.float() * self.signs[x.shape[-1]]).to(x.dtype)

    def inv(self, z):
        """Latent table row -> primal: D (H z)."""
        return (self._blocks(z) * self.signs[z.shape[-1]]).to(z.dtype)


# ---------------------------------------------------------------- model
def rmsnorm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w).to(x.dtype)


def l2norm(x, eps=1e-6):
    xf = x.float()
    return (xf / xf.norm(dim=-1, keepdim=True).clamp_min(eps)).to(x.dtype)


def _delta_rule_fn():
    try:
        import transformers.models.qwen3_next.modeling_qwen3_next as q3n
        f = q3n.torch_chunk_gated_delta_rule
        import inspect
        return inspect.unwrap(f)
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"transformers qwen3_next chunked delta rule not available: {e}")


CHUNK_RULE = None


def delta_rule(q, k, v, g, beta):
    """q, k (B, T, H, dk) already L2-normalised; v (B, T, H, dv); g, beta (B, T, H). Returns (B, T, H, dv)."""
    global CHUNK_RULE
    if CHUNK_RULE is None:
        CHUNK_RULE = _delta_rule_fn()
    o, _ = CHUNK_RULE(q, k, v, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                      use_qk_l2norm_in_kernel=False)
    return o


def delta_rule_ref(q, k, v, g, beta):
    """Step-by-step gated delta rule (ggml semantics): S *= exp(g); S += beta (v - S k) k^T; o = S q / sqrt(dk)."""
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    S = torch.zeros(B, H, dv, dk, device=q.device)
    out = []
    for t in range(T):
        S = S * torch.exp(g[:, t])[:, :, None, None]
        kt, vt = k[:, t], v[:, t]
        d = beta[:, t][:, :, None] * (vt - torch.einsum("bhvk,bhk->bhv", S, kt))
        S = S + d[:, :, :, None] * kt[:, :, None, :]
        out.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t] / math.sqrt(dk)))
    return torch.stack(out, 1)


class Cfg:
    def __init__(self, g):
        m, a = g.meta, g.meta["general.architecture"]
        assert a == "qwen35", f"architecture {a} not supported"
        k = lambda s: m[f"{a}.{s}"]
        self.n_layer, self.d, self.ff = k("block_count"), k("embedding_length"), k("feed_forward_length")
        self.nh, self.nkv, self.hd = k("attention.head_count"), k("attention.head_count_kv"), k("attention.key_length")
        self.eps, self.base, self.n_rot = k("attention.layer_norm_rms_epsilon"), k("rope.freq_base"), k("rope.dimension_count")
        self.conv, self.dk, self.nk, self.nv = k("ssm.conv_kernel"), k("ssm.state_size"), k("ssm.group_count"), k("ssm.time_step_rank")
        self.inner, self.interval = k("ssm.inner_size"), m.get(f"{a}.full_attention_interval", 4)
        self.dv = self.inner // self.nv
        secs = list(np.asarray(m.get(f"{a}.rope.dimension_sections", [0, 0, 0, 0])))
        assert sum(secs) * 2 == self.n_rot or sum(secs) == 0, secs  # text-only: every section sees the same position


class Layer(nn.Module):
    def __init__(self, g, il, cfg, had, store):
        super().__init__()
        self.cfg, self.had, self.il = cfg, had, il
        self.recr = (il + 1) % cfg.interval != 0
        p = f"blk.{il}."
        self.lin = {}
        names = (["attn_qkv", "attn_gate", "ssm_out"] if self.recr else ["attn_q", "attn_k", "attn_v", "attn_output"]) + \
                ["ffn_gate", "ffn_up", "ffn_down"]
        for n in names:
            shape, ty, _ = g.tensors[p + n + ".weight"]
            assert ty == PTQ1_0, (p + n, ty)
            codes, s = packed_from_raw(g.raw(p + n + ".weight"), shape[0], shape[1], DEV, store)
            mod = make_packed(codes, s, (shape[1], shape[0]))
            mod.fold = (p + n + ".weight") in had.folded
            mod.name = p + n
            self.lin[n] = mod
            self.add_module(n, mod)
        f32 = ["attn_norm.weight", "post_attention_norm.weight"]
        f32 += (["ssm_a", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight"]
                if self.recr else ["attn_q_norm.weight", "attn_k_norm.weight"])
        for n in f32:
            self.register_buffer(n.replace(".", "_"), g.f32(p + n).to(store))

    def packed(self):
        return list(self.lin.values())

    def mm(self, n, x, xt=None):
        mod = self.lin[n]
        if mod.fold:
            if xt is None:
                xt = self.had.fwd(self._perm(x) if n == "ssm_out" else x)
            x = xt
        return _ScaleFn.apply(x, mod)

    def _perm(self, x):
        c = self.cfg
        rep = c.nv // c.nk
        if not (self.had.gdn_v_grouped and rep > 1):
            return x
        # ggml: tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order (torch dims reversed)
        return x.reshape(*x.shape[:-1], rep, c.nk, c.dv).transpose(-3, -2).reshape(x.shape)

    def _shared(self, x, names):
        return self.had.fwd(x) if all(self.lin[n].fold for n in names) else None

    def forward(self, x, cos, sin):
        c = self.cfg
        h = rmsnorm(x, self.attn_norm_weight, c.eps)
        x = x + (self.gdn(h) if self.recr else self.attn(h, cos, sin))
        h = rmsnorm(x, self.post_attention_norm_weight, c.eps)
        xt = self._shared(h, ["ffn_gate", "ffn_up"])
        a = F.silu(self.mm("ffn_gate", h, xt)) * self.mm("ffn_up", h, xt)
        return x + self.mm("ffn_down", a)

    def attn(self, x, cos, sin):
        c = self.cfg
        B, T, _ = x.shape
        xt = self._shared(x, ["attn_q", "attn_k", "attn_v"])
        qg = self.mm("attn_q", x, xt).view(B, T, c.nh, 2 * c.hd)
        q, gate = qg[..., :c.hd], qg[..., c.hd:]
        q = rmsnorm(q, self.attn_q_norm_weight, c.eps)
        k = rmsnorm(self.mm("attn_k", x, xt).view(B, T, c.nkv, c.hd), self.attn_k_norm_weight, c.eps)
        v = self.mm("attn_v", x, xt).view(B, T, c.nkv, c.hd)
        q, k = rope(q, cos, sin, c.n_rot), rope(k, cos, sin, c.n_rot)
        r = c.nh // c.nkv
        k, v = k.repeat_interleave(r, 2), v.repeat_interleave(r, 2)   # ggml broadcast: q head h reads kv head h // r
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
                                           scale=1.0 / math.sqrt(c.hd))
        o = o.transpose(1, 2).reshape(B, T, c.nh * c.hd) * torch.sigmoid(gate.reshape(B, T, c.nh * c.hd))
        return self.mm("attn_output", o)

    def gdn(self, x):
        c = self.cfg
        B, T, _ = x.shape
        xt = self._shared(x, ["attn_qkv", "attn_gate"])
        qkv = self.mm("attn_qkv", x, xt)
        z = self.mm("attn_gate", x, xt).view(B, T, c.nv, c.dv)
        xf = x.float()
        beta = torch.sigmoid(F.linear(xf, self.ssm_beta_weight))
        gdec = F.softplus(F.linear(xf, self.ssm_alpha_weight) + self.ssm_dt_bias) * self.ssm_a
        C = qkv.shape[-1]
        cv = F.conv1d(F.pad(qkv.transpose(1, 2), (c.conv - 1, 0)), self.ssm_conv1d_weight.to(qkv.dtype)[:, None, :],
                      groups=C)
        cv = F.silu(cv).transpose(1, 2)
        kd = c.nk * c.dk
        q = l2norm(cv[..., :kd].reshape(B, T, c.nk, c.dk))
        k = l2norm(cv[..., kd:2 * kd].reshape(B, T, c.nk, c.dk))
        v = cv[..., 2 * kd:].reshape(B, T, c.nv, c.dv)
        rep = c.nv // c.nk
        if rep > 1:  # ggml_repeat_4d tiles: v head h reads k head h % nk
            q, k = q.repeat(1, 1, rep, 1), k.repeat(1, 1, rep, 1)
        o = delta_rule(q, k, v, gdec, beta).to(x.dtype)
        o = (rmsnorm(o, self.ssm_norm_weight, c.eps).float() * F.silu(z.float())).to(x.dtype)
        return self.mm("ssm_out", o.reshape(B, T, c.nv * c.dv))


def rope_tables(T, cfg, dev):
    inv = cfg.base ** (-torch.arange(0, cfg.n_rot, 2, device=dev, dtype=torch.float64) / cfg.n_rot)
    ang = torch.arange(T, device=dev, dtype=torch.float64)[:, None] * inv[None]
    return ang.cos().float(), ang.sin().float()


def rope(x, cos, sin, n_rot):
    """NEOX rotation of the first n_rot dims: pairs (i, i + n_rot/2)."""
    h = n_rot // 2
    xf = x.float()
    x1, x2 = xf[..., :h], xf[..., h:n_rot]
    cs, sn = cos[None, :, None, :], sin[None, :, None, :]
    r = torch.cat([x1 * cs - x2 * sn, x2 * cs + x1 * sn, xf[..., n_rot:]], -1)
    return r.to(x.dtype)


class Bonsai2(nn.Module):
    def __init__(self, path, stream=False):
        super().__init__()
        t0 = time.time()
        g = self.g = GGUF(path)
        self.cfg = Cfg(g)
        self.had = Hadamard(g, DEV)
        self.store = "cpu" if stream else DEV
        layers = []
        for il in range(self.cfg.n_layer):
            layers.append(Layer(g, il, self.cfg, self.had, self.store))
            if stream:
                for mod in layers[-1].packed():
                    try:
                        mod.codes, mod.s = mod.codes.pin_memory(), mod.s.pin_memory()
                    except RuntimeError:  # pinned pool exhausted: plain pageable memory still works, just slower copies
                        pass
        self.layers = nn.ModuleList(layers)
        self.out_norm = g.f32("output_norm.weight").to(DEV)
        # embedding: decode rows on demand from the raw PTQ1_0 table (kept in CPU RAM)
        shape, ty, _ = g.tensors["token_embd.weight"]
        assert ty == PTQ1_0
        self.n_vocab = shape[1]
        self.emb_raw = torch.frombuffer(bytearray(g.raw("token_embd.weight")), dtype=torch.uint8).view(shape[1], -1)
        self.emb_latent = "token_embd.weight" in self.had.inverse
        head = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
        hs = g.tensors[head][0]
        codes, s = packed_from_raw(g.raw(head), hs[0], hs[1], DEV, DEV)
        self.head = make_packed(codes, s, (hs[1], hs[0]))
        self.head.frozen = True
        self.head_fold = head in self.had.folded or (head == "token_embd.weight" and self.had.tied)
        for L in self.layers:
            for mod in L.packed():
                mod.frozen = True
        print(f"loaded {os.path.basename(path)}: {self.cfg.n_layer} layers, d={self.cfg.d}, vocab {self.n_vocab}, "
              f"hadamard B={getattr(self.had, 'B', None)} tied={self.had.tied} head={head} | "
              f"{time.time() - t0:.0f}s | GPU {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)

    def embed(self, ids, dtype):
        rows = self.emb_raw[ids.reshape(-1).cpu()].to(DEV)
        t, d = decode_ptq1(rows.view(-1, 28))
        z = (t.float().view(-1, GROUP) * d[:, None]).view(*ids.shape, -1)
        return (self.had.inv(z) if self.emb_latent else z).to(dtype)

    def layer_to(self, L, dev):
        if self.store == "cpu":
            for mod in L.packed():
                if not hasattr(mod, "cpu_codes"):
                    mod.cpu_codes, mod.cpu_s = mod.codes, mod.s
                if dev == "cpu":
                    mod.codes, mod.s = mod.cpu_codes, mod.cpu_s
                else:
                    mod.codes, mod.s = mod.cpu_codes.to(dev, non_blocking=True), mod.cpu_s.to(dev, non_blocking=True)
            for n, b in L.named_buffers(recurse=False):
                setattr(L, n, b.to(dev))

    def head_logits(self, h, chunk=32768):
        """Final norm + LM head (vocab in chunks; dense rows recomputed in backward so the full matrix never lives)."""
        h = rmsnorm(h, self.out_norm, self.cfg.eps)
        if self.head_fold:
            h = self.had.fwd(h)

        def part(x, r0, r1):
            return x @ dense_rows(self.head, r0, r1, x.dtype).t()

        outs = []
        for r0 in range(0, self.n_vocab, chunk):
            r1 = min(self.n_vocab, r0 + chunk)
            outs.append(checkpoint(part, h, r0, r1, use_reentrant=False) if torch.is_grad_enabled() else part(h, r0, r1))
        return torch.cat(outs, -1)

    @torch.no_grad()
    def run_layers(self, hs, lo, hi, dtype, batch=4, log_every=0):
        """hs: list of (T, d) hidden states (CPU or GPU). Layer-major: each layer visits the GPU once."""
        T = max(h.shape[0] for h in hs)
        cos, sin = rope_tables(T, self.cfg, DEV)
        t0 = time.time()
        for il in range(lo, hi):
            L = self.layers[il]
            self.layer_to(L, DEV)
            for i in range(0, len(hs), batch):
                x = torch.stack([h.to(DEV) for h in hs[i:i + batch]]).to(dtype)
                y = L(x, cos[:x.shape[1]], sin[:x.shape[1]])
                for j in range(y.shape[0]):
                    hs[i + j] = y[j].to(hs[i + j].device)
            if self.store == "cpu":
                self.layer_to(L, "cpu")
            if log_every and (il + 1) % log_every == 0:
                print(f"  layer {il + 1}/{hi} [{time.time() - t0:.0f}s]", flush=True)
        return hs


# ---------------------------------------------------------------- parity vs llama.cpp
def read_kl_base(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx, n_vocab, n_chunk = struct.unpack("<iii", f.read(12))
        toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), np.int32).reshape(n_chunk, n_ctx).copy()
        nv = 2 * ((n_vocab + 1) // 2) + 4
        first = n_ctx // 2
        rows = n_ctx - 1 - first
        chunks = []
        for _ in range(n_chunk):
            raw = np.frombuffer(f.read(2 * rows * nv), np.uint16).reshape(rows, nv)
            chunks.append(raw.copy())
    return n_ctx, n_vocab, toks, chunks, first


def decode_logprobs(raw, n_vocab):
    """Rows of llama-perplexity uint16 log-probs -> fp32 log-probs (entries > 16 nats below max are clamped)."""
    hdr = torch.from_numpy(raw[:, :4].copy()).contiguous().view(torch.float32)  # (rows, 2): scale, min_log_prob
    q = torch.from_numpy(raw[:, 4:4 + n_vocab].astype(np.float32))
    return hdr[:, 1:2] + hdr[:, 0:1] * q


def set_fabsr(rate, every=4, gamma=0.025, beta2v=0.01):
    """Fabsr settings for the Bonsai runs (process-global optimizer state, fresh on every call). Defaults are the tuned
    Falcon-E values; second-moment rate beta2v 0.999 made the 4B runs noisy."""
    tune.STATE.clear(); tune.VFAC.clear(); tune.V2.clear(); tune.LAYER_IDS.clear()
    tune.CTL.update(rule="quantile", fused=True, vfac=True, secmom=False, movable_q=True, m_sr=True, every=every, gamma=gamma,
                    beta2v=beta2v, rate=rate, m_dtype=torch.bfloat16, flip_start=0, score_floor=0.0, own_rng=True, sr_seed=0,
                    step=0, rownorm=False, diag=False, flips=torch.zeros((), device=DEV, dtype=torch.int64))
    return tune


def export_gguf(model, dst, only_trained=True):
    """Write a copy of the source GGUF with the current ternary codes (and scales) of every packed layer patched in.
    Same tensor table, metadata and byte layout, so llama.cpp loads it like the original."""
    import shutil
    src = model.g
    t0 = time.time()
    shutil.copyfile(src.path, dst)
    n = 0
    with open(dst, "r+b") as f:
        for L in model.layers:
            for mod in L.packed():
                if only_trained and mod.frozen:
                    continue
                codes = getattr(mod, "cpu_codes", None) if mod.codes is None else mod.codes
                s = getattr(mod, "cpu_s", None) if mod.s is None else mod.s
                if codes is None:
                    continue
                name = mod.name + ".weight"
                raw = raw_from_packed(codes, s)
                assert len(raw) == src.nbytes(name), (name, len(raw), src.nbytes(name))
                f.seek(src.base + src.tensors[name][2])
                f.write(raw)
                n += 1
    print(f"exported {n} trained matrices -> {dst} ({time.time() - t0:.0f}s)", flush=True)


def info(args):
    """What the parser finds in a GGUF: architecture, sizes, layer pattern, tensor types, folding, head."""
    g = GGUF(args.gguf)
    m, a = g.meta, g.meta.get("general.architecture")
    types = {}
    for _, (shape, ty, _) in g.tensors.items():
        types[ty] = types.get(ty, 0) + int(np.prod(shape))
    names = {PTQ1_0: "PTQ1_0", F32: "F32", F16: "F16"}
    res = dict(file=os.path.basename(args.gguf), arch=a, name=m.get("general.name"),
               tensor_types={names.get(k, f"type{k}"): v for k, v in sorted(types.items())})
    if a == "qwen35":
        cfg = Cfg(g)
        res.update(layers=cfg.n_layer, d=cfg.d, ff=cfg.ff, heads=cfg.nh, kv_heads=cfg.nkv, head_dim=cfg.hd,
                   full_attention_every=cfg.interval, gdn_heads_k=cfg.nk, gdn_heads_v=cfg.nv, gdn_dk=cfg.dk, gdn_dv=cfg.dv,
                   vocab=g.tensors["token_embd.weight"][0][1], tied_head="output.weight" not in g.tensors,
                   hadamard_block=m.get("prism.hadamard.block_size"),
                   ternary_params=sum(int(np.prod(s)) for n, (s, t, _) in g.tensors.items() if t == PTQ1_0 and n.startswith("blk.")))
    res["supported"] = a == "qwen35" and set(types) <= {PTQ1_0, F32, F16}
    print(json.dumps(res, indent=1), flush=True)


def roundtrip(args):
    """decode -> encode every PTQ1_0 tensor of the file and compare bytes: proves the exporter writes what llama.cpp reads."""
    g = GGUF(args.gguf)
    bad, n, t0 = 0, 0, time.time()
    for name, (shape, ty, _) in g.tensors.items():
        if ty != PTQ1_0:
            continue
        raw = g.raw(name)
        if name == "token_embd.weight" or not args.full:  # every byte through the block codec (fast path)
            allb = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, 28)
            ok = True
            for c0 in range(0, allb.shape[0], 1 << 20):
                b = allb[c0:c0 + (1 << 20)].to(DEV)
                t, d = decode_ptq1(b)
                ok &= bool((encode_ptq1(t, d) == b).all())
        else:  # through the training representation: 2-bit codes + fp32 scales and back
            codes, s = packed_from_raw(raw, shape[0], shape[1], DEV, DEV)
            ok = raw_from_packed(codes, s) == raw
        bad += not ok
        n += 1
        if not ok:
            print(f"MISMATCH {name}", flush=True)
    print(f"roundtrip ({'via 2-bit codes' if args.full else 'block codec'}): {n - bad}/{n} PTQ1_0 tensors byte-identical "
          f"({time.time() - t0:.0f}s)", flush=True)


def enable_fast(model, spec):
    """Turn on bonsai_fast features ('all', 'all,int8', 'dequant,ce', ...); '' keeps the plain path. Returns the list enabled."""
    if not spec:
        return []
    import sys
    # run as a script this module is __main__; without the alias bonsai_fast would import and patch a second copy
    sys.modules.setdefault("bonsai2_gguf", sys.modules[__name__])
    from . import bonsai_fast
    assert bonsai_fast.B2 is sys.modules[__name__], "bonsai_fast patched a different bonsai2_gguf module"
    feats = bonsai_fast.enable(model, spec)
    print(f"bonsai_fast: {','.join(feats)}", flush=True)
    return feats


def check(args):
    model = Bonsai2(args.gguf, args.stream)
    fast = enable_fast(model, args.fast)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    n_ctx, n_vocab, toks, chunks, first = read_kl_base(args.ref)
    if args.chunks:
        toks, chunks = toks[:args.chunks], chunks[:args.chunks]
    assert n_vocab == model.n_vocab, (n_vocab, model.n_vocab)
    print(f"reference: {len(chunks)} chunks x {n_ctx} tokens, scoring positions {first}..{n_ctx - 2}", flush=True)
    t0 = time.time()
    ids = torch.from_numpy(toks).long()
    hs = [model.embed(ids[i], dtype) for i in range(len(toks))]
    hs = model.run_layers(hs, 0, model.cfg.n_layer, dtype, batch=args.batch, log_every=8)
    print(f"forward done in {time.time() - t0:.0f}s", flush=True)
    kls, agree, nll_ref, nll_me, cnt = [], 0, 0.0, 0.0, 0
    with torch.no_grad():
        for i, raw in enumerate(chunks):
            lp_me = F.log_softmax(model.head_logits(hs[i][first:n_ctx - 1].to(dtype)).float(), -1).cpu()
            lp_ref = decode_logprobs(raw, n_vocab)
            tgt = torch.from_numpy(toks[i, first + 1:n_ctx]).long()
            lr = lp_ref  # scored exactly like llama-perplexity: stored log-probs as-is, terms <= -16 nats skipped
            kls.append(torch.where(lr > -16, lr.exp() * (lr - lp_me), torch.zeros_like(lr)).sum(-1))
            agree += int((lp_me.argmax(-1) == lp_ref.argmax(-1)).sum())
            nll_ref += float(-lr.gather(1, tgt[:, None]).sum())
            nll_me += float(-lp_me.gather(1, tgt[:, None]).sum())
            cnt += tgt.numel()
    kl = torch.cat(kls)
    res = dict(model=os.path.basename(args.gguf), dtype=args.dtype, fast=fast, tokens=cnt, kl_mean=float(kl.mean()),
               kl_p99=float(kl.quantile(0.99)), kl_max=float(kl.max()), top1_agree=agree / cnt,
               ppl_llamacpp=math.exp(nll_ref / cnt), ppl_torch=math.exp(nll_me / cnt))
    print(json.dumps(res, indent=1), flush=True)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")


# ---------------------------------------------------------------- adaptation (Fabsr flips on the last layers)
def windows(path, T, n, rng=None):
    a = np.load(path).astype(np.int64)
    if rng is None:  # fixed, non-overlapping, evenly spaced
        starts = np.linspace(0, len(a) - T - 1, n).astype(np.int64)
    else:
        starts = rng.integers(0, len(a) - T - 1, n)
    return [torch.from_numpy(a[s:s + T + 1]) for s in starts]


def adapt(args):
    torch.manual_seed(0)
    model = Bonsai2(args.gguf, args.stream)
    fast = enable_fast(model, args.fast)
    cfg, dtype = model.cfg, torch.bfloat16
    lo = 0 if str(args.layers) == "all" else cfg.n_layer - int(args.layers)
    assert 0 <= lo < cfg.n_layer, (args.layers, cfg.n_layer)
    rng = np.random.default_rng(0)
    val = windows(args.val, args.window, args.val_windows)
    train = windows(args.train, args.window, args.train_windows, rng)
    print(f"train {len(train)} x {args.window} (from {args.train}), held-out {len(val)} x {args.window} (from {args.val}); "
          f"training layers {lo}..{cfg.n_layer - 1} with Fabsr flips, everything else frozen", flush=True)

    # frozen prefix once (layer-major), cached in CPU RAM
    t0 = time.time()
    allw = val + train
    key = dict(gguf=os.path.basename(args.gguf), lo=lo, window=args.window, n=len(allw), train=args.train, val=args.val,
               train_windows=args.train_windows, val_windows=args.val_windows)
    cached = torch.load(args.prefix_cache) if args.prefix_cache and os.path.exists(args.prefix_cache) else None
    if cached is not None and cached["key"] == key:
        hs = list(cached["hs"].unbind(0))
        print(f"prefix loaded from {args.prefix_cache}", flush=True)
    else:
        hs = [model.embed(w[:-1][None].to(DEV), dtype)[0].cpu() for w in allw]
        hs = model.run_layers(hs, 0, lo, dtype, batch=args.batch, log_every=8)
        if args.prefix_cache:
            torch.save(dict(key=key, hs=torch.stack(hs)), args.prefix_cache)
    hv, ht = hs[:len(val)], hs[len(val):]
    print(f"prefix cached for {len(allw)} windows in {time.time() - t0:.0f}s", flush=True)
    if model.store == "cpu":  # stream mode: the frozen prefix layers are done, drop their CPU codes (27B: ~7 GB RAM)
        for L in model.layers[:lo]:
            for mod in L.packed():
                mod.codes = mod.s = mod.cpu_codes = mod.cpu_s = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    suffix = model.layers[lo:]
    for L in suffix:
        model.layer_to(L, DEV)  # resident for training (stream mode: copies on GPU)
        for mod in L.packed():
            mod.frozen = False
    n_train = sum(int(np.prod(m.shape)) for L in suffix for m in L.packed())
    cos, sin = rope_tables(args.window, cfg, DEV)

    def suffix_fwd(x):
        for L in suffix:
            x = checkpoint(L, x, cos, sin, use_reentrant=False) if torch.is_grad_enabled() else L(x, cos, sin)
        return x

    def ce(h, w):
        if hasattr(model, "ce_loss"):  # bonsai_fast "ce": chunked, no full fp32 logits
            return model.ce_loss(suffix_fwd(h), w[:, 1:], store=None if torch.is_grad_enabled() else False)
        logits = model.head_logits(suffix_fwd(h))
        return F.cross_entropy(logits.float().view(-1, model.n_vocab), w[:, 1:].reshape(-1).to(DEV))

    @torch.no_grad()
    def held_out():
        tot = 0.0  # one window at a time: full-vocab fp32 logits are ~0.5 GB per window
        for i in range(len(hv)):
            tot += ce(hv[i][None].to(DEV, dtype), val[i][None]).item()
        return tot / len(hv)

    mods = [m for L in suffix for m in L.packed()]
    codes0 = [m.codes.clone() for m in mods]
    base = held_out()
    print(f"step    0 | held-out CE {base:.4f} (ppl {math.exp(base):.2f}) | trainable ternary {n_train / 1e6:.0f}M", flush=True)

    def batch(step):
        idx = [order[(step * args.micro + j) % len(ht)] for j in range(args.micro)]
        return torch.stack([ht[i] for i in idx]).to(DEV, dtype).requires_grad_(True), torch.stack([train[i] for i in idx])

    order = rng.permutation(len(ht))
    if args.probe:
        probe_direction(mods, codes0, ce, batch(0), PT)
        for m, c in zip(mods, codes0):
            m.codes.copy_(c)
    for rate in [float(r) for r in str(args.rate).replace(",", ":").split(":")]:
        for m, c in zip(mods, codes0):  # every config starts from the file's codes with fresh optimizer state
            m.codes.copy_(c)
            m.m = m.vstate = m.layer = None
        set_fabsr(rate, every=args.every, gamma=args.gamma, beta2v=args.beta2v)
        print(f"--- rate {rate:g} gamma {args.gamma:g} beta2v {args.beta2v:g} every {args.every}", flush=True)
        log = [dict(step=0, val=base)]
        t0, run = time.time(), 0.0
        for step in range(1, args.steps + 1):
            r = rate if args.rate_end is None else rate + (args.rate_end - rate) * (step - 1) / max(1, args.steps - 1)
            tune.CTL["step"], tune.CTL["rate"] = step, r
            h, w = batch(step)
            loss = ce(h, w)
            loss.backward()
            run += loss.item()
            if step % args.eval_every == 0 or step == args.steps:
                v = held_out()
                flips = float(tune.CTL["flips"]) / n_train
                print(f"step {step:4d} | train CE {run / args.eval_every:.4f} | held-out CE {v:.4f} (ppl {math.exp(v):.2f}) | "
                      f"flipped {flips * 100:.2f}% | {time.time() - t0:.0f}s | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                      flush=True)
                log.append(dict(step=step, train=run / args.eval_every, val=v, flips=flips, sec=time.time() - t0))
                run = 0.0
        res = dict(model=os.path.basename(args.gguf), fast=fast, layers=args.layers, rate=rate, rate_end=args.rate_end, gamma=args.gamma, beta2v=args.beta2v,
                   every=args.every, steps=args.steps, window=args.window, micro=args.micro, val_before=base,
                   val_after=log[-1]["val"], val_best=min(r["val"] for r in log), log=log)
        print(f"held-out CE {base:.4f} -> {res['val_after']:.4f} (best {res['val_best']:.4f})", flush=True)
        if args.out:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
    if args.save:  # the last config's trained codes, written back into a PTQ1_0 GGUF that llama.cpp runs
        export_gguf(model, args.save)


def probe_direction(mods, codes0, ce, hw, PT):
    """Is the weight gradient pointing the right way? Capture gW for every trained matrix on one batch, then step each
    matrix's k largest |gW| entries one notch against the gradient (where the trit allows) and re-measure the same batch.
    A correct gradient makes small k lower the loss; a sign or layout bug makes it rise."""
    h, w = hw
    grads = {}
    real = PT.mod_update
    PT.mod_update = lambda mod, g: grads.__setitem__(id(mod), g.to(torch.bfloat16))
    try:
        loss0 = ce(h, w)
        loss0.backward()
    finally:
        PT.mod_update = real
    loss0 = loss0.item()
    with torch.no_grad():
        for k in (100, 1000, 10000):
            for m in mods:
                g = grads[id(m)]
                t = PT.unpack(m.codes, torch.float32)
                step = -torch.sign(g)
                ok = (t + step).abs() <= 1
                score = (g.abs() * ok).view(-1)
                top = score.topk(k).indices
                tv = t.view(-1)
                tv[top] = tv[top] + step.view(-1)[top]
                m.codes.copy_(PT.pack(t))
            l1 = ce(h.detach(), w).item()
            print(f"probe: {k:6d} flips per matrix against the gradient -> same-batch CE {loss0:.4f} -> {l1:.4f} "
                  f"({'down: direction OK' if l1 < loss0 else 'UP'})", flush=True)
            for m, c in zip(mods, codes0):
                m.codes.copy_(c)
            for m in mods:  # control: same count, WITH the gradient
                g = grads[id(m)]
                t = PT.unpack(m.codes, torch.float32)
                step = torch.sign(g)
                ok = (t + step).abs() <= 1
                top = (g.abs() * ok).view(-1).topk(k).indices
                tv = t.view(-1)
                tv[top] = tv[top] + step.view(-1)[top]
                m.codes.copy_(PT.pack(t))
            l2 = ce(h.detach(), w).item()
            print(f"probe: {k:6d} flips per matrix WITH the gradient (control) -> same-batch CE {l2:.4f}", flush=True)
            for m, c in zip(mods, codes0):
                m.codes.copy_(c)


def selftest(args):
    torch.manual_seed(0)
    B, T, H, dk, dv = 2, 150, 4, 32, 32
    q = l2norm(torch.randn(B, T, H, dk, device=DEV))
    k = l2norm(torch.randn(B, T, H, dk, device=DEV))
    v = torch.randn(B, T, H, dv, device=DEV)
    g = -F.softplus(torch.randn(B, T, H, device=DEV))
    beta = torch.sigmoid(torch.randn(B, T, H, device=DEV))
    a, b = delta_rule(q, k, v, g, beta).float(), delta_rule_ref(q, k, v, g, beta)
    print(f"chunked vs step-by-step delta rule: max abs diff {(a - b).abs().max().item():.2e} "
          f"(ref max {b.abs().max().item():.2f})", flush=True)
    # PTQ1_0 decoder vs a scalar transcription of dequantize_row_ptq1_0
    blk = torch.randint(0, 243, (3, 28), dtype=torch.uint8)
    blk[:, 24:26] = torch.randint(0, 81, (3, 2), dtype=torch.uint8)
    blk[:, 26:28] = torch.tensor([0x00, 0x3c], dtype=torch.uint8)  # fp16 1.0
    t, _ = decode_ptq1(blk.to(DEV))
    ref = []
    for i in range(3):
        y, qs, qh = [], blk[i, :24].tolist(), blk[i, 24:26].tolist()
        j = 0
        for c in (32, 16, 8):
            while j + c <= 24:
                for n in range(5):
                    for m in range(c):
                        y.append(((((qs[j + m] * POW3[n]) & 255) * 3) >> 8) - 1)
                j += c
        for n in range(4):
            for h in range(2):
                y.append(((((qh[h] * POW3[n]) & 255) * 3) >> 8) - 1)
        ref.append(y)
    print(f"PTQ1_0 decoder matches the ggml loop: {bool((t.cpu() == torch.tensor(ref, dtype=torch.int8)).all())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--gguf", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    c.add_argument("--chunks", type=int, default=0)
    c.add_argument("--batch", type=int, default=2)
    c.add_argument("--stream", action="store_true")
    c.add_argument("--out", default=None)
    fast_help = "bonsai_fast features, e.g. 'all' or 'all,int8' (default: none, the plain path)"
    c.add_argument("--fast", default="", help=fast_help)
    a = sub.add_parser("adapt")
    a.add_argument("--gguf", required=True)
    a.add_argument("--train", required=True)
    a.add_argument("--val", required=True)
    a.add_argument("--layers", default="4", help="train the last N layers, or 'all' for every layer (embedding table stays frozen)")
    a.add_argument("--save", default=None, help="write the trained model as a PTQ1_0 GGUF (same layout as the input)")
    a.add_argument("--steps", type=int, default=150)
    a.add_argument("--rate", default="1.5e-5", help="flip rate; a:b:c (or a,b,c) runs a sweep, each from the file's codes. "
                   "4B, last 4 layers, 1k-token batches, 150 steps: 1.5e-5 -> held-out CE 2.195 -> 1.845, 5e-6 -> 1.911, "
                   "both monotonic; 2e-4 wrecks it in 25 steps")
    a.add_argument("--rate-end", type=float, default=None, help="decay the flip rate linearly to this by the last step "
                   "(falcon_sft used 1.5e-5 -> 2e-6; the full 27B diverges after ~75 steps at a constant 1.5e-5)")
    a.add_argument("--gamma", type=float, default=0.025, help="momentum EMA rate (tuned Falcon-E value)")
    a.add_argument("--beta2v", type=float, default=0.01, help="second-moment EMA rate (tuned Falcon-E value; 0.999 is noisy here)")
    a.add_argument("--probe", action="store_true", help="first check the gradient direction with greedy flips on one batch")
    a.add_argument("--every", type=int, default=4)
    a.add_argument("--window", type=int, default=512)
    a.add_argument("--micro", type=int, default=2)
    a.add_argument("--train-windows", type=int, default=256)
    a.add_argument("--val-windows", type=int, default=32)
    a.add_argument("--eval-every", type=int, default=25)
    a.add_argument("--batch", type=int, default=4)
    a.add_argument("--stream", action="store_true")
    a.add_argument("--prefix-cache", default=None, help="save/load the frozen-prefix hidden states here (27B prefix takes ~12 min)")
    a.add_argument("--out", default=None)
    a.add_argument("--fast", default="", help=fast_help)
    sub.add_parser("selftest")
    i = sub.add_parser("info", help="print what the parser finds in a GGUF and whether it is supported")
    i.add_argument("--gguf", required=True)
    r = sub.add_parser("roundtrip", help="decode + re-encode every PTQ1_0 tensor and compare bytes with the file")
    r.add_argument("--gguf", required=True)
    r.add_argument("--full", action="store_true", help="go through the 2-bit training codes (slower) instead of the block codec")
    args = ap.parse_args()
    {"check": check, "adapt": adapt, "selftest": selftest, "info": info, "roundtrip": roundtrip}[args.cmd](args)


if __name__ == "__main__":
    main()
