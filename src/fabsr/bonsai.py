"""PrismML Ternary-Bonsai 2 / 2.5 (PTQ1_0 GGUF) in fabsr: load the file as 2-bit packed layers, check it against llama.cpp,
adapt the last layers with Fabsr flips, and benchmark.

    python -m fabsr.bonsai selftest                                                   # delta rule + PTQ1_0 decoder checks
    python -m fabsr.bonsai check --gguf M.gguf --ref ref.bin --fast all               # KL vs llama-perplexity --kl-divergence-base
    python -m fabsr.bonsai adapt --gguf M.gguf --train train.npy --val val.npy --layers 4 --steps 150 --fast all
    python -m fabsr.bonsai bench --gguf M.gguf --data train.npy --mode train --layers 4 --fast all,int8
    python -m fabsr.bonsai adapt ... --stream --layers 1                                # 27B on an 8 GB GPU: codes stay in CPU RAM
    python -m fabsr.bonsai adapt ... --layers all --save trained.gguf                   # full training, export a llama.cpp GGUF
    python -m fabsr.bonsai info --gguf M.gguf                                           # parsed config as JSON (any size)
    python -m fabsr.bonsai roundtrip --gguf M.gguf [--full]                             # decode + re-encode, byte-exact check

--fast: 'all' = dequant, ce, hadamard, compile, fla (same results up to summation order); 'all,int8' also runs the forward
matmuls on int8 tensor cores (moves numerics slightly). Default is the plain path. Token files are int .npy arrays made with
the model's own tokenizer (examples/bonsai_tokenize.py).

From Python:

    from fabsr import bonsai
    model = bonsai.load("Ternary-Bonsai-2-4B-PTQ1_0.gguf", fast="all")
    tune = bonsai.set_fabsr(1.5e-5)          # then unfreeze layers (mod.frozen = False) and call loss.backward()
"""
import sys

from .api import _core

__all__ = ["load", "set_fabsr", "save", "main"]


def load(path, *, stream=False, fast=""):
    """Load a Ternary-Bonsai 2 / 2.5 GGUF. Every packed layer starts frozen; set `mod.frozen = False` on the ones to train
    (`model.layers[i].packed()`). stream=True keeps the codes in CPU RAM (move a layer with `model.layer_to(L, "cuda")`)."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("fabsr needs a CUDA GPU (the update kernels are Triton)")
    B2 = _core("bonsai2_gguf")
    model = B2.Bonsai2(path, stream)
    model.fast = B2.enable_fast(model, fast)
    return model


def set_fabsr(rate=1.5e-5, *, every=4, gamma=0.025, beta2v=0.01):
    """Reset the (process-global) Fabsr state with these settings and return the settings module; set
    `tune.CTL["step"]` (1-based) and `tune.CTL["rate"]` before each backward."""
    return _core("bonsai2_gguf").set_fabsr(rate, every=every, gamma=gamma, beta2v=beta2v)


def save(model, path):
    """Write a llama.cpp-loadable GGUF: a copy of the source file with every unfrozen packed matrix re-encoded as PTQ1_0
    in place (same layout and metadata)."""
    _core("bonsai2_gguf").export_gguf(model, path)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["bench"]:
        mod, argv = _core("bonsai_bench"), argv[1:]
    else:
        mod = _core("bonsai2_gguf")
    old = sys.argv
    sys.argv = ["python -m fabsr.bonsai" + (" bench" if mod.__name__.endswith("bonsai_bench") else "")] + argv
    try:
        mod.main()
    finally:
        sys.argv = old


if __name__ == "__main__":
    main()
