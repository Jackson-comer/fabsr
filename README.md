# fabsr

Train ternary (-1/0/+1) language models by **flipping weights stored as 2-bit codes**. There is no full-precision copy of the weights and no `optimizer.step()` that touches them: each matrix computes its weight gradient in `backward`, hands it to the optimizer, and drops it. Optimizer state is a bf16 momentum plus one vector per matrix row and column.

On an 8 GB RTX 4060, this fine-tunes the 1.58B ternary weights of TII's Falcon-E-1B directly, using about 4 to 5 GB.

## Install

```bash
pip install .            # from this folder
```

Needs an NVIDIA GPU, PyTorch with CUDA, and Triton (installed automatically: `triton-windows` on Windows). On Windows, Triton compiles a small helper at first use and needs a C compiler on `CC` (we used `zig cc`); on Linux it just works.

## Use

```python
import torch, torch.nn.functional as F
import fabsr

model, tok = fabsr.load_falcon_e()                       # downloads the 0.7 GB packed checkpoint on first use
opt = fabsr.Fabsr(model, flip_rate=1.5e-5, flip_rate_end=2e-6, steps=1500)

for x, y in batches:                                      # x, y: token ids on the GPU, y = -100 where there is no loss
    logits = model(x).logits.float()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
    loss.backward()                                       # the weights flip in here
    opt.step()                                            # next step number and flip rate

fabsr.save_codes(model, "tuned.pt", step=1500)           # about 0.4 GB
fabsr.load_codes(model, "tuned.pt")                      # into a fresh load_falcon_e() model
```

A runnable version is `examples/finetune_falcon_e.py`.

`flip_rate` is the target fraction of weights flipped per step (not a learning rate); the tuned Falcon-E values are 1.5e-5 decaying to 2e-6. The other tuned settings (`momentum=0.025`, `second_moment=0.01`, `flip_every=4`) are the defaults and should not be changed without a reason.

## Flags

Everything below is off by default; the default path is the one the Falcon-E results were tuned with.

| Argument | What it does | Status |
|---|---|---|
| `fast=True` | turns on the three flags below | exact: identical outputs, only faster |
| `fast_unpack` | unpack the 2-bit codes in one Triton pass | exact; measured +23% tokens/s |
| `fast_actquant` | BitNet 8-bit activation quantisation in one pass | exact; +38% together with `fast_unpack` |
| `sparse_store` | the flip kernel writes only changed bytes | exact; no measurable speed change |
| `train_layers`, `train_types` | train only some layers or matrix types, e.g. `"top:12"`, `"mlp"` | works; skips the weight gradient for frozen matrices |
| `experimental={"wgrad_every": k}` | weight gradient only every k-th step | runs, **not validated for quality** |
| `experimental={"m_int8": True}` | int8 momentum, about half the momentum memory | runs, slower, **not validated for quality** |

Speeds are Falcon-E-1B, batch 4x448, activation checkpointing on, RTX 4060, measured interleaved in one process. The "exact" claims are tested with `torch.equal` on the pure functions and with flip-count statistics on the whole trainer (the trainer itself is not bit-reproducible run to run because of float atomics, about 0.7% spread in flip counts).

## Ternary-Bonsai 2 / 2.5

`fabsr.bonsai` loads PrismML's Ternary-Bonsai GGUF files (`PTQ1_0`: 128 trits + one fp16 scale per block, Hadamard-folded Qwen3.5 hybrid with gated delta-rule and gated attention layers) straight into 2-bit packed layers, trains the last N layers or all of them with Fabsr flips, and writes the result back out as a `PTQ1_0` GGUF that llama.cpp runs. The config comes from the GGUF metadata, so one loader covers Ternary-Bonsai 2 2B / 4B / 9B and 2.5 27B (tied or untied head, any Hadamard block size).

```bash
pip install ".[bonsai]"                     # adds fla-core for the fast delta rule (optional)
python -m fabsr.bonsai selftest
python examples/bonsai_tokenize.py --gguf Ternary-Bonsai-2-4B-PTQ1_0.gguf --src corpus/ --glob "*.py" --out data/
python -m fabsr.bonsai adapt --gguf Ternary-Bonsai-2-4B-PTQ1_0.gguf --train data/train.npy --val data/val.npy --layers 4 --steps 150 --fast all
python -m fabsr.bonsai bench --gguf Ternary-Bonsai-2-4B-PTQ1_0.gguf --data data/train.npy --mode train --layers 4 --fast all,int8
python -m fabsr.bonsai adapt --gguf Ternary-Bonsai-2.5-27B-PTQ1_0.gguf ... --layers 1 --stream --prefix-cache prefix.pt
python -m fabsr.bonsai adapt --gguf Ternary-Bonsai-2.5-27B-PTQ1_0.gguf ... --layers all --rate-end 2e-6 --fast all --save trained.gguf
python -m fabsr.bonsai info --gguf Ternary-Bonsai-2-9B-PTQ1_0.gguf          # parsed config as JSON
python -m fabsr.bonsai roundtrip --gguf Ternary-Bonsai-2-2B-PTQ1_0.gguf --full  # decode + re-encode every PTQ1_0 tensor, byte-exact check
```

`--save` copies the source GGUF and re-encodes only the trained matrices in place (same tensor layout and metadata), so the file loads anywhere the original does. From Python: `bonsai.save(model, "trained.gguf")`. `--rate-end` decays the flip rate linearly to that value by the last step; use it for full training of the larger models (the 27B diverges after ~75 steps at a constant 1.5e-5).

`check --ref` compares the logits with a file from llama.cpp's `llama-perplexity --kl-divergence-base` (needs a llama.cpp build with `PTQ1_0`). `--stream` keeps the codes in CPU RAM and moves one layer at a time to the GPU, which is how the 27B fits in 8 GB; `--prefix-cache` saves the frozen-layer states so a rerun skips that pass.

**Parity with llama.cpp** (same tokens, KL of the full next-token distribution; the 4B rows score 1,020 tokens):

| Model | Path | KL mean | Top-1 agree | PPL here / llama.cpp |
|---|---|---|---|---|
| 2 4B | plain, bf16 | 4.32e-4 | 99.3% | 7.671 / 7.664 |
| 2 4B | `--fast all` | 4.47e-4 | 98.7% | 7.674 / 7.664 |
| 2 4B | `--fast all,int8` | 5.70e-4 | 98.6% | 7.676 / 7.664 |
| 2.5 27B | plain, `--stream` | 8.2e-5 | 99.6% | 4.2003 / 4.2010 |
| 2 2B | plain, fp32 | 1.39e-4 | 99.7% | 10.532 / 10.534 |
| 2 9B | plain, fp32 | 1.17e-4 | 99.0% | 7.642 / 7.639 |

**Adapt** (held-out code corpus split by file, 150 steps of 2x512 tokens, flip rate 1.5e-5; held-out cross-entropy before → after, falling at every eval):

| Model | Trained | Held-out CE | GPU peak |
|---|---|---|---|
| 2 4B, plain | last 4 layers | 2.195 → 1.845 | 6.8 GB |
| 2 4B, `--fast all` | last 4 layers | 2.195 → 1.844 | 2.8 GB |
| 2 4B, `--fast all,int8` | last 4 layers | 2.195 → 1.844 | 2.8 GB |
| 2.5 27B, `--stream` | last layer | 1.651 → 1.454 | 4.1 GB |

**Full training + export** (every layer, 100 steps of 2x512 tokens, `--fast all`, `--save`). "Reloaded" is the held-out CE of the exported GGUF loaded fresh from disk:

| Model | GPU | Held-out CE | Reloaded | GPU peak | Train time |
|---|---|---|---|---|---|
| 2 2B | RTX 4060 8 GB | 2.498 → 1.884 | (llama.cpp: code PPL 9.56 → 5.59, KL vs here 1.17e-4) | 4.1 GB | ~0.93 s/step |
| 2 4B | RTX PRO 6000 | 2.195 → 1.679 | 1.679 | 9.5 GB | 136 s |
| 2 9B | RTX PRO 6000 | 2.229 → 1.614 | 1.614 | 17.8 GB | 61 s |
| 2.5 27B, `--rate-end 2e-6` | RTX PRO 6000 | 1.651 → 1.342 (best 1.304 at step 75) | 1.342 | 59.4 GB | 206 s |

Train time includes the held-out evals and the first-run compile. The encoder is byte-exact on every `PTQ1_0` tensor of the 2B, 4B and 27B (`roundtrip`).

**Speed** (training tokens/s, batch 2x512, RTX 4060 8 GB):

| Model | Plain | `--fast all` | `--fast all,int8` |
|---|---|---|---|
| 2 4B, last 4 layers | ~500 | ~1,460 | ~1,855 |
| 2.5 27B stream, last layer | 1,014 | 2,774 | 3,109 |
| 2 4B forward (prefill) | 840 | 2,244 | 3,252 |

The `--fast` features: `dequant` (one Triton pass from codes to bf16, bit-identical), `ce` (chunked cross-entropy, no full fp32 logits), `hadamard` (the fold on tensor cores), `compile` (fused norm/rope glue), `fla` (fla-core's gated delta rule, skipped if not installed). `int8` is opt-in because it changes the forward numerics (llama.cpp-style int8 activations per 128-group); the backward stays bf16. Bonsai 1 (Qwen3 safetensors) is not in the package yet.

## Limits

- The high-level `fabsr.Fabsr` API is tested on `tiiuae/Falcon-E-1B-Base`; Ternary-Bonsai 2 / 2.5 go through `fabsr.bonsai`. Other ternary models need their own loader.
- One `Fabsr` per process (its state is process-global). Each `backward()` is one optimizer step: there is no gradient accumulation.
- Embeddings, norms and the output head stay frozen.
- Needs CUDA. `transformers` is pinned below 5.18 because a call in the loader is removed there.
- Falcon-E weights are under TII's Falcon-LLM license; if you redistribute a tuned model you have to follow it (attribution, acceptable-use policy).

## How the package is built

`src/fabsr/_core/` is generated from the research tree (`tools/build_package.py`): the files are copied and only their sibling imports are rewritten, then every file is parsed and compared with its source with those imports normalised. `_core/MANIFEST.json` records the source hash of each file. Do not edit `_core` by hand.

## Tests

```bash
pip install pytest
pytest tests                       # CPU-safe checks
FABSR_RUN_GPU=1 pytest tests       # plus a GPU smoke test (needs the Falcon-E checkpoint in the HF cache)
```

## License and citation

Apache-2.0 (see `LICENSE` and `NOTICE`): free to use, change and sell, as long as you keep the copyright notice. The Falcon-E models are not part of this package and keep TII's own license.

If this helps your work, please cite it (`CITATION.cff`; GitHub shows a "Cite this repository" button).

Status: research code, version 0.1. It does what the README says on the setup it was tested on, and nothing more is promised.
