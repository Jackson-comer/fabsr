"""Make train / held-out token files for `python -m fabsr.bonsai adapt` from a folder of text, with the GGUF's own tokenizer.

  python examples/bonsai_tokenize.py --gguf Ternary-Bonsai-2-4B-PTQ1_0.gguf --src my_corpus/ --glob "*.py" --out data/ \
         --llama-tokenize /path/to/llama-tokenize

Split by file (every 5th file goes to the held-out set), so held-out CE measures transfer to unseen files rather than memorised
windows. Tokenizes with llama.cpp's `llama-tokenize --ids` (built from a llama.cpp with PTQ1_0 support), saves int32 .npy.
"""
import argparse
import glob
import os
import subprocess

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--src", required=True, help="folder of text files")
ap.add_argument("--glob", default="*.txt", help="file pattern inside --src (recursive)")
ap.add_argument("--out", required=True)
ap.add_argument("--llama-tokenize", default="llama-tokenize")
ap.add_argument("--val-every", type=int, default=5, help="every k-th file goes to the held-out set")
ap.add_argument("--max-chars", type=int, default=2_000_000, help="cap per split")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.src, "**", args.glob), recursive=True))
parts = {"train": [], "val": []}
for i, f in enumerate(files):
    try:
        text = open(f, encoding="utf-8").read()
    except UnicodeDecodeError:
        continue
    parts["val" if i % args.val_every == 0 else "train"].append(f"# file: {os.path.basename(f)}\n{text}\n")

os.makedirs(args.out, exist_ok=True)
for split, docs in parts.items():
    txt = "".join(docs)[:args.max_chars]
    path = os.path.join(args.out, f"{split}.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    r = subprocess.run([args.llama_tokenize, "-m", args.gguf, "-f", path, "--ids", "--log-disable", "--no-bos"],
                       capture_output=True, text=True, check=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("[")][-1]
    ids = np.array([int(x) for x in line.strip("[] \n").split(",") if x.strip()], np.int32)
    np.save(os.path.join(args.out, f"{split}.npy"), ids)
    print(f"{split}: {len(docs)} files, {len(txt)} chars, {len(ids)} tokens -> {os.path.join(args.out, split + '.npy')}")
