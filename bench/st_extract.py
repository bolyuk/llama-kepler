#!/usr/bin/env python3
"""Stream the text-model tensors without experts, embeddings, lm_head and n-gram shards from a safetensors dir to stdout as one safetensors file.
usage: st_extract.py <dir> > dense-bf16.safetensors"""
import sys, os, re, json, struct, glob
D = sys.argv[1]; skip = re.compile(r"mlp\.experts\.|ngram_embedding|visual\.|embed_tokens|^lm_head|I64")
src, hdr, off = [], {}, 0
for f in sorted(glob.glob(D + "/model-*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in h.items():
        if k == "__metadata__" or skip.search(k): continue
        a, b = v["data_offsets"]; src.append((f, 8 + n + a, b - a))
        hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + b - a]}; off += b - a
j = json.dumps(hdr).encode(); j += b" " * (-len(j) % 8)
o = sys.stdout.buffer; o.write(struct.pack("<Q", len(j))); o.write(j)
for f, a, n in src:
    with open(f, "rb") as fh:
        fh.seek(a)
        while n:
            b = fh.read(min(n, 1 << 22)); assert b; o.write(b); n -= len(b)
print(len(hdr), "tensors", off, "bytes", file=sys.stderr)
