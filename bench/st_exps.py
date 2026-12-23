#!/usr/bin/env python3
"""Stream the gate_up_proj experts of layers A..B-1 from a safetensors dir to stdout: one line of text per tensor
"layer bytes\\n", then its raw BF16 data [n_expert, 2*n_ff, n_embd] (gate = first n_ff rows). With "down": the down_proj experts [n_expert, n_embd, n_ff].
usage: st_exps.py <dir> A B [down]"""
import sys, re, json, struct, glob
D, A, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); W = "down_proj" if "down" in sys.argv[4:] else "gate_up_proj"; src = {}
for f in glob.glob(D + "/model-*.safetensors"):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in h.items():
        m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\." + W + r"(\.weight)?", k)
        if m and A <= int(m[1]) < B:
            assert v["dtype"] == "BF16"; a, b = v["data_offsets"]; src[int(m[1])] = (f, 8 + n + a, b - a)
assert len(src) == B - A
o = sys.stdout.buffer
for l in sorted(src):
    f, a, n = src[l]; o.write(b"%d %d\n" % (l, n))
    with open(f, "rb") as fh:
        fh.seek(a)
        while n:
            b = fh.read(min(n, 1 << 22)); assert b; o.write(b); n -= len(b)
