#!/usr/bin/env python3
"""safetensors header -> "name offset bytes rows cols" lines (2-D tensors only). usage: st_index.py <file>"""
import sys, json, struct
f = open(sys.argv[1], "rb"); n = struct.unpack("<Q", f.read(8))[0]
for k, v in json.loads(f.read(n)).items():
    a, b = v.get("data_offsets", (0, 0))
    if len(v.get("shape", [])) == 2: print(k, 8 + n + a, b - a, *v["shape"])
