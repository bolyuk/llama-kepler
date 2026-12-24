import sys, json, hashlib, os
base, d, out = sys.argv[1:4]
m = json.load(open(os.path.join(d, "delta.json")))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(16 << 20): h.update(b)
    return h.hexdigest()
assert sha(base) == m["base_sha256"], "wrong base file"
assert not os.path.exists(out), "output exists"
with open(base, "rb") as a, open(out, "wb") as b:
    while c := a.read(16 << 20): b.write(c)
size = os.path.getsize(out)
with open(out, "r+b") as f:
    for t in m["tensors"]:
        assert os.path.basename(t["file"]) == t["file"]
        b = open(os.path.join(d, t["file"]), "rb").read()
        assert len(b) == t["nbytes"] and hashlib.sha256(b).hexdigest() == t["sha256"] and 0 < t["offset"] <= size - len(b), t["name"]
        f.seek(t["offset"]); f.write(b)
assert sha(out) == m["result_sha256"], "result mismatch"
print("OK", len(m["tensors"]), "tensors", out)
