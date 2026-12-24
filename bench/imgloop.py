# images of several sizes followed by 1..5 text tokens, then a short answer: python3 imgloop.py <url> [rounds]
import json, sys, time, base64, urllib.request, zlib, struct
U = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2
def ch(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
def png(W, H, c):
    row = b'\0' + bytes(c) * (W // 2) + b'\xff\xff\xff' * (W - W // 2)
    return b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(row * H)) + ch(b'IEND', b'')
def post(p, d): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=180))
marker = json.load(urllib.request.urlopen(U + '/props', timeout=20)).get('media_marker', '<__media__>')
bad = n = 0; t0 = time.time(); tails = {}; toks = set()
for r in range(N):
    for (W, H) in [(320, 416), (384, 352), (256, 1056), (416, 320), (512, 384)]:
        for tail in ["", " This", " This is", " This is a", " This is a half", " This is a half and"]:
            c = ((r * 50 + W) % 256, (H + len(tail)) % 256, 200)
            try:
                d = post('/completion', {"prompt": {"prompt_string": "Look: " + marker + tail, "multimodal_data": [base64.b64encode(png(W, H, c)).decode()]}, "n_predict": 24, "temperature": 0, "cache_prompt": False})
                n += 1; k = len(tail.split()); toks.add(d['timings']['prompt_n'] - k); tails.setdefault(k, []).append(d['timings']['predicted_per_second'])
            except Exception as e:
                bad += 1; print("FAILED", W, H, repr(tail), type(e).__name__, e, flush=True)
                if bad > 2: sys.exit(1)
print("prompt tokens without the text after the image:", sorted(toks)); print("image loop: %d ok, %d failed, %.0f s; t/s by text tokens after the image: %s" % (n, bad, time.time() - t0, {k: round(sum(v) / len(v), 1) for k, v in tails.items()}))
