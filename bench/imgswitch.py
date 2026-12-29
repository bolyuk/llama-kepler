# an image chat, another chat, back to the image chat: the image must not be encoded or read again: imgswitch.py <url>
import base64, json, struct, sys, time, urllib.request, zlib
U = sys.argv[1]; w, h = 448, 448
raw = b"".join(b"\0" + b"".join(b"\xff\0\0" if (x - 224) ** 2 + (y - 224) ** 2 < 150 ** 2 else b"\xff\xff\xff" for x in range(w)) for y in range(h))
ck = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
png = b"\x89PNG\r\n\x1a\n" + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ck(b"IDAT", zlib.compress(raw)) + ck(b"IEND", b"")
C = {"image": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": "Which shape and colour? Two words."}]}],
     "text": [{"role": "user", "content": "Write three sentences about lighthouses."}]}
def ask(n, q=None):
    if q: C[n].append({"role": "user", "content": q})
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps({"messages": C[n], "temperature": 0, "max_tokens": 1500}).encode(), {'Content-Type': 'application/json'}), timeout=900))
    m = r['choices'][0]['message']; x = r['timings']; C[n].append({"role": "assistant", "content": m.get('content') or ''})
    print("%-5s %.1f s before the first token, from the cache %d, read %d, %.1f t/s | %r" % (n, time.time() - t - x['predicted_ms'] / 1000, x['cache_n'], x['prompt_n'], x['predicted_per_second'], (m.get('content') or '')[:70]), flush=True)
ask("image"); ask("text"); ask("image", "Only the colour."); ask("text", "Shorter.")
