import json, sys, time, base64, urllib.request, zlib, struct
W, H = int(sys.argv[1]), int(sys.argv[2])
rows = []
for y in range(H):
    r = bytearray(b'\0')
    for x in range(W):
        if (x-W*0.3)**2 + (y-H*0.5)**2 < (H*0.25)**2: r += b'\xe0\x20\x20'
        elif W*0.6 < x < W*0.85 and H*0.3 < y < H*0.7: r += b'\x20\x40\xe0'
        else: r += b'\xff\xff\xff'
    rows.append(bytes(r))
def ch(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
png = b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(b''.join(rows))) + ch(b'IEND', b'')
body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": "Which shapes and colours are in the picture? Where are they?"}]}], "max_tokens": 300, "temperature": 0}
t = time.time()
d = json.load(urllib.request.urlopen(urllib.request.Request((sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8080") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
m = d["choices"][0]["message"]; tm = d["timings"]
print(f"{W}x{H}: total {time.time()-t:.1f} s, prompt {tm['prompt_n']} tok {tm['prompt_ms']/1000:.1f} s, gen {tm['predicted_per_second']:.1f} t/s, draft {tm.get('draft_n')}/{tm.get('draft_n_accepted')}")
print("  ", ((m.get("content") or "") or (m.get("reasoning_content") or ""))[:400].replace("\n", " "))
