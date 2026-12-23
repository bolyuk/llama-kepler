import json, sys
a, b = [json.load(open(f"/opt/llm/tmp/reuse/lp-{t}.json")) for t in sys.argv[1:3]]
for n, (x, y) in enumerate(zip(a, b), 1):
    k = 0; m = 0.0; first = None
    while k < min(len(x), len(y)) and x[k][0] == y[k][0]:
        dx, dy = dict(map(tuple, x[k][1])), dict(map(tuple, y[k][1])); e = max([abs(dx[t] - dy[t]) for t in dx if t in dy and dx[t] > -6] or [0])
        if e > 0 and first is None: first = k
        m = max(m, e); k += 1
    s = "" if k == len(x) else f" gap at split {x[k][1][0][1] - x[k][1][1][1]:.4f} / {y[k][1][0][1] - y[k][1][1][1]:.4f}"
    print(f"p{n}: same tokens {k}/{len(x)}, first logprob difference at {first}, max {m:.4f}{s}")
