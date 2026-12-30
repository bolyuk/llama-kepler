#!/usr/bin/env python3
# JSON and tool calls with known answers, greedy, thinking off. usage: jsontest.py URL OUT.json [n per kind]
# Prints the number of right answers per kind; OUT keeps every answer, "jsontest.py cmp A.json B.json" compares two runs.
import json, random, sys, urllib.request
if sys.argv[1] == 'cmp':
    a, b = (json.load(open(f)) for f in sys.argv[2:4])
    for k in sorted({x['kind'] for x in a}):
        p = [(x, y) for x, y in zip(a, b) if x['kind'] == k]
        print(f"{k:8} right {sum(x['ok'] for x, _ in p)} / {sum(y['ok'] for _, y in p)} of {len(p)}, same answer {sum(x['got'] == y['got'] for x, y in p)}, only A {sum(x['ok'] and not y['ok'] for x, y in p)}, only B {sum(y['ok'] and not x['ok'] for x, y in p)}")
    sys.exit()
url, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40
R = random.Random(7)
def fn(name, props, req=None): return {'type': 'function', 'function': {'name': name, 'description': name.replace('_', ' '), 'parameters': {'type': 'object', 'properties': props, 'required': req or list(props)}}}
S, I, N, B = {'type': 'string'}, {'type': 'integer'}, {'type': 'number'}, {'type': 'boolean'}
TOOLS = [fn('create_event', {'title': S, 'date': {'type': 'string', 'description': 'YYYY-MM-DD'}, 'start': {'type': 'string', 'description': 'HH:MM, 24 h'}, 'duration_min': I}),
         fn('transfer_money', {'from_account': S, 'to_account': S, 'amount': N, 'currency': {'type': 'string', 'enum': ['EUR', 'USD', 'GEL']}}),
         fn('restart_service', {'host': S, 'service': S, 'force': B}),
         fn('add_items', {'list': S, 'items': {'type': 'array', 'items': {'type': 'object', 'properties': {'name': S, 'qty': I}, 'required': ['name', 'qty']}}}),
         fn('get_weather', {'city': S, 'days': I})]
MON = ['января', 'февраля', 'марта', 'апреля', 'мая', 'июня', 'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря']
def tool(i):
    k = i % 4
    if k == 0:
        m, d, h, mi, du = R.randint(1, 12), R.randint(1, 28), R.randint(8, 21), R.choice([0, 15, 30, 45]), R.choice([30, 45, 60, 90])
        return f'Добавь в календарь «Приём {i}» на {d} {MON[m-1]} 2027 в {h:02}:{mi:02}, на {du} минут.', 'create_event', {'title': f'Приём {i}', 'date': f'2027-{m:02}-{d:02}', 'start': f'{h:02}:{mi:02}', 'duration_min': du}
    if k == 1:
        a, c = R.randint(1000, 99999)/100, R.choice(['EUR', 'USD', 'GEL'])
        return f'Move {a:.2f} {c} from account main-{i} to account savings-{i*3}.', 'transfer_money', {'from_account': f'main-{i}', 'to_account': f'savings-{i*3}', 'amount': a, 'currency': c}
    if k == 2:
        s, f = R.choice(['nginx', 'postgresql', 'gitea', 'grafana']), R.random() < .5
        return f'Restart {s} on host web{i:02}, ' + ('force it.' if f else 'do not force it.'), 'restart_service', {'host': f'web{i:02}', 'service': s, 'force': f}
    it = R.sample(['молоко', 'хлеб', 'яйца', 'рис', 'сыр', 'чай', 'масло'], 3); q = [R.randint(1, 12) for _ in it]
    return 'Добавь в список «Продукты»: ' + ', '.join(f'{x} — {y} шт.' for x, y in zip(it, q)) + '.', 'add_items', {'list': 'Продукты', 'items': [{'name': x, 'qty': y} for x, y in zip(it, q)]}
def extract(i):
    rows = [{'id': R.randint(10000, 99999), 'host': f'{R.choice(["db", "web", "mail", "nas"])}{R.randint(1, 60):02}', 'level': R.choice(['info', 'warning', 'error', 'critical']), 'ms': R.randint(1, 9999)} for _ in range(12)]
    log = '\n'.join(f'[{r["level"].upper()}] request {r["id"]} on {r["host"]} took {r["ms"]} ms' for r in rows)
    return log + '\n\nReturn a JSON object {"rows": [...]} with one object per line, in the same order, with the keys id (number), host (string), level (lower case string), ms (number). JSON only.', {'rows': rows}
def edit(i):
    d = {'version': R.randint(1, 9), 'name': f'app-{i}', 'env': {f'KEY_{j}': f'v{R.randint(100, 999)}' for j in range(6)}, 'ports': sorted(R.sample(range(1000, 9000), 4)), 'features': [{'id': j, 'on': R.random() < .5, 'weight': R.randint(1, 100)/100} for j in range(4)]}
    e = json.loads(json.dumps(d)); j, p, v = R.randint(0, 3), R.randint(1000, 9000), f'v{R.randint(100, 999)}'
    e['features'][j]['on'] = not e['features'][j]['on']; e['ports'].append(p); e['env']['KEY_2'] = v; del e['env']['KEY_4']
    return json.dumps(d, indent=1) + f'\n\nИзмени этот JSON: переключи "on" у элемента features с id {j}, добавь порт {p} в конец ports, поставь KEY_2 = "{v}", удали KEY_4. Всё остальное оставь как есть. Верни только JSON.', e
def ask(msg, tools=None):
    d = {'messages': [{'role': 'user', 'content': msg}], 'temperature': 0, 'max_tokens': 900, 'cache_prompt': False, 'chat_template_kwargs': {'enable_thinking': False}}
    if tools: d['tools'] = tools
    r = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(d).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=600))['choices'][0]['message']
def parse(t):
    t = (t or '').strip()
    if t.startswith('```'): t = t.split('\n', 1)[-1].rsplit('```', 1)[0]
    try: return json.loads(t)
    except ValueError: return None
res = []
for i in range(n):
    q, name, want = tool(i); m = ask(q, TOOLS); c = m.get('tool_calls') or []
    try: got = [[x['function']['name'], json.loads(x['function']['arguments'])] for x in c]
    except ValueError: got = 'bad json'
    res.append({'kind': 'tool', 'ok': got == [[name, want]], 'got': got or m.get('content'), 'want': [[name, want]]})
    for kind, f in (('extract', extract), ('edit', edit)):
        q, want = f(i); t = ask(q).get('content'); g = parse(t); res.append({'kind': kind, 'ok': g == want, 'got': g if g is not None else t, 'want': want})
json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
for k in ('tool', 'extract', 'edit'): print(k, sum(x['ok'] for x in res if x['kind'] == k), 'of', n)
