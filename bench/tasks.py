#!/usr/bin/env python3
"""Task benchmark with exact grading (A29): code, reasoning, Russian, tool calls, questions over several passages at 32k and 98k.
usage: tasks.py <url> <out.json> [part ...]      parts: code reason russian tools long32 long98 (default: these), long180 long250 more250 (24 other questions at 240k; need -c 261888), long400, more400 (another document; need -c 409600)
       tasks.py cmp <a.json> <b.json>            paired comparison: what only one of the two runs solved, exact McNemar test
Every task is made here from fixed seeds, nothing is downloaded. Greedy, thinking on. The score alone says little, compare runs in pairs."""
import datetime, itertools, json, math, os, random, re, subprocess, sys, tempfile, time, urllib.request

MAXTOK = 6000

def post(url, d):
    return json.load(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=3600))

# ---------------------------------------------------------------- code: hidden tests, run in a child process with limits
CODE = [
 ("roman", "Write `to_roman(n: int) -> str` for 1 <= n <= 3999.", "assert [to_roman(x) for x in (1,4,9,14,40,90,400,944,1994,3999)]==['I','IV','IX','XIV','XL','XC','CD','CMXLIV','MCMXCIV','MMMCMXCIX']"),
 ("intervals", "Write `merge(iv: list[tuple[int,int]]) -> list[tuple[int,int]]` that merges intervals that overlap or share an end point and returns them sorted.", "assert merge([(5,7),(1,3),(3,4),(10,12),(6,9)])==[(1,4),(5,9),(10,12)]; assert merge([])==[]; assert merge([(1,10),(2,3)])==[(1,10)]"),
 ("rpn", "Write `rpn(s: str) -> int` that evaluates a space separated reverse Polish expression with + - * / on integers. Division truncates toward zero.", "assert rpn('3 4 + 2 *')==14; assert rpn('7 -2 /')==-3; assert rpn('5 1 2 + 4 * + 3 -')==14; assert rpn('-7 2 /')==-3; assert rpn('42')==42"),
 ("lcs", "Write `lcs(a: str, b: str) -> int`, the length of the longest common subsequence. It must handle strings of 2000 characters in under 5 seconds.", "assert lcs('AGGTAB','GXTXAYB')==4; assert lcs('','x')==0; assert lcs('ab'*1000,'ba'*1000)==1999"),
 ("lru", "Write a class `LRU` with `__init__(self, cap)`, `get(self, k)` (returns -1 if missing) and `put(self, k, v)`. Both get and put mark the key as most recently used.", "c=LRU(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4; c.put(3,9); c.put(5,5); assert c.get(3)==9 and c.get(4)==-1"),
 ("csvline", "Write `parse_csv_line(s: str) -> list[str]` for one CSV line: fields separated by commas, optionally quoted with double quotes, a doubled quote inside a quoted field is one quote. Do not use the csv module.", "assert parse_csv_line('a,b,c')==['a','b','c']; assert parse_csv_line('\"a,1\",\"say \"\"hi\"\"\",')==['a,1','say \"hi\"','']; assert parse_csv_line('')==['']; assert parse_csv_line('\"\",x')==['','x']"),
 ("topo", "Write `topo(n: int, edges: list[tuple[int,int]])` that returns the lexicographically smallest topological order of the nodes 0..n-1 (an edge (a, b) means a before b), or None if there is a cycle.", "assert topo(4,[(3,0),(0,1),(3,2)])==[3,0,1,2]; assert topo(3,[(0,1),(1,2),(2,0)]) is None; assert topo(3,[])==[0,1,2]; assert topo(5,[(4,0),(1,0)])==[1,2,3,4,0]"),
 ("knap", "Write `best(items: list[tuple[int,int]], cap: int) -> int`: each item is (weight, value) and can be used at most once; return the largest total value with total weight <= cap.", "assert best([(1,1),(3,4),(4,5),(5,7)],7)==9; assert best([],5)==0; assert best([(6,10)],5)==0; assert best([(2,3)]*10,9)==12"),
 ("spiral", "Write `spiral(m: list[list[int]]) -> list[int]` that returns the elements of a rectangular matrix in clockwise spiral order from the top left.", "assert spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]; assert spiral([[1,2,3,4]])==[1,2,3,4]; assert spiral([[1],[2],[3]])==[1,2,3]; assert spiral([])==[]; assert spiral([[1,2],[3,4],[5,6]])==[1,2,4,6,5,3]"),
 ("wild", "Write `match(p: str, s: str) -> bool`: `?` matches one character, `*` any sequence (also empty). The whole string must match. It must be fast for patterns with many stars.", "assert match('a*b?d','axxbcd'); assert not match('a*b','ab c'); assert match('*',''); assert not match('?',''); assert not match('*a'*20+'b','a'*200); assert match('**a**','a')"),
 ("base", "Write `convert(s: str, a: int, b: int) -> str` that converts a non-negative number from base a to base b (2..36, digits 0-9a-z, lower case output, no leading zeros, zero is '0').", "assert convert('ff',16,2)=='11111111'; assert convert('0',2,36)=='0'; assert convert('zz',36,10)=='1295'; assert convert('00101',2,10)=='5'; assert convert('123456789012345678901234567890',10,16)=='18ee90ff6c373e0ee4e3f0ad2'"),
 ("median", "Write a class `Median` with `add(self, x: float)` and `get(self) -> float` (median of all numbers so far, mean of the two middle ones for an even count). 200000 calls must run in under 5 seconds.", "import random as _r; m=Median(); m.add(5); assert m.get()==5; m.add(1); assert m.get()==3; m.add(9); assert m.get()==5; _r.seed(1); v=[_r.randint(0,10**6) for _ in range(100000)]; m=Median(); [ (m.add(x), m.get()) for x in v]; w=sorted(v); assert m.get()==(w[49999]+w[50000])/2"),
 ("json", "Write `flatten(d: dict) -> dict` that flattens nested dicts and lists to a dict with path keys: dict keys are joined by '.', list indexes are written as [i]. Empty dicts and lists are kept as values.", "assert flatten({'a':{'b':1,'c':[1,{'d':2}]},'e':[]})=={'a.b':1,'a.c[0]':1,'a.c[1].d':2,'e':[]}; assert flatten({})=={}; assert flatten({'x':{'y':{}}})=={'x.y':{}}"),
 ("days", "Write `weekday(y: int, m: int, d: int) -> str` that returns the English weekday name of a Gregorian date. Do not import anything.", "assert weekday(2000,2,29)=='Tuesday'; assert weekday(1900,1,1)=='Monday'; assert weekday(2026,12,25)=='Friday'; assert weekday(1969,7,20)=='Sunday'; assert weekday(2100,3,1)=='Monday'"),
 ("islands", "Write `largest_island(g: list[str]) -> int`: g is a grid of '#' and '.', return the size of the largest group of '#' connected horizontally or vertically, 0 if there is none. Grids up to 1000 x 1000 must work.", "assert largest_island(['##.','.#.','..#'])==3; assert largest_island(['...'])==0; assert largest_island(['#'*1000]*1000)==10**6; assert largest_island(['#.#','.#.','#.#'])==1"),
 ("calc", "Write `calc(s: str) -> float` that evaluates an arithmetic expression with + - * / ^, parentheses, unary minus and spaces. ^ is right associative and binds tighter than unary minus. Do not use eval, exec or ast.", "assert calc('2+3*4')==14; assert calc('-2^2')==-4; assert calc('2^3^2')==512; assert calc('(1+2)*-3')==-9; assert calc(' 10/4 - 1 ')==1.5; assert calc('2*(3-(4-5))')==8; assert calc('2^-1')==0.5"),
]

def grade_code(answer, tests):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S)
    if not blocks:
        return False
    with tempfile.TemporaryDirectory() as t:
        # as a module: the model likes to add its own checks under __main__, and some of those are wrong
        open(os.path.join(t, 'sol.py'), 'w').write("\n".join(blocks) + "\n"); f = os.path.join(t, 'run.py')
        open(f, 'w').write(f"import sys\nsys.path.insert(0, {t!r})\nfrom sol import *\n{tests}\nprint('TESTS PASSED')\n")
        try:
            r = subprocess.run(['bash', '-c', 'ulimit -v 4000000 -t 30 -f 1000; exec python3 -I "$0"', f], cwd=t, capture_output=True, text=True, timeout=40, env={'PATH': '/usr/bin:/bin'})
        except subprocess.TimeoutExpired:
            return False
        return 'TESTS PASSED' in r.stdout

# ---------------------------------------------------------------- reasoning: answers computed here
def t_order(r, ru=False):
    names = r.sample(["Anna", "Boris", "Clara", "David", "Elena", "Felix", "Greta", "Henry"] if not ru else ["Анна", "Борис", "Вера", "Глеб", "Дарья", "Егор", "Жанна", "Захар"], 6)
    while True:
        o = names[:]; r.shuffle(o); pos = {n: i for i, n in enumerate(o)}; cs = []
        for _ in range(7):
            a, b = r.sample(names, 2); k = r.randrange(3)
            if k == 0:
                if pos[a] > pos[b]: a, b = b, a
                cs.append((lambda p, a=a, b=b: p[a] < p[b], f"{a} finished before {b}." if not ru else f"{a} на финише раньше, чем {b}."))
            elif k == 1 and abs(pos[a] - pos[b]) == 1:
                cs.append((lambda p, a=a, b=b: abs(p[a] - p[b]) == 1, f"{a} and {b} finished directly one after the other, in some order." if not ru else f"{a} и {b} финишировали сразу друг за другом (порядок неизвестен)."))
            else:
                x = pos[a]; w = r.choice([y for y in range(6) if y != x])
                cs.append((lambda p, a=a, w=w: p[a] != w, f"{a} was not number {w + 1}." if not ru else f"{a} не на {w + 1}-м месте."))
        sols = [p for p in itertools.permutations(names) if all(c({n: i for i, n in enumerate(p)}) for c, _ in cs)]
        if len(sols) == 1:
            k = r.randrange(6)
            txt = " ".join(t for _, t in cs)
            return (f"Six people ran a race, no ties: {', '.join(sorted(names))}. {txt} Who finished as number {k + 1}?", sols[0][k]) if not ru else \
                   (f"Шесть человек бежали наперегонки, ничьих не было: {', '.join(sorted(names))}. {txt} Кто на {k + 1}-м месте?", sols[0][k])

def t_machine(r):
    a, b, c = r.randint(3, 20), r.randint(3, 20), r.randint(1, 9); n = r.randint(9, 14); x, y = a, b; k, m = r.randint(2, 4), r.choice([97, 101, 113])
    for i in range(1, n + 1):
        if x % 2 == 0: x = (x + k * y) % m
        else: y = (y + x + c) % m; x += 1
    return f"Start with x = {a}, y = {b}. Repeat {n} times: if x is even, set x to (x + {k}*y) mod {m}; otherwise first set y to (y + x + {c}) mod {m} and then increase x by 1. What is 1000*x + y at the end?", 1000 * x + y

def t_dates(r):
    d = datetime.date(r.randint(1950, 2080), r.randint(1, 12), r.randint(1, 28)); n = r.randint(200, 2500); e = d + datetime.timedelta(days=n)
    return f"Which date is {n} days after {d.isoformat()}? Give it as YYYY-MM-DD.", e.isoformat()

def t_count(r):
    lo, hi, a, b = r.randint(100, 900), r.randint(5000, 9000), r.choice([6, 9, 14, 15]), r.choice([10, 21, 22, 35]); c = r.choice([11, 13, 17])
    return f"How many integers n with {lo} <= n <= {hi} are divisible by {a} or by {b} (or both), but not by {c}?", sum(1 for n in range(lo, hi + 1) if (n % a == 0 or n % b == 0) and n % c)

def t_shop(r, ru=False):
    p = [r.randint(12, 60) * 5 for _ in range(3)]; q = [r.randint(2, 9) for _ in range(3)]; disc = r.choice([10, 20, 25]); thr = r.randint(8, 15) * 100; ship = r.randint(20, 60) * 10
    s = sum(a * b for a, b in zip(p, q)); first = p[0] * q[0]; t = s - (first * disc // 100 if first * disc % 100 == 0 else first * disc / 100); t += 0 if t >= thr else ship; back = r.randint(1, q[1] - 1); t2 = t - back * p[1]
    txt = (f"A shop sells lamps for {p[0]}, chairs for {p[1]} and tables for {p[2]} coins. Mia orders {q[0]} lamps, {q[1]} chairs and {q[2]} tables. All lamps are {disc} % off. Shipping costs {ship} coins, but it is free if the goods after the discount cost at least {thr} coins. Later Mia returns {back} chairs and gets their price back; the shipping cost does not change. How many coins did Mia pay in the end?" if not ru else
           f"В магазине лампа стоит {p[0]} монет, стул {p[1]}, стол {p[2]}. Заказали ламп: {q[0]}, стульев: {q[1]}, столов: {q[2]}. На все лампы скидка {disc} %. Доставка стоит {ship} монет, но она бесплатная, если товары после скидки стоят не меньше {thr} монет. Потом вернули стулья в количестве {back} шт. и получили за них полную цену; стоимость доставки не меняется. Сколько монет в итоге заплачено?")
    return txt, int(t2) if t2 == int(t2) else t2

def t_string(r):
    w = "".join(r.choice("abcdefghij") for _ in range(14)); s = w; k = r.randint(3, 6); s2 = s[k:] + s[:k]; s3 = s2[::-1]; i = r.randint(2, 5); s4 = "".join(ch for j, ch in enumerate(s3, 1) if j % i)
    return f"Take the string {w}. Move its first {k} characters to the end, then reverse the whole string, then delete every {i}{ {2: 'nd', 3: 'rd'}.get(i, 'th') } character (positions {i}, {2*i}, ... counted from 1). What is the result?", s4

def t_kin_ru(r):
    n = r.sample(["Пётр", "Иван", "Олег", "Семён", "Фёдор", "Лев", "Марк", "Яков"], 5); a = [r.randint(20, 30)]; txt = [f"{n[0]} сейчас в возрасте {a[0]} лет."]
    for i in range(1, 5):
        k = r.randrange(3); d = r.randint(2, 9)
        if k == 0: a.append(a[-1] + d); txt.append(f"{n[i]} старше, чем {n[i-1]}, на {d} лет.")
        elif k == 1: a.append(a[-1] - d); txt.append(f"{n[i]} младше, чем {n[i-1]}, на {d} лет.")
        else: a.append(2 * a[-1] - a[0] + d); txt.append(f"Возраст, который имеет {n[i]}, равен удвоенному возрасту, который имеет {n[i-1]}, минус возраст, который имеет {n[0]}, плюс {d}.")
    r.shuffle(txt); y = r.randint(3, 15)
    return " ".join(txt) + f" Сколько лет им будет всем вместе через {y} лет?", sum(a) + 5 * y

def norm(s): return re.sub(r"[\s,*`'\"$]", "", str(s)).strip(".").lower().replace("ё", "е")

def grade_final(answer, want):
    m = re.findall(r"(?:ANSWER|ОТВЕТ)\s*[:：]\s*(.+)", answer.replace("**", ""), re.I)
    if not m: return False
    g, w = norm(m[-1]), norm(want)
    if re.fullmatch(r"-?\d+(\.\d+)?", w):
        x = re.search(r"-?\d+(\.\d+)?", g); return bool(x) and abs(float(x[0]) - float(w)) < 1e-6
    return g == w

# ---------------------------------------------------------------- tool calls
def fn(name, desc, props, req): return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}
S = {"type": "string"}; I = {"type": "integer"}; N = {"type": "number"}
TOOLS = [
 fn("get_weather", "Weather forecast for a city", {"city": {**S, "description": "city name in English"}, "days": {**I, "description": "number of days, 1-7"}, "unit": {**S, "enum": ["celsius", "fahrenheit"]}}, ["city", "days"]),
 fn("set_light", "Switch or dim a light", {"room": {**S, "enum": ["kitchen", "bedroom", "living_room", "bathroom"]}, "on": {"type": "boolean"}, "brightness": {**I, "description": "percent 1-100, only when on"}}, ["room", "on"]),
 fn("create_event", "Create a calendar event", {"title": S, "date": {**S, "description": "YYYY-MM-DD"}, "start": {**S, "description": "HH:MM, 24 hours"}, "duration_min": I}, ["title", "date", "start", "duration_min"]),
 fn("convert_currency", "Convert an amount of money", {"amount": N, "from": {**S, "description": "ISO code"}, "to": {**S, "description": "ISO code"}}, ["amount", "from", "to"]),
 fn("search_files", "Search files by name", {"pattern": {**S, "description": "glob pattern"}, "newer_than_days": I, "max_results": I}, ["pattern"]),
]
ASK = [
 ("What will the weather be like in Oslo over the next three days?", "get_weather", {"city": "Oslo", "days": 3}),
 ("Give me a 5 day forecast for Madrid in Fahrenheit.", "get_weather", {"city": "Madrid", "days": 5, "unit": "fahrenheit"}),
 ("Какая погода будет в Вене завтра и послезавтра? Нужны два дня, в градусах Цельсия.", "get_weather", {"city": "Vienna", "days": 2, "unit": "celsius"}),
 ("Dim the bedroom light to a quarter.", "set_light", {"room": "bedroom", "on": True, "brightness": 25}),
 ("Turn the kitchen lamp off, please.", "set_light", {"room": "kitchen", "on": False}),
 ("Включи свет в гостиной на 70 процентов.", "set_light", {"room": "living_room", "on": True, "brightness": 70}),
 ("Put 'Dentist' in my calendar for 14 March 2027 at half past two in the afternoon, it takes 45 minutes.", "create_event", {"title": "Dentist", "date": "2027-03-14", "start": "14:30", "duration_min": 45}),
 ("Today is Friday, 2026-12-25. Schedule 'Backup check' for next Monday from 9 to 10:30 in the morning.", "create_event", {"title": "Backup check", "date": "2026-12-28", "start": "09:00", "duration_min": 90}),
 ("Создай событие «Созвон» на 3 февраля 2027 года в 18:15 на два часа.", "create_event", {"title": "Созвон", "date": "2027-02-03", "start": "18:15", "duration_min": 120}),
 ("How much is 249.90 Swiss francs in Japanese yen?", "convert_currency", {"amount": 249.9, "from": "CHF", "to": "JPY"}),
 ("Сколько будет полторы тысячи евро в польских злотых?", "convert_currency", {"amount": 1500, "from": "EUR", "to": "PLN"}),
 ("Find at most 20 PDF files that changed within the last week.", "search_files", {"pattern": "*.pdf", "newer_than_days": 7, "max_results": 20}),
 ("Find all files whose name starts with report_ and ends with .xlsx.", "search_files", {"pattern": "report_*.xlsx"}),
 ("What is the capital of Australia?", None, {}),
 ("Объясни одним предложением, что такое рекурсия.", None, {}),
 ("Thanks, that is all for today!", None, {}),
]

def grade_tool(msg, name, args):
    c = msg.get('tool_calls') or []
    if name is None: return not c and bool(msg.get('content'))
    if len(c) != 1 or c[0]['function']['name'] != name: return False
    try: a = json.loads(c[0]['function']['arguments'])
    except ValueError: return False
    low = lambda v: v.strip().lower() if isinstance(v, str) else v
    if any(low(a.get(k)) != low(v) for k, v in args.items()): return False
    extra = {k: v for k, v in a.items() if k not in args}  # optional ones may only repeat a harmless default
    return all((k, v) in (("unit", "celsius"), ("max_results", 100), ("max_results", 50), ("max_results", 10)) for k, v in extra.items())

# ---------------------------------------------------------------- several passages in one long document
def long_doc(r, n_words):
    adj = "old quiet northern narrow broken yellow distant wooden heavy silent early common lower empty open".split(); noun = "harbour bridge station market tower garden mill quarry tunnel library ferry workshop canal orchard depot".split()
    verb = "was repaired after,was painted before,stood beside,was measured during,lost its roof in,was sold after,appears in the notes about,was closed because of".split(","); end = "the long winter,the second flood,the summer fair,a dispute between two clerks,the new timetable,an unusual frost,the visit of the inspector,the shortage of coal".split(",")
    cities = r.sample("Arlen Brost Calmar Denby Elvik Farsund Grenna Holmby Ivarn Jelling Korsund Lunby Marden Norvik Oxley Pelham".split(), 14); crates = {c: r.randint(11, 98) for c in cities}; nxt = cities[:]; r.shuffle(nxt); route = {nxt[i]: nxt[(i + 1) % len(nxt)] for i in range(len(nxt))}; boss = dict(zip(cities, r.sample("Quill Renner Sato Tamm Ulrich Varga Weiss Xenos York Zeller Abbot Brandt Conti Dorsey".split(), 14)))
    facts = [f"The warehouse in {c} holds {crates[c]} crates." for c in cities] + [f"The night train that leaves {c} goes to {route[c]}." for c in cities] + [f"The warehouse in {c} is run by {boss[c]}." for c in cities]
    r.shuffle(facts); out = []; w = 0; step = n_words / len(facts); k = 0
    while w < n_words:
        if k < len(facts) and w >= step * (k + 0.5): out.append(facts[k]); k += 1; w += 8; continue
        s = f"The {r.choice(adj)} {r.choice(noun)} near the {r.choice(adj)} {r.choice(noun)} {r.choice(verb)} {r.choice(end)}, and {r.randint(2, 99)} people signed the list."; out.append(s); w += len(s.split())
    qs = []
    for _ in range(3):
        a = r.sample(cities, 3); qs.append((f"How many crates do the warehouses in {a[0]}, {a[1]} and {a[2]} hold together?", sum(crates[c] for c in a)))
    for h in (2, 3, 4):
        c = r.choice(cities); d = c
        for _ in range(h): d = route[d]
        qs.append((f"Someone starts in {c} and takes the night train {h} times in a row. In which city does the journey end?", d))
    for _ in range(3):
        c = r.choice(cities); d = route[c]; qs.append((f"Who runs the warehouse in the city that the night train from {c} goes to?", boss[d]))
    a = r.sample(cities, 5); qs.append((f"Which of these warehouses holds the most crates: {', '.join(a)}? Give the city.", max(a, key=lambda c: crates[c])))
    a = r.sample(cities, 4); qs.append((f"Which of the people who run the warehouses in {', '.join(a)} is responsible for the fewest crates?", boss[min(a, key=lambda c: crates[c])]))
    qs.append(("How many crates do all warehouses in the document hold together that have more than 60 crates?", sum(v for v in crates.values() if v > 60)))
    return " ".join(out), qs

# ----------------------------------------------------------------
FIN = "\n\nThink it through, then end with one line of the form\nANSWER: <the answer only>"
FIN_RU = "\n\nПодумай, затем закончи одной строкой вида\nОТВЕТ: <только ответ>"

def tasks(parts):
    if 'code' in parts:
        for n, p, t in CODE: yield 'code', n, {"messages": [{"role": "user", "content": p + " Python 3, standard library only. Answer with one code block that contains the complete solution."}]}, lambda m, t=t: grade_code(m.get('content') or '', t)
    if 'reason' in parts:
        for i in range(30):
            f = [t_order, t_machine, t_dates, t_count, t_shop, t_string][i % 6]; q, a = f(random.Random(1000 + i))
            yield 'reason', f"{f.__name__[2:]}{i // 6}", {"messages": [{"role": "user", "content": q + FIN}]}, lambda m, a=a: grade_final(m.get('content') or '', a)
    if 'russian' in parts:
        for i in range(18):
            f = [lambda r: t_order(r, True), lambda r: t_shop(r, True), t_kin_ru][i % 3]; q, a = f(random.Random(2000 + i))
            yield 'russian', f"{('order', 'shop', 'kin')[i % 3]}{i // 3}", {"messages": [{"role": "user", "content": q + FIN_RU}]}, lambda m, a=a: grade_final(m.get('content') or '', a)
    if 'more' in parts:  # new seeds of the short generated kinds, an independent second sample: not part of the default list
        for i in range(180):
            f = [t_order, t_machine, t_dates, t_count, t_shop, t_string, lambda r: t_order(r, True), lambda r: t_shop(r, True), t_kin_ru][i % 9]; q, a = f(random.Random(5000 + i))
            yield 'more', f"{('order', 'machine', 'dates', 'count', 'shop', 'string', 'order-ru', 'shop-ru', 'kin-ru')[i % 9]}{i // 9}", {"messages": [{"role": "user", "content": q + (FIN if i % 9 < 6 else FIN_RU)}]}, lambda m, a=a: grade_final(m.get('content') or '', a)
    if 'tools' in parts:
        for i, (q, n, a) in enumerate(ASK): yield 'tools', f"{n or 'none'}{i}", {"messages": [{"role": "user", "content": q}], "tools": TOOLS}, lambda m, n=n, a=a: grade_tool(m, n, a)
    for part, words, seeds in (('long32', 23500, (1, 2)), ('long98', 71000, (3,)), ('long180', 148000, (4,)), ('long250', 200000, (5,)), ('more250', 200000, (6, 7)), ('long400', 318000, (8,)), ('more400', 318000, (9,))):
        if part in parts:
            for s in seeds:
                doc, qs = long_doc(random.Random(s), words)
                for i, (q, a) in enumerate(qs): yield part, f"doc{s}-q{i}", {"messages": [{"role": "user", "content": "Read this document.\n\n" + doc + "\n\nUse only the document. " + q + FIN}]}, lambda m, a=a: grade_final(m.get('content') or '', a)

def cmp(fa, fb):
    A, B = json.load(open(fa)), json.load(open(fb)); keys = [k for k in A if k in B]; tot = [0, 0]
    for p in dict.fromkeys(k.split('/')[0] for k in keys):
        ks = [k for k in keys if k.startswith(p + '/')]; only = [[k.split('/')[1] for k in ks if A[k]['ok'] > B[k]['ok']], [k.split('/')[1] for k in ks if B[k]['ok'] > A[k]['ok']]]
        tot[0] += len(only[0]); tot[1] += len(only[1]); print(f"{p:8s} {sum(A[k]['ok'] for k in ks):3d} / {sum(B[k]['ok'] for k in ks):3d} of {len(ks):3d}   same text {sum(A[k]['md5'] == B[k]['md5'] for k in ks):3d}   only first: {' '.join(only[0]) or '-'}   only second: {' '.join(only[1]) or '-'}")
    n = sum(tot); p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(tot) + 1)) / 2 ** n) if n else 1.0
    print(f"all      {sum(A[k]['ok'] for k in keys)} / {sum(B[k]['ok'] for k in keys)} of {len(keys)}, solved by one only: {tot[0]} / {tot[1]}, exact McNemar p = {p:.2f}")

if __name__ == '__main__':
    import hashlib
    if sys.argv[1] == 'cmp': cmp(sys.argv[2], sys.argv[3]); sys.exit()
    if sys.argv[1] == 'merge':  # tasks.py merge <old.json> <part of it, run again.json>: results of the second replace those of the first
        d = json.load(open(sys.argv[2])); d.update(json.load(open(sys.argv[3]))); json.dump(d, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1); sys.exit()
    url, out = sys.argv[1], sys.argv[2]; parts = sys.argv[3:] or ['code', 'reason', 'russian', 'tools', 'long32', 'long98']; res = {}; t0 = time.time(); sums = {}
    for part, name, req, grade in tasks(parts):
        r = post(url, {**req, "temperature": 0, "max_tokens": MAXTOK}); c = r['choices'][0]; m = c['message']; tm = r['timings']; ok = int(bool(grade(m)))
        txt = (m.get('reasoning_content') or '') + '|' + (m.get('content') or '') + '|' + json.dumps([x['function'] for x in m.get('tool_calls') or []], ensure_ascii=False)
        res[f"{part}/{name}"] = dict(ok=ok, tokens=tm['predicted_n'], prompt=tm['prompt_n'] + tm.get('cache_n', 0), finish=c['finish_reason'], md5=hashlib.md5(txt.encode()).hexdigest()[:8], text=txt if part == 'code' else txt[-1500:])
        json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1); s = sums.setdefault(part, [0, 0, 0, 0]); s[0] += ok; s[1] += 1; s[2] += tm['predicted_n']; s[3] += c['finish_reason'] == 'length'
        if not ok: print(f"  wrong: {part}/{name} ({tm['predicted_n']} tokens, {c['finish_reason']})", flush=True)
    for p, s in sums.items(): print(f"{p:8s} {s[0]:3d} of {s[1]:3d}, {s[2] / s[1]:6.0f} tokens per task, {s[3]} cut off")
    print(f"all      {sum(s[0] for s in sums.values())} of {sum(s[1] for s in sums.values())}, {time.time() - t0:.0f} s")
