"""Would a suffix tree over EARLIER answers help? xtree.py gen <url> <out.json>  |  xtree.py sim <out.json>
gen: five topics, six separate chats each (no shared history, the same person comes back to the same project): the best realistic case.
sim: per position the longest match in the own request (what the automaton of 0068 sees) and in all earlier answers; longest match found with a hash of n-grams."""
import json, sys, time, urllib.request
TOPICS = {
 'ktor': ["Write a small Ktor server in Kotlin with a GET /health and a CRUD API for notes kept in memory. Show the complete Main.kt.", "Write a Ktor route module for users with create, get by id, list and delete, using kotlinx.serialization data classes and an in-memory repository.",
          "Add JWT authentication to a Ktor server: show the plugin configuration and a protected route.", "Write unit tests for a Ktor notes API with testApplication: create, get, list, delete, 404.",
          "Write a Ktor client in Kotlin that calls a REST API for notes (create, list, delete) and retries on errors.", "Show a Gradle Kotlin DSL build file for a Ktor server with serialization, authentication and tests, and explain every dependency briefly."],
 'bash': ["Write a bash script that backs up /etc and /var/lib/app to a dated tar.gz, keeps the last 7 backups and logs to syslog.", "Write a bash script that checks the free space of all mounted file systems and exits with 1 when one is above 90 percent.",
          "Write a systemd service and timer that run /usr/local/bin/backup.sh every night at 03:15 with hardening options.", "Write a bash script that restarts a systemd service when its HTTP health check fails three times in a row.",
          "Write a bash script with getopts that syncs a directory to a remote host with rsync, with a dry-run option and a lock file.", "Write a bash script that lists the ten largest directories below a path and sends the result to a webhook with curl."],
 'python': ["Write a Python class for an LRU cache with a time to live per entry, with type hints and tests.", "Write a Python script that reads a CSV file with columns date, category, amount and prints a monthly summary per category.",
            "Write a FastAPI application with CRUD endpoints for tasks, Pydantic models and an in-memory store.", "Write pytest tests for a FastAPI tasks API: create, get, update, delete, validation errors.",
            "Write a Python async downloader with aiohttp, a limit of concurrent downloads, retries with backoff and a progress line.", "Write a Python command line tool with argparse that finds duplicate files below a directory by size and SHA-256."],
 'compose': ["Write a docker compose file for Nextcloud with PostgreSQL and Redis, volumes, health checks and restart policies.", "Write a docker compose file for Grafana, Prometheus and node_exporter with a minimal prometheus.yml.",
             "Write a docker compose file for Gitea with PostgreSQL and explain the environment variables.", "Write a docker compose file for Vaultwarden behind Caddy with automatic HTTPS, including the Caddyfile.",
             "Write a docker compose file for a Postgres database with a nightly pg_dump container and explain how to restore.", "How do I move a docker compose stack with named volumes to another host? Give the exact commands."],
 'chat-ru': ["Объясни простыми словами, чем отличается RAID 1 от RAID 5 и что выбрать для домашнего сервера.", "Что такое ZFS scrub, как часто его запускать и что делать, если он нашёл ошибки?", "Чем LXC-контейнер в Proxmox отличается от виртуальной машины и когда что выбирать?",
             "Как правильно организовать резервное копирование домашнего сервера по правилу 3-2-1?", "Объясни, как работает WireGuard и чем он отличается от OpenVPN.", "Посоветуй, как разделить домашнюю сеть на VLAN: гости, умный дом, серверы."]}
def post(url, path, d, t=1800): return json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=t))
def gen(url, out):
    R = []
    for j in range(6):
        for k, qs in TOPICS.items():
            r = post(url, '/v1/chat/completions', {"messages": [{"role": "user", "content": qs[j]}], "temperature": 0, "max_tokens": 4000}); m = r['choices'][0]['message']; tm = r['timings']
            txt = '<think>\n' + (m.get('reasoning_content') or '') + '\n</think>\n\n' + (m.get('content') or '')
            R.append(dict(topic=k, q=qs[j], ms=tm['predicted_ms'], n=tm['predicted_n'], pt=post(url, '/tokenize', {"content": qs[j]})['tokens'], t=post(url, '/tokenize', {"content": txt})['tokens']))
            json.dump(R, open(out, 'w')); print(f"{k} {j}: {tm['predicted_n']} tokens, {1000 * tm['predicted_n'] / tm['predicted_ms']:.1f} t/s", flush=True)
def sim(f, order=lambda r: 0):
    R = json.load(open(f)); N = [48, 32, 24, 16, 12, 8]
    # ms: 1/2/3 drafted tokens 20.8/26.7/33.2 (0117 log), head round 22.8 with 1.76 tokens
    P = {1: 20.8, 2: 26.7, 3: 33.2}; HR, HT = 22.8, 77.3 * 22.8 / 1000
    def longest(ix, t, i):
        for n in N:
            if i + 1 >= n:
                e = ix.get((n, tuple(t[i + 1 - n:i + 1])))
                if e is not None: return n, e
        return 0, None
    for M in (12, 16, 24, 32):
        G = {}; tot = dict(own=[0, 0.0], both=[0, 0.0]); cov = dict(own=0, both=0); acc = {'own': [0, 0], 'past': [0, 0]}; per = {}
        for r in R:
            t = r['pt'] + r['t']; n0 = len(r['pt'])
            for mode in ('own', 'both'):
                own = {}; done = 0; i = n0; ms = 0.0
                def fill(upto):
                    nonlocal done
                    while done <= upto:
                        for n in N:
                            if done + 1 >= n: own[(n, tuple(t[done + 1 - n:done + 1]))] = (t, done)
                        done += 1
                lock = None
                while i < len(t) - 1:
                    fill(i - 1); src = 'own'
                    if lock and lock[1] < len(lock[0]) and lock[0][lock[1]] == t[i]: n, e, src = 99, lock, lock[2]; e = (lock[0], lock[1])
                    else:
                        n, e = longest(own, t, i)
                        if mode == 'both' and n < M:
                            n, e = longest(G, t, i); src = 'past'
                    if n >= M and e:
                        a, k = e; d = min(3 if n > M else 1, len(a) - k - 1, (i - k - 1) if a is t else 9)
                        if d > 0:
                            g = 0
                            while g < d and i + 1 + g < len(t) and a[k + 1 + g] == t[i + 1 + g]: g += 1
                            ms += P[d]; i += g + 1; cov[mode] += g + 1; lock = (a, k + g + 1, src) if g == d else None
                            if mode == 'both': acc[src][0] += g; acc[src][1] += d
                            continue
                    lock = None; ms += HR; i += HT
                    i = int(i) + (hash((i // 1, len(t))) % 100 < 100 * (i % 1))
                tot[mode][0] += len(t) - n0; tot[mode][1] += ms; per.setdefault(r['topic'], {}).setdefault(mode, []).append(ms)
            for j in range(n0, len(t)):
                for n in N:
                    if j + 1 >= n: G[(n, tuple(t[j + 1 - n:j + 1]))] = (t, j)
        v = {m: 1000 * x[0] / x[1] for m, x in tot.items()}
        print(f"minimum {M:2d}: own request {v['own']:.2f} t/s, with earlier answers {v['both']:.2f} t/s ({100 * (v['both'] / v['own'] - 1):+.2f} %), tokens from suffix rounds {100 * cov['own'] / tot['own'][0]:.1f} -> {100 * cov['both'] / tot['own'][0]:.1f} %, "
              f"drafts right: own {acc['own'][0]}/{acc['own'][1]}, earlier {acc['past'][0]}/{acc['past'][1]}; " + ', '.join(f"{k} {100 * (sum(x['own']) / sum(x['both']) - 1):+.1f}" for k, x in per.items()))
if __name__ == '__main__':
    gen(sys.argv[2], sys.argv[3]) if sys.argv[1] == 'gen' else sim(sys.argv[2])
