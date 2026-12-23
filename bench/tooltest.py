"""Requests whose sampling goes through the grammar or the reasoning budget: prints one hash per answer, compare two runs of the server
(LLAMA_SAMPLING_PREFILTER=0 / 1). usage: tooltest.py <url> <tag>"""
import hashlib, json, sys, urllib.request
U, tag = sys.argv[1], sys.argv[2]
def tool(name, desc, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": list(props)}}}
T = [tool("get_weather", "Current weather in a city", city={"type": "string"}, unit={"type": "string", "enum": ["celsius", "fahrenheit"]}),
     tool("write_file", "Write a text file", path={"type": "string"}, content={"type": "string"})]
C = [("auto call", "What is the weather in Berlin and in Lisbon right now, in celsius?", {"tools": T}),
     ("auto long call", "Write a Python script with a function that merges two sorted lists and save it as merge.py.", {"tools": T}),
     ("forced call", "Hello, how are you?", {"tools": T, "tool_choice": "required"}),
     ("json schema", "Name three planets with their radius in km.", {"response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": {
         "type": "object", "properties": {"planets": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "radius_km": {"type": "integer"}},
         "required": ["name", "radius_km"]}}}, "required": ["planets"]}}}}),
     ("think budget 40", "How many prime numbers are there below 60?", {"thinking_budget_tokens": 40, "think": 1}),
     ("think + tools", "Is it warmer in Oslo or in Rome today?", {"tools": T, "think": 1})]
for name, prompt, extra in C:
    for temp in (0, 0.7):
        e = dict(extra)
        b = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 400, "temperature": temp, "top_p": 0.95, "seed": 7, "cache_prompt": False,
             "chat_template_kwargs": {"enable_thinking": bool(e.pop("think", 0))}} | e
        d = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
        m, t = d["choices"][0]["message"], d["timings"]
        s = json.dumps([m.get("reasoning_content"), m.get("content"), [c["function"] for c in m.get("tool_calls") or []]], ensure_ascii=False)
        print(f"{tag} {name} T={temp}: {hashlib.md5(s.encode()).hexdigest()[:6]} {t['predicted_n']} tok {t['predicted_per_second']:.1f} t/s, {d['choices'][0]['finish_reason']}, {len(m.get('tool_calls') or [])} calls, thought {len(m.get('reasoning_content') or '')} chars", flush=True)
