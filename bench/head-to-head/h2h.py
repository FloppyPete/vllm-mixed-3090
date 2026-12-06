#!/usr/bin/env python3
"""Head-to-head prompt set against an OpenAI-compatible endpoint (stdlib only).
Usage: h2h.py <label> [base_url]   -> writes results_<label>.json
Same sampling for every model: temperature 0.6, top_p 1.0, seed 1234, default thinking (on), max_tokens 8192.
(Temperature 0 is avoided: the Unbound model card warns it loops at 0.)"""
import json, sys, time, re, random, subprocess, tempfile, os, urllib.request

LABEL = sys.argv[1]
BASE = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000/v1").rstrip("/")
SAMPLING = dict(temperature=0.6, top_p=1.0, seed=1234, max_tokens=8192)

def build_passage():
    rnd = random.Random(7)
    systems = ["billing-core","auth-edge","search-indexer","notification-relay","report-builder","payments-ledger","media-resizer","audit-trail"]
    teams = ["Platform","Data","Mobile","Security","Support","Finance"]
    paras = []
    paras.append("INCIDENT REVIEW 2026-114 (internal). Reference code NX-"+str(rnd.randint(10000,99999))+". This document reviews the service disruption that affected the customer portal on 11 November 2026. It is written for engineers and managers who were not on the call.")
    paras.append("Summary of what happened. At 02:08 the on-call engineer was paged because login requests were failing for roughly one third of users. The first assumption was a database problem, so the Data team spent the first hour examining replication lag on the primary cluster, which turned out to be normal. At 03:20 a Security engineer noticed that the gateway node gw-7 was presenting a TLS certificate that had expired at 02:00 that night. The other gateway nodes had been renewed on schedule, but gw-7 had been left out of the renewal job after a migration in September. The certificate was replaced at 07:00 and the portal fully recovered. Total customer-facing downtime was 4 hours 52 minutes.")
    filler_openers = ["During the incident","In the hours that followed","Looking back at the timeline","As part of the investigation","Based on the monitoring data","According to the support queue"]
    for i in range(14):
        s1, s2 = rnd.sample(systems,2); t = rnd.choice(teams)
        mins = rnd.randint(7,55); pct = rnd.randint(2,41); tix = rnd.randint(12,380)
        paras.append(f"{filler_openers[i%len(filler_openers)]}, the {t} team reviewed the behaviour of {s1} and {s2}. Latency for {s1} rose by {pct} percent for about {mins} minutes, but this was traced to clients retrying failed logins rather than to a fault in the service itself. The support queue received {tix} tickets in that window, most of them asking whether their data was safe. {s2} continued to process background jobs normally, and no records were lost or duplicated. The {t} team documented its findings in the shared tracker and agreed that no change to {s1} was needed. One minor observation was that dashboards for {s2} did not show the retry storm clearly, so a follow-up task was opened to add a retry-rate panel; this task is unrelated to the root cause and has low priority.")
    paras.append("Cost. The finance team estimates the direct cost of the incident, including service credits and extra support staffing, at 18,400 dollars. Indirect costs were not estimated.")
    paras.append("Actions. Three actions were agreed: (1) add every gateway node to a single certificate inventory with an alert 21 days before expiry; (2) make the on-call runbook check certificate dates before database diagnostics; (3) hold a short training session for new on-call engineers by the end of January. The owner of all three actions is the Security team lead, Priya Raman.")
    return "\n\n".join(paras)

PASSAGE = build_passage()

TOOLS = [
 {"type":"function","function":{"name":"set_light","description":"Turn a light on or off and optionally set brightness.","parameters":{"type":"object","properties":{"room":{"type":"string"},"state":{"type":"string","enum":["on","off"]},"brightness":{"type":"integer","minimum":0,"maximum":100}},"required":["room","state"]}}},
 {"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}},
]

def grade_tool(msg, calls):
    if not calls: return False, "no tool call produced"
    names = []
    for c in calls:
        try:
            a = json.loads(c["function"]["arguments"])
        except Exception as e:
            return False, f"arguments not valid JSON: {c['function']['arguments'][:80]}"
        n = c["function"]["name"]; names.append(n)
        if n == "set_light":
            if not (isinstance(a.get("room"),str) and a.get("state") in ("on","off")): return False, f"bad set_light args {a}"
            if "brightness" in a and not isinstance(a["brightness"],int): return False, f"brightness not int {a}"
        elif n == "get_weather":
            if not isinstance(a.get("city"),str): return False, f"bad get_weather args {a}"
        else: return False, f"unknown tool {n}"
    ok = "set_light" in names and "get_weather" in names
    return ok, f"calls={names}" + ("" if ok else " (missing one of the two requested calls)")

def run_py_tests(text):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    if not m: return False, "no code block"
    code = max(m, key=len)
    test = code + "\n\nassert longest_common_prefix(['flower','flow','flight'])=='fl'\nassert longest_common_prefix(['dog','racecar','car'])==''\nassert longest_common_prefix([])==''\nassert longest_common_prefix(['a'])=='a'\nassert longest_common_prefix(['abc','abc','abcd'])=='abc'\nprint('OK')\n"
    with tempfile.NamedTemporaryFile('w',suffix='.py',delete=False) as f: f.write(test); p=f.name
    try:
        r = subprocess.run([sys.executable,p],capture_output=True,text=True,timeout=10)
        os.unlink(p)
        return ("OK" in r.stdout), (r.stdout+r.stderr).strip()[-120:]
    except Exception as e: return False, str(e)

def g_math(text, _c):
    t = text.lower()
    ok = bool(re.search(r"2\s*(\\text\{\s*)?(hours?|hrs?|h)\b[\s}\\text{]*(and\s*)?36|2\.6\b|156 minutes",t))
    return ok, "expected 2 h 36 min (2.6 h)"

def g_summary(text,_c):
    t=text.lower()
    a = ("certificate" in t and ("gw-7" in t or "gateway" in t)); b = bool(re.search(r"4\s*(hours?|h|hrs?)\s*(and\s*)?52|292 minutes",t))
    bullets = [l for l in text.strip().splitlines() if re.match(r"\s*([-*•]|\d+[.)])\s+",l)]
    ok = a and b and len(bullets)==3
    return ok, f"root_cause={a} downtime={b} bullets={len(bullets)} (need 3)"

def g_format(text,_c):
    lines=[l.rstrip() for l in text.strip().splitlines()]
    if len(lines)!=4: return False, f"{len(lines)} lines, need 4"
    ok = lines[0]=="ALPHA" and lines[1]=="10" and re.fullmatch(r"blue,\s?green,\s?red",lines[2]) is not None and lines[3]=="DONE"
    return ok, f"lines={lines}"

def g_long(text,_c):
    w=len(text.split()); ok = 450<=w<=800
    return ok, f"{w} words (target ~600, accept 450-800)"

PROMPTS = [
 dict(id="a_tool", msgs=[{"role":"user","content":"It's dark in the living room. Turn the living room light on at 60 percent brightness, and also tell me the current weather in Paris in celsius."}], tools=TOOLS, grade=lambda t,c: grade_tool(t,c)),
 dict(id="b_code", msgs=[{"role":"user","content":"Write a Python function longest_common_prefix(strs: list[str]) -> str that returns the longest common prefix of a list of strings ('' if none or the list is empty). Reply with one python code block only."}], grade=lambda t,c: run_py_tests(t)),
 dict(id="c_math", msgs=[{"role":"user","content":"A tank is filled by pipe A in 6 hours alone and by pipe B in 4 hours alone. A drain C empties a full tank in 12 hours. With A, B and C all open at the start, the tank is empty. After exactly 1 hour, drain C is closed. How long in total (from the start) until the tank is full? Give the final answer in hours and minutes."}], grade=g_math),
 dict(id="d_summary", msgs=[{"role":"user","content":""+os.environ.get("RUNTAG","")+"Summarize the following incident review in exactly 3 bullet points (start each with '- '). One bullet must state the root cause and one must state the total customer-facing downtime.\n\n"+PASSAGE}], grade=g_summary),
 dict(id="e_format", msgs=[{"role":"user","content":"Reply with exactly 4 lines and nothing else.\nLine 1: the word ALPHA in uppercase.\nLine 2: the number of letters in the word 'strawberry', as digits.\nLine 3: the three primary colors of light, lowercase, alphabetical order, comma-separated.\nLine 4: the word DONE."}], grade=g_format),
 dict(id="f_long", msgs=[{"role":"user","content":"Write a story of about 600 words about a lighthouse keeper who finds a message in a bottle. Plain prose, no headings."}], grade=g_long),
]

def call(p):
    body = dict(model=MODEL, messages=p["msgs"], stream=True, stream_options={"include_usage":True}, **SAMPLING)
    if "tools" in p: body["tools"]=p["tools"]; body["tool_choice"]="auto"
    req = urllib.request.Request(BASE+"/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0=time.perf_counter(); tfirst=None; tcontent=None; content=""; reasoning=""; calls={}; usage=None; finish=None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line=raw.decode().strip()
            if not line.startswith("data:"): continue
            d=line[5:].strip()
            if d=="[DONE]": break
            j=json.loads(d)
            if j.get("usage"): usage=j["usage"]
            if not j.get("choices"): continue
            ch=j["choices"][0]; dl=ch.get("delta",{})
            if ch.get("finish_reason"): finish=ch["finish_reason"]
            rc=dl.get("reasoning_content") or dl.get("reasoning")
            c=dl.get("content")
            tc=dl.get("tool_calls")
            if (rc or c or tc) and tfirst is None: tfirst=time.perf_counter()-t0
            if rc: reasoning+=rc
            if c:
                if tcontent is None: tcontent=time.perf_counter()-t0
                content+=c
            if tc:
                for x in tc:
                    e=calls.setdefault(x.get("index",0),{"function":{"name":"","arguments":""}})
                    f=x.get("function",{})
                    if f.get("name"): e["function"]["name"]+=f["name"]
                    if f.get("arguments"): e["function"]["arguments"]+=f["arguments"]
    total=time.perf_counter()-t0
    ct=(usage or {}).get("completion_tokens"); pt=(usage or {}).get("prompt_tokens")
    return dict(ttft_s=tfirst, first_answer_s=tcontent, total_s=total, prompt_tokens=pt, completion_tokens=ct,
                decode_tok_s=(ct-1)/(total-tfirst) if ct and tfirst and total>tfirst else None,
                prefill_tok_s=(pt/tfirst) if pt and tfirst else None, finish=finish,
                content=content, reasoning_chars=len(reasoning), reasoning=reasoning, tool_calls=[calls[k] for k in sorted(calls)])

models=json.load(urllib.request.urlopen(BASE+"/models"))["data"]; MODEL=models[0]["id"]
print("served model:",MODEL, flush=True)
# warmup (also loads kernels); not recorded
try: call(dict(msgs=[{"role":"user","content":"Say hi."}]))
except Exception as e: print("warmup failed",e)
out=dict(label=LABEL, model=MODEL, sampling=SAMPLING, thinking="default (on)", started=time.strftime("%Y-%m-%d %H:%M:%S"), results=[])
for p in PROMPTS:
    try:
        r=call(p); 
        r["pass"],r["grade_note"]=p["grade"](r["content"],r["tool_calls"])
    except Exception as e:
        r=dict(error=str(e),**{"pass":False,"grade_note":"error"})
    r["id"]=p["id"]; out["results"].append(r)
    print(p["id"], "PASS" if r["pass"] else "FAIL", {k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items() if k in("ttft_s","decode_tok_s","prefill_tok_s","total_s","completion_tokens","prompt_tokens")}, r["grade_note"], flush=True)
json.dump(out,open(f"results_{LABEL}.json","w"),indent=1)
print("saved results_%s.json"%LABEL)
