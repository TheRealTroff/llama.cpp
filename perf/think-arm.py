#!/usr/bin/env python3
# perf/think-arm.py <port> <raw prompt file> <out json> <label> <max_tokens> - the thinking-on arm of run-prod-pick.sh:
# the prompt as ONE chat turn through /v1/chat/completions (the server's template, thinking on), streamed, greedy, to
# the natural stop. Each chunk's cumulative timings are booked to think / prose / code (inside a ``` fence); a round
# that straddles a boundary lands on the earlier segment (session.py's rule). Two shas: thinking text, answer text.
import hashlib, json, sys, urllib.request

port, raw, out, label, cap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
msgs = [{"role": "user", "content": open(raw).read().strip()}]

def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=7200)

rendered = json.load(post("/apply-template", {"messages": msgs})).get("prompt", "")
think, content, finish, last = "", "", None, {}
seg = {k: [0, 0.0, 0, 0] for k in ("think", "prose", "code")}  # n, ms, draft_n, draft_acc
prev = (0, 0.0, 0, 0)
with post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": cap, "stream": True,
                                   "timings_per_token": True}) as r:
    for line in r:
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if "error" in d:
            print(f"[{label}] ERROR", json.dumps(d["error"])[:160]); sys.exit(0)
        kind = None
        for ch in d.get("choices", []):
            delta = ch.get("delta", {})
            finish = ch.get("finish_reason") or finish
            if delta.get("reasoning_content"):
                think += delta["reasoning_content"]; kind = "think"
            if delta.get("content"):
                was_code = content.count("```") % 2 == 1
                content += delta["content"]
                kind = "code" if was_code or content.count("```") % 2 == 1 else "prose"
        t = d.get("timings")
        if t:
            last = t
            cur = (t.get("predicted_n", 0), t.get("predicted_ms", 0.0), t.get("draft_n", 0), t.get("draft_n_accepted", 0))
            k = kind or ("prose" if content else "think")
            for i in range(4):
                seg[k][i] += cur[i] - prev[i]
            prev = cur

sha = lambda s: hashlib.sha1(s.encode()).hexdigest()[:12]
ans = [seg["prose"][i] + seg["code"][i] for i in range(4)]
tot = [seg["think"][i] + ans[i] for i in range(4)]
tps = lambda s: 1000.0 * s[0] / s[1] if s[1] else 0.0
json.dump({"label": label, "rendered_head": rendered[:200], "rendered_tail": rendered[-80:], "think": think, "content": content,
           "finish": finish, "timings": last, "seg": seg, "sha_think": sha(think), "sha_answer": sha(content)},
          open(out, "w"), indent=1)
# the tail of the rendered prompt is the proof of the regime: '<think>\n' = thinking on, '</think>\n\n' = off
on = rendered.endswith("<think>\n")
print("[%-22s] think %4d @ %5.2f  answer %4d @ %5.2f  %6.3f t/s  acc=%5.1f%%  n=%d  %s%s  sha1=%s/%s"
      % (label, seg["think"][0], tps(seg["think"]), ans[0], tps(ans), tps(tot), 100.0 * tot[3] / tot[2] if tot[2] else 0.0, tot[0],
         "" if finish == "stop" else f"finish={finish} ", "" if on else "TEMPLATE NOT THINKING-ON ", sha(think), sha(content)))
