# evsim.py <server log of a pinned depth-15 run with DFLASH_CONF_LOG=1, -lv 5> [c3 c7 c15 d3 d7 d15]
# Offline pricing of pick rules on a pinned-depth trace: each round has the drafter's 15 confidences and the accepted
# count a, so any verify depth k <= 15 would have committed min(a, k) + 1 (round boundaries are the trace's).
import re, sys, math
log = sys.argv[1]
rounds = []; conf = None
for line in open(log, errors="replace"):
    m = re.search(r"dflash-conf seq=\d+ n=(\d+) (.*)$", line)
    if m:
        conf = [float(x.split("/")[0]) for x in m.group(2).split()]; continue
    m = re.search(r"accepted (\d+)/(\d+) draft tokens, new n_tokens", line)
    if m and conf is not None:
        a, n = int(m.group(1)), int(m.group(2))
        if n == 15 and len(conf) == 15: rounds.append((conf, a))
        conf = None
N = len(rounds)
print("rounds %d  committed/rd at 15: %.2f  all 15 accepted %.1f%%  >=7 accepted %.1f%%" % (N, sum(a + 1 for _, a in rounds) / N, 100 * sum(a == 15 for _, a in rounds) / N, 100 * sum(a >= 7 for _, a in rounds) / N))
# conditional acceptance by position group and confidence bin
def binf(p):  # fine top bins
    return 0 if p < 0.5 else 1 if p < 0.7 else 2 if p < 0.9 else 3 if p < 0.99 else 4 if p < 0.999 else 5
names = ["<.5", ".5-.7", ".7-.9", ".9-.99", ".99-.999", ">=.999"]
groups = [("pos 1", 0, 0), ("pos 2-3", 1, 2), ("pos 4-7", 3, 6), ("pos 8-15", 7, 14)]
print("acceptance given the prefix was accepted, by position group x confidence (count):")
for gname, lo, hi in groups:
    hit = [0] * 6; cnt = [0] * 6
    for conf, a in rounds:
        for i in range(lo, hi + 1):
            if a >= i:  # position i reached (all before accepted)
                b = binf(conf[i]); cnt[b] += 1; hit[b] += a > i
    print("  %-9s " % gname + "  ".join("%s %.2f (%d)" % (names[b], hit[b] / cnt[b] if cnt[b] else 0, cnt[b]) for b in range(6)))
# costs: verify cost by depth (ms) excluding the drafter, drafter cost by block
c3, c7, c15, d3, d7, d15 = [float(x) for x in sys.argv[2:8]] if len(sys.argv) >= 8 else (95.0, 125.0, 200.0, 11.0, 14.0, 30.0)
vc = {3: c3 - d3, 7: c7 - d7, 15: c15 - d15}; dc = {3: d3, 7: d7, 15: d15}
def run(block_rule, pick_rule, label):
    tok = ms = 0.0; hist = {}; bh = {}
    last_k, last_full = 3, False
    state = {}
    for conf, a in rounds:
        b = block_rule(last_k, last_full)
        k = pick_rule(conf[:b], b, state)
        acc = min(a, k)
        tok += acc + 1; ms += vc[k] + dc[b]
        pick_rule.update(conf, k, acc, state) if hasattr(pick_rule, "update") else None
        hist[k] = hist.get(k, 0) + 1; bh[b] = bh.get(b, 0) + 1
        last_k, last_full = k, acc >= k
    print("  %-52s %6.2f t/s  k %s  b %s" % (label, 1000 * tok / ms, dict(sorted(hist.items())), dict(sorted(bh.items()))))
    return 1000 * tok / ms
hyb = lambda lk, lf: 7 if (lk >= 4 or lf) else 3
def deep_after(th):
    return lambda lk, lf: 15 if (lk >= th and lf) else (7 if (lk >= 4 or lf) else 3)
# the controller's EV rule with a calibration table q[group][bin], learned online from verified positions only
def ev_rule(seed, bins, ngrp, widths, n0=10.0, learn=True):
    grp = (lambda i: 0 if i == 0 else 1 if i <= 2 else 2) if ngrp == 3 else (lambda i: 0 if i == 0 else 1 if i <= 2 else 2 if i <= 6 else 3)
    def pick(conf, b, st):
        if "hit" not in st:
            st["hit"] = [[n0 * q for q in row] for row in seed]; st["cnt"] = [[n0] * len(row) for row in seed]
        surv, etok, best, bs = 1.0, 1.0, 0, 0.0
        for k in range(1, b + 1):
            g, bn = grp(k - 1), bins(conf[k - 1])
            surv *= st["hit"][g][bn] / st["cnt"][g][bn]; etok += surv
            if k not in widths: continue
            sc = etok / (vc[k] + dc[b])
            if sc > bs: bs, best = sc, k
        return best or min(b, max(widths))
    def update(conf, k, acc, st):
        if not learn: return
        for i in range(k):
            g, bn = grp(i), bins(conf[i])
            if i < acc: st["hit"][g][bn] += 1; st["cnt"][g][bn] += 1
            elif i == acc: st["cnt"][g][bn] += 1; break
    pick.update = update
    return pick
b10 = lambda p: max(0, min(9, int(p * 10)))
seed3 = [[0.20,0.20,0.22,0.24,0.46,0.54,0.50,0.72,0.72,0.96],[0.20,0.20,0.22,0.32,0.35,0.38,0.45,0.55,0.60,0.88],[0.20,0.20,0.22,0.30,0.35,0.45,0.42,0.45,0.55,0.86]]
seed4 = seed3 + [seed3[2]]
print("costs: round at depth 3 / 7 / 15 = %.0f / %.0f / %.0f ms, of which drafter %.0f / %.0f / %.0f" % (c3, c7, c15, d3, d7, d15))
base = run(hyb, ev_rule(seed3, b10, 3, (3, 7)), "today: {3,7}, hybrid block")
run(lambda lk, lf: 7, lambda c, b, s: 7, "pinned 7")
run(lambda lk, lf: 15, lambda c, b, s: 15, "pinned 15")
run(deep_after(7), ev_rule(seed4, b10, 4, (3, 7, 15)), "deep tier as built (seed .86, 10 bins)")
# fitted seeds for group 4 with fine bins come from the table above: tried as fixed thresholds too
def thr(tau, kind):
    def pick(conf, b, st):
        if b < 15: return ev3(conf, b, st)
        x = min(conf[7:15]) if kind == "min" else math.prod(conf[7:15])
        if min(conf[:7]) >= 0.9 and x >= tau: return 15
        return ev3(conf[:7], 7, st)
    pick.update = lambda conf, k, acc, st: ev3.update(conf, min(k, 7), min(acc, 7), st)
    return pick
ev3 = ev_rule(seed3, b10, 3, (3, 7))
for th in (7,):
    for kind, taus in (("min", (0.5, 0.7, 0.8, 0.9, 0.95)), ("prod", (0.2, 0.3, 0.4, 0.5, 0.6, 0.7))):
        for tau in taus:
            run(deep_after(th), thr(tau, kind), "deep after full %d, verify 15 if %s(conf 8..15) >= %.2f" % (th, kind, tau))
# oracle with the same block rule, and the unconstrained oracle
def orc(conf, b, st): return 0
def run_oracle(widths, label):
    tok = ms = 0.0
    for conf, a in rounds:
        k = max(widths, key=lambda k: (min(a, k) + 1) / (vc[k] + dc[k]))
        tok += min(a, k) + 1; ms += vc[k] + dc[k]
    print("  %-52s %6.2f t/s" % (label, 1000 * tok / ms))
run_oracle((3, 7), "perfect choice {3,7}"); run_oracle((3, 7, 15), "perfect choice {3,7,15}")

# ---- fine bins + fitted seeds, fitted on the first half of the trace and scored on the second half ----
print("\nfine-bin EV rule (bins <.5 .5-.7 .7-.9 .9-.99 .99-.999 >=.999), seeds fitted on the first half, scored on the second:")
def fit(rs, ngrp):
    grp = (lambda i: 0 if i == 0 else 1 if i <= 2 else 2) if ngrp == 3 else (lambda i: 0 if i == 0 else 1 if i <= 2 else 2 if i <= 6 else 3)
    hit = [[1.0] * 6 for _ in range(ngrp)]; cnt = [[2.0] * 6 for _ in range(ngrp)]
    for conf, a in rs:
        for i in range(15):
            if a >= i: cnt[grp(i)][binf(conf[i])] += 1; hit[grp(i)][binf(conf[i])] += a > i
    return [[h / c for h, c in zip(hr, cr)] for hr, cr in zip(hit, cnt)]
half = N // 2
allr = rounds
for tag, tr, te in (("fit 1st half, score 2nd", allr[:half], allr[half:]), ("fit 2nd half, score 1st", allr[half:], allr[:half])):
    rounds = te
    print(" " + tag + " (%d rounds)" % len(te))
    s3, s4 = fit(tr, 3), fit(tr, 4)
    b0 = run(hyb, ev_rule(seed3, b10, 3, (3, 7)), "today: {3,7}, 10 bins, corpus seed")
    b1 = run(hyb, ev_rule(s3, binf, 3, (3, 7)), "{3,7}, fine bins, fitted seed")
    run(hyb, ev_rule(s3, binf, 3, (3, 7), learn=False), "{3,7}, fine bins, fitted seed, no online learning")
    for th in (4, 7):
        run(deep_after(th), ev_rule(s4, binf, 4, (3, 7, 15)), "{3,7,15}, fine bins, deep block after a full %d" % th)
    run(lambda lk, lf: 15 if (lk >= 7 or (lk >= 4 and lf)) else (7 if (lk >= 4 or lf) else 3), ev_rule(s4, binf, 4, (3, 7, 15)), "{3,7,15}, fine bins, deep after 7 or a full 4+")
    run(lambda lk, lf: 15 if (lk >= 4 or lf) else 3, ev_rule(s4, binf, 4, (3, 7, 15)), "{3,7,15}, fine bins, block 15 wherever 7 today")
    run(lambda lk, lf: 15, ev_rule(s4, binf, 4, (3, 7, 15)), "{3,7,15}, fine bins, always draft 15")
    run_oracle((3, 7), "perfect choice {3,7}"); run_oracle((3, 7, 15), "perfect choice {3,7,15}")
    print("   fitted q, pos 8-15: " + " ".join("%.2f" % q for q in s4[3]) + " | pos 4-7: " + " ".join("%.2f" % q for q in s4[2]))

# ---- the form that leaves the pick untouched: 10 bins everywhere, only the 8+ group's seed fitted ----
rounds = allr
print("\n10 bins, groups 1-3 = today's seed, group 8+ seed fitted (whole trace, and by half):")
g4 = [0.36, 0.36, 0.36, 0.36, 0.36, 0.46, 0.46, 0.61, 0.61, 0.94]
for tag, rs in (("all", allr), ("1st half", allr[:half]), ("2nd half", allr[half:])):
    rounds = rs
    b = run(hyb, ev_rule(seed3, b10, 3, (3, 7)), tag + ": today {3,7}")
    d = run(deep_after(7), ev_rule(seed3 + [g4], b10, 4, (3, 7, 15)), tag + ": {3,7,15}, 8+ seed fitted")
    e = run(deep_after(7), ev_rule(seed4, b10, 4, (3, 7, 15)), tag + ": {3,7,15}, 8+ seed .86 (as built)")
    print("     -> %+.1f%% fitted, %+.1f%% as built" % (100 * (d / b - 1), 100 * (e / b - 1)))
