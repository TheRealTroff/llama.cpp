#!/usr/bin/env python3
"""drafter-pair.py - compare drafter files on a pinned-depth session replay (perf/run-session.sh with LV=5).

  drafter-pair.py <depth> <name>=<TAG> [<name>=<TAG> ...]        (the first arm is the base)
reads <TAG>-d<depth>-p1.json and .server.log (or .server.log.zst) from kvquant-experiments/results, or from
OUT=<dir>[:<dir>...], first hit wins (an offloaded run against a new local one:
OUT=/Users/troff/play/kvquant-experiments/results:/Volumes/offload/play-archive/kvquant-experiments/drafterf16-nov16).

A pinned depth fixes the verify width, not the text: two drafter files can land on different texts in the
same turn (pilot10, Turbo4: about half the turns; edit11, Turbo4: none; pilot10, f16 KV: 3 of 37 - see
perf/dspine.md "Drafter weight precision"). The whole-session numbers of two drafters are then not over the
same tokens, and that alone moves committed-per-round by several percent. The paired number is taken on the
COMMON PREFIX of every turn: the tokens both arms committed before their texts part (token ids from the
'next token' debug lines, hence LV=5), rounds counted by their start position. Same tokens, same positions,
only the drafter differs. Interval = bootstrap over 128-token blocks of that prefix.
"""
import json, os, random, re, subprocess, sys

OUT = os.environ.get("OUT", "/Users/troff/play/kvquant-experiments/results").split(":")
KINDS = ("think", "prose", "code", "tool")
BLOCK = 128
RE_TOK = re.compile(rb"task (\d+) \| n_gen = (\d+), n_remaining = -?\d+, next token:\s*(\d+)")
RE_ACC = re.compile(rb"task (\d+) \| accepted (\d+)/(\d+) draft tokens")
RE_PROF = re.compile(rb"spec-prof (\w+)\s+n =\s*(\d+), avg =\s*[\d.]+ ms, total =\s*([\d.]+) ms")


def find(name):
    for d in OUT:
        for cand in (f"{d}/{name}", f"{d}/{name}.zst"):
            if os.path.exists(cand):
                return os.path.realpath(cand)
    sys.exit(f"{name}[.zst] not found in {OUT}")


def server_log(path):
    if path.endswith(".zst"):
        return subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE).stdout
    return open(path, "rb")


def load(tag, depth):
    rows = json.load(open(find(f"{tag}-d{depth}-p1.json")))["rows"]
    tasks, order, prof = {}, [], {}
    for line in server_log(find(f"{tag}-d{depth}-p1.server.log")):
        m = RE_TOK.search(line)
        if m:
            t = int(m.group(1))
            if t not in tasks:
                tasks[t] = {"tok": {}, "rounds": []}; order.append(t)
            tasks[t]["tok"][int(m.group(2))] = int(m.group(3))
            continue
        m = RE_ACC.search(line)
        if m:
            t = tasks[int(m.group(1))]
            t["rounds"].append((int(m.group(2)), int(m.group(3)), max(t["tok"])))   # accepted, drafted, tokens committed at the round's end
            continue
        m = RE_PROF.search(line)
        if m:
            n, tot = prof.get(m.group(1).decode(), (0, 0.0))
            prof[m.group(1).decode()] = (n + int(m.group(2)), tot + float(m.group(3)))
    turns = []
    for t in order:
        ids = [tasks[t]["tok"][i] for i in sorted(tasks[t]["tok"])]
        turns.append((ids, tasks[t]["rounds"]))
    assert len(turns) == len(rows), (tag, len(turns), len(rows))
    return rows, turns, prof


def main():
    depth = int(sys.argv[1])
    arms = [a.split("=", 1) for a in sys.argv[2:]]
    data = {name: load(tag, depth) for name, tag in arms}
    base = arms[0][0]
    brows, bturns, _ = data[base]

    print(f"depth {depth}; whole session, each arm on ITS OWN text (not paired - the texts part on some turns)")
    print(f"{'arm':<6} {'tokens':>6} {'rounds':>6} {'cmt/rd':>6} {'acc%':>5} {'t/s':>6} {'ms/rd':>6} {'draft ms':>8} {'=base':>6} | " + " | ".join(f"{k:>5} cmt/rd  acc%" for k in KINDS))
    for name, _ in arms:
        rows, turns, prof = data[name]
        n = sum(r["predicted_n"] for r in rows); ms = sum(r["predicted_ms"] for r in rows)
        dn = sum(r["draft_n"] for r in rows); da = sum(r["draft_acc"] for r in rows)
        nr = dn / depth
        dc = prof.get("draft_call", (0, 0.0))
        same = sum(1 for a, b in zip(bturns, turns) if a[0] == b[0])
        cells = []
        for k in KINDS:
            s = [sum(r["seg"][k][j] for r in rows) for j in range(4)]
            cells.append(f"{s[0] / (s[2] / depth) if s[2] else 0:12.2f} {100.0 * s[3] / s[2] if s[2] else 0:5.1f}")
        print(f"{name:<6} {n:>6d} {nr:>6.0f} {n / nr:>6.3f} {100.0 * da / dn:>5.1f} {1000.0 * n / ms:>6.2f} {ms / nr:>6.1f} {dc[1] / dc[0] if dc[0] else 0:>8.2f} {same:>3d}/{len(rows):<2d} | " + " | ".join(cells))

    random.seed(1)
    print(f"\nwhole session against {base}, turn by turn (same prompt per turn, the text may part inside it); bootstrap over turns:")
    for name, _ in arms[1:]:
        rows = data[name][0]
        pairs = [(a["predicted_n"], a["draft_n"] / depth, b["predicted_n"], b["draft_n"] / depth) for a, b in zip(brows, rows)]
        ratio = lambda ps: (sum(p[2] for p in ps) / sum(p[3] for p in ps)) / (sum(p[0] for p in ps) / sum(p[1] for p in ps))
        boots = sorted(ratio([random.choice(pairs) for _ in pairs]) for _ in range(10000))
        print(f"  {name:<6} committed per round {100.0 * (ratio(pairs) - 1):+.2f}%  95% [{100.0 * (boots[250] - 1):+.2f}%, {100.0 * (boots[9750] - 1):+.2f}%]")
    print(f"\npaired on the common prefix of every turn against {base} (same tokens, same positions):")
    print(f"{'arm':<6} {'tokens':>6} {'base rd':>7} {'arm rd':>7} {'base cmt/rd':>11} {'arm cmt/rd':>10} {'delta':>7} {'95% (blocks)':>18}   survival by position, base / arm (conditional, full rounds starting in the prefix)")
    for name, _ in arms[1:]:
        _, turns, _ = data[name]
        blocks, T, RB, RA = [], 0, 0, 0
        surv = {0: [0] * (depth + 2), 1: [0] * (depth + 2)}
        for (bi, br), (ai, ar) in zip(bturns, turns):
            F = next((i for i, (x, y) in enumerate(zip(bi, ai)) if x != y), min(len(bi), len(ai)))
            starts = []
            for side, rounds in enumerate((br, ar)):
                st, prev = [], 1                      # token 1 comes from the prefill logits; the first round starts after it
                for acc, n, end in rounds:
                    if prev < F:
                        st.append(prev)
                        if n == depth and prev + depth + 1 <= F:    # the whole round lies inside the prefix
                            for i in range(acc + 1):
                                surv[side][i] += 1
                    prev = end
                starts.append(st)
            T += max(0, F - 1); RB += len(starts[0]); RA += len(starts[1])
            for lo in range(1, F, BLOCK):
                blocks.append((sum(1 for s in starts[0] if lo <= s < lo + BLOCK), sum(1 for s in starts[1] if lo <= s < lo + BLOCK)))
        ratio = lambda bs: sum(b[0] for b in bs) / max(1, sum(b[1] for b in bs))     # committed per round, arm / base
        boots = sorted(ratio([random.choice(blocks) for _ in blocks]) for _ in range(10000))
        sv = lambda s: " ".join(f"{100.0 * s[i + 1] / s[i]:3.0f}" if s[i] else "  -" for i in range(depth))
        print(f"{name:<6} {T:>6d} {RB:>7d} {RA:>7d} {T / RB:>11.3f} {T / RA:>10.3f} {100.0 * (RB / RA - 1):>+6.2f}% [{100.0 * (boots[250] - 1):+.2f}%, {100.0 * (boots[9750] - 1):+.2f}%]   {sv(surv[0])} / {sv(surv[1])}")


if __name__ == "__main__":
    main()
