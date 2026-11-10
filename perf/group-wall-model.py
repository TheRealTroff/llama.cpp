#!/usr/bin/env python3
"""group-wall-model.py [--pairs NAME ...] [--law grid|fifo] [--top N] [--singles]

Predict the WALL of a concurrency group from its members' times run alone (perf/op-interaction.md, 2026-11-10).

Inputs per configuration: a mode-1 log (GGML_METAL_PROFILE=1: every op alone, t_i) and a mode-2 log (GGML_METAL_PROFILE=2: the
measured wall W of every concurrency group with its members in ENCODE order) - the pair census-groups.py joins. Nothing is
fitted to a group wall: every multi-member W below is a prediction from single-op numbers.

The law ("one dispatch of the combined grid"): a matmul run alone costs t = c0 + work, where work = its threadgroup k-steps at
the kernel's saturated rate (the ceiling X of perf/kernel-perf-model.md's nine-kernel table: X TG-k-steps/us/core, 20 cores,
32 rows and 32 K per threadgroup k-step -> work = K*m / (1024*20*X) us) and c0 = the under-fill of its own grid (ramp + drain:
a grid of 8 threadgroups per core runs at ~78% of X, 27 per core at ~88%). In a group the cores stay full across the members, so
the group pays ONE under-fill, the dominant member's:

    W = max( longest member alone, t_dom + sum of the OTHER members' saturated work )          dom = the member with most work

Baselines printed beside it: SUM (the census's serialized charge) and MAX (perfect overlap).
`--law fifo` adds the encode-order term: the scheduler starts dispatches in encode order, so a member encoded after the others
starts when the work ahead of it has drained and then runs its own latency chain: W >= (work encoded before i) + t_i.

Work sources, in order: (x) the X table for width-8 MUL_MAT kernels; (s) the run's own mode-1 slope over m for the same kernel
class at two or more row counts >= 5120 (any width); (p) proxy: a stored non-SoA K-quant takes its SoA twin's X; (0) non-matmul
ops: work = t - LAUNCH (5 us), they are small. The source is printed per group as the string of its members' letters.
"""
import argparse, collections, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('cg', os.path.join(HERE, 'census-groups.py'))
cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)
R = os.environ.get('RESULTS', '/Users/troff/play/kvquant-experiments/results/')

# kernel-perf-model.md "The (t0, X) table": X in threadgroup k-steps/us/core at m=17408 k=5120 n=8
X8 = {'q4_0_soa': 15.95, 'q4_K_soa': 15.35, 'iq4_nl_soa': 13.80, 'iq4_xs_soa': 13.75, 'q5_K_soa': 13.10, 'q3_K_soa': 12.80,
      'iq3_s_soa': 11.95, 'q6_K_soa': 11.35, 'q8_0': 7.45}
CORES = 20
LAUNCH = 5.0

PAIRS = {
    'ud-w8':    ('halfb-base-nov01-ud-d7-metalprof.server.log', 'grp60-ud-d7-metalgroups.server.log'),
    'ud-w8-oct25': ('cgroups-oct25-ud-d7-metalprof.server.log', 'cgroups-oct25-ud-d7-metalgroups.server.log'),
    'ud-w8-m63': ('prof63-ud-d7-metalprof.server.log', 'grp63-ud-d7-metalgroups.server.log'),
    'q4-w8':    ('cgroups-oct25-q4-d7-metalprof.server.log', 'cgroups-oct25-q4-d7-metalgroups.server.log'),
    'ud-w4':    ('fl4-oct26-ud-d3-metalprof.server.log', 'fl4-oct26-ud-d3-metalgroups.server.log'),
    'q4-w4':    ('fl4-oct26-q4-d3-metalprof.server.log', 'fl4-oct26-q4-d3-metalgroups.server.log'),
}


def short(k):
    c, op, typ, s0, s1, dst = k.split()
    if op == 'MUL_MAT':
        a = s0.split(','); return f"{c[1]}:{typ.replace('_soa', 'S')}:{a[0]}x{a[1]}"
    return f"{c[1]}:{op}"


def load(m1, m2, phase='decode'):
    per1, _ = cg.parse_mode1(os.path.join(R, m1))
    groups, members, head, specprof = cg.parse_mode2(os.path.join(R, m2))
    rounds = 1
    for gid, g in groups.items():
        if any(k.split()[1] == 'MUL_MAT' and k.split()[3].split(',')[1] == '248320' for k in members[gid]):
            rounds = max(rounds, g['count'])
    out = []
    for gid, g in groups.items():
        ks = members.get(gid, [])
        es = [per1.get(k) for k in ks]
        if not ks or any(e is None for e in es):
            continue
        dec = [cg.mb.is_decode(e['row']) for e in es]
        if (phase == 'decode' and not all(dec)) or (phase == 'prefill' and any(dec)):
            continue
        out.append(dict(gid=gid, ks=ks, ts=[e['us'] for e in es], rows=[e['row'] for e in es], W=g['us'], calls=g['count']/rounds))
    return out, per1, rounds


def slope_table(per1):
    """per kernel class (ctx, typ, K, width): us per row from the two largest row counts >= 5120 seen alone in this run"""
    cls = collections.defaultdict(dict)
    for k, e in per1.items():
        r = e['row']
        if r['op'] != 'MUL_MAT' or e['count'] < 3:
            continue
        K, m = r['s0'][0], r['s0'][1]; n = r['s1'][1]
        if m >= 5120:
            cls[(r['ctx'], r['typ'], K, n)][m] = e['us']
    out = {}
    for c, pts in cls.items():
        ms = sorted(pts)
        if len(ms) >= 2 and ms[-1] >= 1.4*ms[0]:
            lo, hi = ms[0], ms[-1]
            b = (pts[hi] - pts[lo])/(hi - lo)
            if b > 0:
                out[c] = b
    return out


def work_of(row, t, slopes, src_pref):
    """saturated work (us) of one member and the source letter"""
    if row['op'] != 'MUL_MAT':
        return max(0.0, t - LAUNCH), '0'
    K, m = row['s0'][0], row['s0'][1]; n = row['s1'][1]; typ = row['typ']
    c = (row['ctx'], typ, K, n)
    cand = {}
    if n == 8:
        if typ in X8:
            cand['x'] = K*m/(1024.0*CORES*X8[typ])
        elif typ + '_soa' in X8:
            cand['p'] = K*m/(1024.0*CORES*X8[typ + '_soa'])
    if c in slopes:
        cand['s'] = slopes[c]*m
    else:   # the SoA twin's slope for a stored small-row format, the plain format's for a SoA one
        for alt in (typ + '_soa', typ[:-4] if typ.endswith('_soa') else None):
            if alt and (row['ctx'], alt, K, n) in slopes and 'x' not in cand and 'p' not in cand:
                cand['q'] = slopes[(row['ctx'], alt, K, n)]*m
    for s in src_pref:
        if s in cand:
            return min(cand[s], t), s
    return t, '?'      # no rate known: charge it in full (the SUM baseline for this member)


def predict(g, slopes, law, src_pref):
    ws = [work_of(r, t, slopes, src_pref) for r, t in zip(g['rows'], g['ts'])]
    work = [w for w, _ in ws]; src = ''.join(s for _, s in ws)
    ts = g['ts']
    dom = max(range(len(ts)), key=lambda i: (work[i], ts[i]))
    W = max(max(ts), ts[dom] + sum(w for i, w in enumerate(work) if i != dom))
    if law == 'fifo':
        ahead = 0.0
        for i, t in enumerate(ts):
            # a member starts when the saturated work encoded before it has drained (the dominant member's under-fill sits at
            # its own start), then needs at least its own time alone
            W = max(W, ahead + t)
            ahead += work[i] + (ts[dom] - work[dom] if i == dom else 0.0)
    return W, src, dom


def underfill(name, top):
    """time above saturated work, per op key: single-op groups pay their whole under-fill (t - work); a multi-member group pays
    W - sum(work). Only members with an x / p / s work source are counted (the rate must be known)."""
    gs, per1, rounds = load(*PAIRS[name])
    slopes = slope_table(per1)
    tot_W = sum(g['calls']*g['W'] for g in gs)
    acc = collections.OrderedDict(); multi = [0.0, 0.0, 0.0]
    for g in gs:
        ws = [work_of(r, t, slopes, 'xps') for r, t in zip(g['rows'], g['ts'])]
        if len(g['ks']) == 1:
            r = g['rows'][0]; w, s = ws[0]
            if r['op'] != 'MUL_MAT' or s == '?':
                continue
            K, m = r['s0'][0], r['s0'][1]
            e = acc.setdefault(short(g['ks'][0]) + f" n={r['s1'][1]}", dict(calls=0.0, t=0.0, w=0.0, tg=m/32.0/CORES, K=K, s=s))
            e['calls'] += g['calls']; e['t'] += g['calls']*g['W']; e['w'] += g['calls']*w
        elif all(s != '?' for _, s in ws) and any(r['op'] == 'MUL_MAT' for r in g['rows']):
            multi[0] += g['calls']; multi[1] += g['calls']*g['W']; multi[2] += g['calls']*sum(w for w, _ in ws)
    print(f"\n===== {name}: time above saturated work (under-fill); decode group walls sum to {tot_W/1e3:.2f} ms/round")
    print('  single-op matmul groups:  calls/rd  t us  work us  eff   TG/core  K      under-fill ms/rd  src  op')
    tu = tt = 0.0
    for k, e in sorted(acc.items(), key=lambda kv: -(kv[1]['t'] - kv[1]['w'])):
        tu += e['t'] - e['w']; tt += e['t']
    for k, e in sorted(acc.items(), key=lambda kv: -(kv[1]['t'] - kv[1]['w']))[:top]:
        c = e['calls']
        print(f"                            {c:7.1f} {e['t']/c:6.1f} {e['w']/c:7.1f}  {e['w']/e['t']:.2f}  {e['tg']:6.1f}  {e['K']:6d} {(e['t']-e['w'])/1e3:10.2f}"
              f"          {e['s']}   {k}")
    print(f"  single-op matmul groups total: {tt/1e3:.2f} ms/round of wall, {tu/1e3:.2f} ms above saturated work ({100*tu/tot_W:.1f}% of the round's group walls)")
    print(f"  multi-member matmul groups:    {multi[1]/1e3:.2f} ms/round of wall, {(multi[1]-multi[2])/1e3:.2f} ms above saturated work "
          f"({100*(multi[1]-multi[2])/tot_W:.1f}%), {multi[0]:.0f} groups/round")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='*', default=list(PAIRS))
    ap.add_argument('--law', default='grid', choices=['grid', 'fifo'])
    ap.add_argument('--src', default='xpsq', help='work-source preference order (x table, p proxy, s slope, q twin slope)')
    ap.add_argument('--top', type=int, default=14)
    ap.add_argument('--min-us', type=float, default=40.0, help='only groups whose longest member is at least this long')
    ap.add_argument('--underfill', action='store_true', help='report the time above saturated work per op instead of scoring the law')
    a = ap.parse_args()
    if a.underfill:
        for name in a.pairs:
            underfill(name, a.top)
        return
    summary = []
    for name in a.pairs:
        gs, per1, rounds = load(*PAIRS[name])
        slopes = slope_table(per1)
        rows = collections.OrderedDict()
        for g in gs:
            if len(g['ks']) < 2 or max(g['ts']) < a.min_us:
                continue
            P, src, dom = predict(g, slopes, a.law, a.src)
            sig = ' | '.join(f"{short(k)}({t:.0f})" for k, t in zip(g['ks'], g['ts']))
            e = rows.setdefault(sig, dict(calls=0.0, W=0.0, P=0.0, S=0.0, M=0.0, src=src))
            c = g['calls']; e['calls'] += c; e['W'] += c*g['W']; e['P'] += c*P; e['S'] += c*sum(g['ts']); e['M'] += c*max(g['ts'])
        tW = sum(e['W'] for e in rows.values()); tP = sum(e['P'] for e in rows.values())
        tS = sum(e['S'] for e in rows.values()); tM = sum(e['M'] for e in rows.values())
        def mae(key):   # wall-weighted mean |error| over the group signatures
            return 100*sum(abs(e[key] - e['W']) for e in rows.values())/tW
        print(f"\n===== {name}: multi-member decode groups with a member >= {a.min_us:.0f} us; law = {a.law}; "
              f"slope classes: {len(slopes)}")
        print(f"  measured {tW/1e3:7.2f} ms/round | model {tP/1e3:7.2f} ({100*(tP-tW)/tW:+.1f}%, wall-weighted |err| {mae('P'):.1f}%)"
              f" | SUM {tS/1e3:7.2f} ({100*(tS-tW)/tW:+.1f}%, {mae('S'):.1f}%) | MAX {tM/1e3:7.2f} ({100*(tM-tW)/tW:+.1f}%, {mae('M'):.1f}%)")
        print('   calls/rd    W us  model    err%   SUM%   MAX%  src  members in encode order (us alone)')
        for sig, e in sorted(rows.items(), key=lambda kv: -kv[1]['W'])[:a.top]:
            c = e['calls']
            print(f"   {c:7.1f} {e['W']/c:7.1f} {e['P']/c:6.1f}  {100*(e['P']-e['W'])/e['W']:+6.1f} {100*(e['S']-e['W'])/e['W']:+6.1f} "
                  f"{100*(e['M']-e['W'])/e['W']:+6.1f}  {e['src']:4s} {sig[:150]}")
        summary.append((name, tW/1e3, 100*(tP-tW)/tW, mae('P'), 100*(tS-tW)/tW, mae('S'), 100*(tM-tW)/tW, mae('M')))
    print('\nsummary (multi-member groups; total error / wall-weighted mean |error| per signature):')
    print('  pair            W ms/rd   model           SUM             MAX')
    for n, w, p, pm, s, sm, m, mm in summary:
        print(f"  {n:14s} {w:7.2f}   {p:+5.1f}% / {pm:4.1f}%   {s:+5.1f}% / {sm:4.1f}%   {m:+5.1f}% / {mm:4.1f}%")


if __name__ == '__main__':
    main()
