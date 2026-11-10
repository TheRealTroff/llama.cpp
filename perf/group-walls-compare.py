#!/usr/bin/env python3
"""group-walls-compare.py label=<mode2.server.log> [label=<mode2.server.log> ...] [--grep RE] [--top N] [--min-us US]

Per concurrency-group COMPOSITION (the multiset of members, order-insensitive) the measured group wall in each mode-2 log
(GGML_METAL_PROFILE=2), side by side, with the encode order each log saw. For A/B arms that change the order or the
partition of a group (perf/op-interaction.md). Logs with the same label prefix up to '#' are repeats of one arm
(ctl#1=..., ctl#2=...): the last columns give each arm's mean and the difference to the first arm.
"""
import argparse, collections, importlib.util, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('cg', os.path.join(HERE, 'census-groups.py'))
cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)


def short(k):
    c, op, typ, s0, s1, dst = k.split()
    if op == 'MUL_MAT':
        a = s0.split(','); return f"{c[1]}:{typ.replace('_soa', 'S')}:{a[0]}x{a[1]}/{s1.split(',')[1]}"
    return f"{c[1]}:{op}"


def load(path):
    groups, members, head, _ = cg.parse_mode2(path)
    # the server prints a mid-run spec-prof window and a final one, and the kill races the final print: keep the window with
    # the most rounds (run-w8-decomp.sh does the same), never the last line
    specprof = {}
    for ln in open(path, errors='replace'):
        m = cg.SPECPROF.search(ln)
        if m and int(m.group(2)) >= specprof.get(m.group(1), (0, 0.0))[0]:
            specprof[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    rounds = 1
    for gid, g in groups.items():
        if any(k.split()[1] == 'MUL_MAT' and k.split()[3].split(',')[1] == '248320' for k in members[gid]):
            rounds = max(rounds, g['count'])
    comp = {}
    for gid, g in groups.items():
        ks = members.get(gid, [])
        if not ks:
            continue
        names = [short(k) for k in ks]
        e = comp.setdefault(tuple(sorted(names)), dict(total=0.0, count=0, order=' | '.join(names)))
        e['total'] += g['total']; e['count'] += g['count']
    for e in comp.values():
        e['us'] = 1e3*e['total']/e['count']; e['calls'] = e['count']/rounds
    tot = sum(e['total'] for e in comp.values())/rounds
    return comp, rounds, tot, specprof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+'); ap.add_argument('--grep', default=None); ap.add_argument('--top', type=int, default=24)
    ap.add_argument('--min-us', type=float, default=40.0); ap.add_argument('--multi', action='store_true', help='multi-member groups only')
    ap.add_argument('--width', type=int, default=8, help='only groups whose MUL_MAT members all have this many columns (decode width; 0 = all)')
    a = ap.parse_args()
    runs = []
    for item in a.logs:
        label, path = item.split('=', 1)
        comp, rounds, tot, sp = load(path)
        runs.append((label, comp, rounds, tot, sp))
    arms = collections.OrderedDict()
    for i, (label, *_r) in enumerate(runs):
        arms.setdefault(label.split('#')[0], []).append(i)
    print('run          rounds   sum of group walls ms/round   dec_syn_tg ms   draft_call ms')
    for label, comp, rounds, tot, sp in runs:
        print(f"  {label:10s} {rounds:6d}   {tot:10.2f}                  {sp.get('dec_syn_tg', (0, 0))[1]:8.1f}        {sp.get('draft_call', (0, 0))[1]:6.1f}")
    keys = collections.OrderedDict()
    for _, comp, *_r in runs:
        for k, e in comp.items():
            keys[k] = max(keys.get(k, 0.0), e['calls']*e['us'])
    rx = re.compile(a.grep) if a.grep else None
    print('\ncalls/rd  ' + '  '.join(f"{l:>8s}" for l, *_ in runs) + '   | ' + '  '.join(f"{n:>8s}" for n in arms) + '   d us   d ms/rd  composition (encode order in the first and last log)')
    n = 0
    for k, w in sorted(keys.items(), key=lambda kv: -kv[1]):
        if (a.multi and len(k) < 2) or (rx and not rx.search(' '.join(k))):
            continue
        if a.width:
            mm = [x for x in k if '/' in x]
            if not mm or any(not x.endswith(f'/{a.width}') for x in mm):
                continue
        es = [comp.get(k) for _, comp, *_r in runs]
        if max(e['us'] for e in es if e) < a.min_us:
            continue
        calls = max(e['calls'] for e in es if e)
        cols = '  '.join(f"{e['us']:8.1f}" if e else '       -' for e in es)
        means = []
        for name, idx in arms.items():
            v = [es[i]['us'] for i in idx if es[i]]
            means.append(sum(v)/len(v) if v else None)
        mcols = '  '.join(f"{m:8.1f}" if m is not None else '       -' for m in means)
        d = (means[-1] - means[0]) if len(means) > 1 and means[0] is not None and means[-1] is not None else None
        first = next(e for e in es if e); last = next(e for e in reversed(es) if e)
        order = first['order'] if first['order'] == last['order'] else f"{first['order']}   ->   {last['order']}"
        print(f"{calls:7.1f}   {cols}   | {mcols}  " + (f"{d:+6.1f}  {d*calls/1e3:+7.3f}" if d is not None else '     -        -') + f"  {order[:170]}")
        n += 1
        if n >= a.top:
            break


if __name__ == '__main__':
    main()
