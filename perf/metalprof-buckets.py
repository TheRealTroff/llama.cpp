#!/usr/bin/env python3
"""Bucket a GGML_METAL_PROFILE dump into per-round decode costs.

Input: a llama-server log containing the ggml_metal_prof dump (printed at shutdown).
The profiler serializes encoders (one per op), so totals are serialized-op GPU time,
not wall time - use them for shares and per-op us, not absolute round cost.

Rows are split prefill/decode by batch width (decode <= 8 columns; FLASH_ATTN_EXT and
GATED_DELTA_NET by query count), and by context: m1 = first metal context (target),
m2 = second (drafter). Round count is inferred from the lm_head call count.

Usage: metalprof-buckets.py <server.log> [--rounds N] [--top N]
"""

import argparse
import os
import re
import sys

PAT = re.compile(
    r'ggml_metal_prof:\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(m\d) (\S+)\s+(\S+)\s+'
    r's0=\[([\d,]+)\] s1=\[([\d,]+)\] dst=\[([\d,]+)\]')

# bytes per weight of the STORED format (the floor is the format's own bytes, not the
# side-buffer layout a fast path may read - perf/ud-model.md step 2 convention)
BPW = {'q4_0': 18/32, 'q8_0': 34/32, 'iq4_nl': 18/32, 'q4_K': 144/256, 'q5_K': 176/256,
       'q6_K': 210/256, 'q3_K': 110/256, 'q2_K': 84/256, 'iq4_xs': 136/256, 'iq3_s': 110/256,
       'f16': 2.0, 'bf16': 2.0, 'f32': 4.0}
PEAK_GBS = 273e9


def parse(path):
    rows, seen = [], set()
    for ln in open(path):
        m = PAT.search(ln)
        if not m or m.group(0) in seen:
            continue
        seen.add(m.group(0))
        total, count, us, ctx, op, typ, s0, s1, dst = m.groups()
        rows.append(dict(
            total=float(total), count=int(count), ctx=ctx, op=op, typ=typ,
            s0=[int(x) for x in s0.split(',')],
            s1=[int(x) for x in s1.split(',')],
            dst=[int(x) for x in dst.split(',')]))
    return rows


# the widest batch that counts as a decode round: 8 for every pick; CENSUS_DECODE_WMAX=16 for a depth-15 drafter (DSpine)
DECODE_WMAX = int(os.environ.get('CENSUS_DECODE_WMAX', '8'))


def is_decode(r):
    if r['op'] == 'FLASH_ATTN_EXT':
        return r['s0'][1] <= DECODE_WMAX            # query count
    if r['op'] == 'GATED_DELTA_NET':
        return r['s0'][2] <= DECODE_WMAX
    if r['op'] == 'SSM_CONV':
        return r['dst'][-1] <= DECODE_WMAX          # s1 is the always-wide state/history
    if r['op'] == 'CONCAT':
        return r['s1'][0] <= DECODE_WMAX            # the conv window: [n_state, C] ++ [tokens, C]
    # the dump prints two dst dims: a 3D activation ([128, 48, T], [128, 16, T]) carries its token
    # count in s0[2] (found 2026-09-10: the post-GDN norm, the L2 norms and the gate ops were filed
    # under prefill by the dst rule)
    if len(r['s0']) >= 3 and r['s0'][2] > 1 and r['op'] != 'MUL_MAT':
        return r['s0'][2] <= DECODE_WMAX
    return r['dst'][-1] <= DECODE_WMAX and r['s1'][-1] <= DECODE_WMAX


def bucket(r):
    ctx, op = r['ctx'], r['op']
    if op == 'MUL_MAT' and r['s0'][1] == 248320:
        return f'{ctx} lm_head'
    if op == 'MUL_MAT':
        return f"{ctx} mm {r['typ']}"
    if op == 'FLASH_ATTN_EXT':
        return f'{ctx} flash_attn'
    if op in ('GATED_DELTA_NET', 'SSM_CONV'):
        return f'{ctx} GDN'
    return f'{ctx} elementwise/other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--rounds', type=int, default=0)
    ap.add_argument('--top', type=int, default=25)
    args = ap.parse_args()

    rows = [r for r in parse(args.log)]
    dec = [r for r in rows if is_decode(r)]
    if not dec:
        sys.exit('no decode rows found')

    rounds = args.rounds
    if not rounds:
        heads = [r['count'] for r in dec if r['op'] == 'MUL_MAT' and r['s0'][1] == 248320]
        rounds = max(heads) if heads else sys.exit('pass --rounds; no lm_head row found')

    buckets, det = {}, []
    for r in dec:
        b = bucket(r)
        buckets[b] = buckets.get(b, 0.0) + r['total']/rounds
        floor = ''
        if r['op'] == 'MUL_MAT' and r['typ'] in BPW:
            fb = r['s0'][0]*r['s0'][1]*BPW[r['typ']]
            fus = fb/PEAK_GBS*1e6
            mus = r['total']/r['count']*1e3
            floor = f'  floor={fus:.1f}us x{mus/fus:.2f}'
        det.append((r['total']/rounds,
                    f"{r['ctx']} {r['op']} {r['typ']} s0={r['s0']} w={r['dst'][-1]} "
                    f"n/rd={r['count']/rounds:.1f} {r['total']/r['count']*1e3:.1f}us/call{floor}"))

    print(f'rounds={rounds}  serialized decode GPU ms/round by bucket:')
    total = 0.0
    for b in sorted(buckets, key=lambda b: -buckets[b]):
        print(f'  {b:<24} {buckets[b]:8.2f}')
        total += buckets[b]
    print(f'  {"TOTAL":<24} {total:8.2f}')
    # per-format matmul summary: ms/round, byte floor at PEAK_GBS, ratio
    fmt = {}
    for r in dec:
        if r['op'] != 'MUL_MAT' or r['typ'] not in BPW:
            continue
        key = (r['ctx'], r['typ'])
        f = fmt.setdefault(key, [0.0, 0.0, 0])
        f[0] += r['total']/rounds
        f[1] += r['s0'][0]*r['s0'][1]*BPW[r['typ']]*r['count']/rounds/PEAK_GBS*1e3
        f[2] += r['count']
    print(f'\nMUL_MAT by format (ms/round, byte floor at {PEAK_GBS/1e9:.0f} GB/s):')
    print(f'  {"ctx type":<14} {"ms":>8} {"floor":>8} {"x":>6} {"calls/rd":>9}')
    for key in sorted(fmt, key=lambda k: -fmt[k][0]):
        ms, fl, n = fmt[key]
        print(f'  {key[0]+" "+key[1]:<14} {ms:8.2f} {fl:8.2f} {ms/fl if fl else 0:6.2f} {n/rounds:9.1f}')
    print(f'\ntop rows (ms/round):')
    for t, desc in sorted(det, reverse=True)[:args.top]:
        print(f'  {t:7.2f}  {desc}')


if __name__ == '__main__':
    main()
