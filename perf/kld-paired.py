#!/usr/bin/env python3
"""Paired per-position reading of a kld-fisher.py rows file: D = the trained model (bf16), x = unsplit, y = split-K."""
import sys, math, numpy as np
r = np.load(sys.argv[1])['rows']; N = len(r); NPOS = 1023
d = r['kl_y'] - r['kl_x']
def ms(v): return v.mean(), v.std(ddof=1)/math.sqrt(len(v))
m, s = ms(d)
print(f'paired KL(bf16||ks8) - KL(bf16||unsplit) over {N} positions: mean {m:+.6f} +/- {s:.6f} (sem), median {np.median(d):+.2e}')
# chunk-level: positions inside a chunk are correlated (a flip cascades through the teacher-forced cache)
ch = d[:(N//NPOS)*NPOS].reshape(-1, NPOS).mean(axis=1)
print(f'  by chunk ({len(ch)}): mean {ch.mean():+.6f} +/- {ch.std(ddof=1)/math.sqrt(len(ch)):.6f} (sem over chunks); chunks with ks8 further: {(ch > 0).sum()} of {len(ch)}')
print('  chunk means x1e6: ' + ' '.join(f'{c*1e6:+.0f}' for c in ch))
w = int(np.argmax(np.abs(ch))); keep = np.ones(N, bool); keep[w*NPOS:(w+1)*NPOS] = False
m2, s2 = ms(d[keep]); print(f'  without chunk {w} (largest |mean|): {m2:+.6f} +/- {s2:.6f}')
nz = d != 0; far = (d > 0).sum(); n = nz.sum()
z = (far - n/2)/math.sqrt(n/4) if n else 0
print(f'  ks8 the further arm at {far} of {n} differing positions ({100*far/max(n,1):.2f}%), sign test z = {z:+.2f}; identical at {N-n}')
tx = r['top_x'] == r['top_d']; ty = r['top_y'] == r['top_d']
b = (tx & ~ty).sum(); c = (~tx & ty).sum()
print(f'same top as bf16: unsplit {100*tx.mean():.3f}%  ks8 {100*ty.mean():.3f}%; discordant: unsplit right/ks8 wrong {b}, ks8 right/unsplit wrong {c}'
      + (f', McNemar z = {(b-c)/math.sqrt(b+c):+.2f}' if b + c else ''))
print(f'arms disagree on the top token at {(r["top_x"] != r["top_y"]).sum()} positions')
for lo, hi, name in ((0, 0.3, 'tie (margin < 0.3)'), (0.3, 2, 'margin 0.3-2'), (2, 1e9, 'confident (> 2)')):
    k = (r['margin'] >= lo) & (r['margin'] < hi)
    if k.sum() < 2: continue
    mm, ss = ms(d[k]); print(f'  {name:20s} n={k.sum():6d}  paired mean {mm:+.6f} +/- {ss:.6f}')
print('largest |paired difference|:')
for k in np.argsort(-np.abs(d))[:8]:
    q = r[k]; print(f'  pos {k:6d} (chunk {k//NPOS}, off {k%NPOS})  unsplit {q["kl_x"]:.4f}  ks8 {q["kl_y"]:.4f}  d {d[k]:+.4f}  margin {q["margin"]:.2f}  tops bf16/unsplit/ks8 {q["top_d"]}/{q["top_x"]}/{q["top_y"]}')
