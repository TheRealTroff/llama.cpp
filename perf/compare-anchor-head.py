#!/usr/bin/env python3
"""Compare retained terminal rows and the unchanged selector transport in real traces."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def graphs(path):
    result = []
    meta = {r['graph']: r for r in csv.DictReader((Path(path) / 'graphs.tsv').open(), delimiter='\t')}
    for idx in sorted(Path(path).glob('g*.idx'), key=lambda p: int(p.stem[1:])):
        rows = list(csv.DictReader(idx.open(), delimiter='\t'))
        if any(r['name'] == 'dflash2_lattice' for r in rows):
            result.append((idx, {r['name']: r for r in rows}, meta[idx.stem[1:]]))
    return result


def tensor(idx, row):
    assert int(row['off']) >= 0, row
    dtype = {'f32': '<f4', 'i32': '<i4'}[row['type']]
    with idx.with_suffix('.bin').open('rb') as f:
        f.seek(int(row['off']))
        data = np.frombuffer(f.read(int(row['nbytes'])), dtype=dtype)
    shape = tuple(int(row['ne'+str(i)]) for i in range(4))
    assert int(row['nb1']) == shape[0] * 4, row
    return data.reshape(tuple(reversed(shape))).reshape(-1, shape[0])


base, candidate = map(graphs, sys.argv[1:3])
assert len(base) == len(candidate) and base, (len(base), len(candidate))
summary = {}
compact = 0
shapes = {}
for (bi, br, bm), (ci, cr, cm) in zip(base, candidate):
    assert bm['n_tokens'] == cm['n_tokens'] and bm['n_seqs_unq'] == cm['n_seqs_unq']
    blocks = int(bm['n_seqs_unq'])
    width = int(bm['n_tokens']) // blocks
    is_compact = int(cr['result_output']['ne1']) == int(br['result_output']['ne1']) - blocks
    compact += is_compact
    shape = f"blocks={blocks},width={width},rows={cr['result_output']['ne1']}"
    shapes[shape] = shapes.get(shape, 0) + 1
    names = ['result_output', 'dflash2_lattice']
    if width > 1:
        names += ['dflash2_candidates', 'dflash2_selector_hidden']
    for name in names:
        a, b = tensor(bi, br[name]), tensor(ci, cr[name])
        if name != 'dflash2_lattice' and is_compact:
            a = a.reshape(blocks, width, -1)[:, 1:].reshape(b.shape)
        assert a.shape == b.shape, (name, a.shape, b.shape)
        assert np.isfinite(a).all() and np.isfinite(b).all(), name
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        st = summary.setdefault(name, dict(elements=0, different=0, max_abs=0.0, max_rel_rms=0.0))
        st['elements'] += a.size
        st['different'] += int(np.count_nonzero(a.view('u4') != b.view('u4')))
        st['max_abs'] = max(st['max_abs'], float(delta.max()))
        st['max_rel_rms'] = max(st['max_rel_rms'], float(np.sqrt(np.mean(delta**2)) / max(np.sqrt(np.mean(a.astype(np.float64)**2)), 1e-30)))
assert compact > 0, 'prune guard never activated'
print(json.dumps(dict(graphs=len(base), compact_graphs=compact, shapes=shapes, tensors=summary), indent=2))
# Non-byte-identical values are recorded for numerical review, not silently accepted.
assert all(st['different'] == 0 for st in summary.values()), 'retained terminal values changed'
if len(sys.argv) > 3:
    expected_width, expected_blocks = map(int, sys.argv[3:5])
    expected = f'blocks={expected_blocks},width={expected_width},rows={(expected_width-1)*expected_blocks}'
    assert expected in shapes, ('missing executed shape', expected, shapes)
print('1/1 retained-row bit-identity tests passed')
