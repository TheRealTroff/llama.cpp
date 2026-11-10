#!/usr/bin/env python3
"""N in-order simdgroup streams per port, four ports, one core: the contention curve of a kernel's hot loop from its census MIR join
(perf/kernel-perf-model.md, 2026-10-31).

    nstream-sim.py <row.join.json> [--sgs 1,2,3,4] [--loads cached|<ns>] [--iters 24] [--issue 0.76] [--port-slot 0.333]
                   [--mma-queue 64] [--table perf/agx-latency/latency.json] [--ports 4]

Each stream issues in program order. An instruction issues at the latest of: the stream's previous issue + --issue; its operands
ready (latency table, memory rules as kstep-sim.py: activation loads hit L1, the first weight load of an iteration pays --loads,
threadgroup loads wait for the iteration's earlier threadgroup stores); the stream's own spacing for that instruction kind (what
one simdgroup alone achieves: tg store 3.3, 16-byte store 11.7, convert 1.4, bfe 1.3, MMA 11.7 when --mma-queue 0); its port's
pipe free (per-port pipes FP32 / FP16+MMA / INT / tile load / tg store, occupancy = the port cost from agx-pipes.py); the core's
convert-and-bitfield unit free (ONE per core, 0.67 ns per op - the single-opcode probes slow from 1 to 4 simdgroups when each sits
on its own port, every other class does not); the port's issue slot. N streams run on each of the four ports, staggered.
Output per N: per-simdgroup iteration time (compare: pad-ladder t_step x resident threadgroups), iterations/us per core (compare:
the ceiling X at N = 4), resource busy shares, and the stream's time split per iteration: waiting on operands (compare: the
profiler's stall share x the measured k-step), waiting on its own unit spacing, blocked by a busy port or pipe, and issuing."""
import random, argparse, json, os, re, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importlib; pipes = importlib.import_module('agx-pipes')
REG = re.compile(r'\$(r\d+(?:_r\d+)*)([lh]?)\b')
def regs(s):
    out = []
    for m in REG.finditer(s):
        for r in m.group(1).split('_'): out.append(r + (m.group(2) or ''))
    return out
def comps(r):
    base = r.rstrip('lh'); suf = r[len(base):]
    return {base + 'l', base + 'h'} if not suf else {r}
ap = argparse.ArgumentParser(); ap.add_argument('join'); ap.add_argument('--sgs', default='1,2,3,4'); ap.add_argument('--loads', default='200')
ap.add_argument('--iters', type=int, default=24); ap.add_argument('--issue', type=float, default=0.76); ap.add_argument('--port-slot', type=float, default=0.333)
ap.add_argument('--mma-queue', type=int, default=64); ap.add_argument('--ports', type=int, default=4); ap.add_argument('--xu', type=float, default=0.67, help='core-wide convert/bfe unit, ns per op')
ap.add_argument('--table', default=os.path.join(HERE, 'agx-latency', 'latency.json'))
ap.add_argument('--mma-fp32', type=float, default=0.0, help='candidate rule: each MMA also occupies its port FP32 pipe for this many ns (the half->float accumulate on the f32 adder)')
ap.add_argument('--mma-fp32-h', type=float, default=0.0, help='the same for the half-accumulate MMA (op 860)')
ap.add_argument('--mma-xu', type=float, default=0.0, help='candidate rule: each MMA also occupies the core-wide convert unit for this many ns')
ap.add_argument('--miss-every', type=int, default=0, help='every Nth device load of a stream pays --loads, the rest hit L1 (the FA decode tile: one new line per key row per 4 dim-step loads)')
ap.add_argument('--barrier-cost', type=float, default=32.0, help='ns a threadgroup barrier costs beyond the sync: MEASURED 32 (2026-11-01 barrier probe: 31-35 at 1 and 2 per port, no drain, no device-load wait; the FA ladder arm 3 wants ~150 = this + arrival skew)')
ap.add_argument('--miss-random', type=int, default=0, help='each device load of a stream misses with probability 1/N (stream latency --loads), seeded per stream: the arrival skew between the simdgroups of a threadgroup comes from here (--miss-every N is the same rate in lockstep: no skew)')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--batch-lines', type=int, default=0, help='the batch-latency line model (2026-11-01): a stream\'s consecutive device loads come in groups of N that touch the same cache lines (the Turbo4 tile: four 8-byte slices of one row group); the first of a group opens the lines and pays --loads, the other N-1 are ready no earlier than that miss returns (hit-under-miss), groups of different rows overlap in flight. --miss-every N returned those N-1 at L1 latency while the line was still in flight')
ap.add_argument('--batch-addr', action='store_true', help='the address-driven line model (2026-11-01): a device load opens new lines (pays --loads) when its base register tuple differs from the previous device load\'s or its immediate offset does not advance (a new row); otherwise it is a slice of lines already in flight and is ready when that miss returns. The FA chunk: the 16 K loads share one base and step 0..120 (one miss), the V loads come in four bases x two offsets twice, norms and mask rows are new lines')
ap.add_argument('--batch-width', default='<4 x s16>', help='with --batch-addr: only device loads of this MIR width can open lines (the Turbo4 tile\'s 8-byte quant slices); narrower loads (row-header norms and scales, the f16 mask rows) are hits in lines already in flight or L2-resident. Empty = every load')
ap.add_argument('--batch-phase', type=int, default=0, help='which load of the N starts a group (0 = the first device load of the body)')
ap.add_argument('--dld-cost', type=float, default=0.0, help='candidate rule: each device load occupies its PORT for this many ns (a 256-B load per simdgroup through a per-port memory path); 0 = the pipe table slot')
ap.add_argument('--dld-tgmem', type=float, default=0.0, help='candidate rule: each device load occupies the core-wide tile-traffic unit (--tgmem-core) for this many ns: the stream and the tile loads share the memory path (the no-stream arm halves the tile-load consumers stall, 2026-11-01)')
ap.add_argument('--dld-core', type=float, default=0.0, help='candidate rule: each device load occupies a CORE-WIDE memory unit for this many ns (like --tgmem-core for tile traffic)')
ap.add_argument('--all-miss', action='store_true', help='every device load pays --loads (the FA decode tile: each K/V tile load is a new line; default = the skinny rule, first weight load per iteration)')
ap.add_argument('--tg', type=int, default=0, help='threadgroup barriers: streams in groups of this many consecutive stream ids (ports k%%4, so --tg 8 at 2 sg/port = one 8-simdgroup threadgroup per core) wait at every barrier (op 466) until all of the group arrive (fa decode, 2026-10-31)')
ap.add_argument('--no-tst-wait', action='store_true', help='sensitivity: drop the rule that a tile load waits for every earlier threadgroup store of the iteration to land (store->load 51 ns); the barrier is then the only store->load sync (2026-11-01, the 1/port residual)')
ap.add_argument('--tld-lat', type=float, default=0.0, help='sensitivity: tile-load latency in ns instead of the table\'s tg_load (37)')
ap.add_argument('--mma-lat', type=float, default=0.0, help='sensitivity: MMA result latency in ns instead of the table (11.7)')
ap.add_argument('--mma-issue', type=float, default=0.0, help='candidate rule (2026-11-01 evening, tlm/tll probes): an MMA holds its OWN simdgroup\'s issue for this many ns (the stream issues nothing else for 16 clocks = 11.7), so k loads issued m MMAs ahead of their consumer get m x 11.7 ns of cover; 0 = the port slot only')
ap.add_argument('--mma-pipe', type=float, default=0.0, help='override: ns an MMA occupies its port\'s MMA pipe (the table\'s port cost otherwise; measured 12.5 per MMA per port at two streams, tlm_k8_m4 2/port)')
ap.add_argument('--mma-unit', type=float, default=0.0, help='candidate rule (2026-11-01 night, mmx2 at 1-4 per port): MMAs serialize on a per-port MMA unit for this many ns (11.7) that is NOT the FP16 pipe; with it --mma-pipe sets the FP16 pipe occupancy (-1 = none) and --mma-issue holds the stream from the moment the unit takes the MMA, not from issue')
ap.add_argument('--port-slot-fp16', type=float, default=0.0, help='port issue slot for FP16-pipe instructions (not MMAs) when it differs from --port-slot (packed FP16 issues two per clock per port across streams: 0.333 with --port-slot 0.65)')
ap.add_argument('--int-cost', type=float, default=0.0, help='override the INT-class pipe cost (table 0.72): INT-only streams at 2-4 per port issue one op per 0.87-0.93 ns (mmxo_I, 2026-11-01 night), FP32/FP16 one per 0.63-0.65')
ap.add_argument('--free-ops', default='', help='comma-separated opcodes to move off the FP32 pipe onto a per-port pipe the MMA does not hold (hypothesis test: 2276/3328, the skinny dequant arithmetic)')
ap.add_argument('--fp32-queue', action='store_true', help='hypothesis (2026-11-01 night): an FP32 op whose pipe is held by an MMA is QUEUED - its stream keeps issuing, the op completes when the pipe frees (dependent FP32 chains still stall on the result: mmx2 f-rows, mmxh_F); only consumers wait')
ap.add_argument('--data-path', type=float, default=0.0, help='candidate unit (2026-11-02 small hours, dldw/tldo/mixo rings): ONE core-wide load path shared by device loads and threadgroup tile loads, costing this many ns per 128-B LINE touched (measured ~0.45: 2.1-2.4 lines per ns; the 4/8/16-B-stride rings cost 1/2/4 lines per load, a float 8x8 tile 2); lines = max(1, 32 lanes x MIR width / 128) assuming contiguous lanes; a load completes no earlier than its turn')
ap.add_argument('--store-path', type=float, default=0.0, help='candidate unit (2026-11-02 small hours, tsts16/tstv16/mixS8 rings): a core-wide STORE line path, this many ns per 128-B line touched (measured ~0.32: 3.1 lines per ns), separate from the load path and the convert unit')
ap.add_argument('--tst2-lines', type=int, default=1, help='lines touched by a 2-byte threadgroup store (the skinny B staging: lane stride 16 B = 4)')
ap.add_argument('--tst16-lines', type=int, default=4, help='lines touched by a 16-byte-per-lane threadgroup store (the skinny A staging: lane stride 64 B = 16; contiguous = 4)')
ap.add_argument('--xu-tld', type=float, default=0.0, help='candidate (mixLC ring: tile loads and converts add 70%% of the way to their sum): a tile load also occupies the core-wide convert unit for this many ns')
ap.add_argument('--store-block', type=int, default=-1, help='with --store-path: the store line path back-pressures ISSUE - a store cannot issue while more than this many lines are queued ahead of it on the path (-1 = unbounded queue: stores never block, the path only delays completion nobody waits for)')
ap.add_argument('--xu-ops', default='', help='comma-separated opcodes to route through the core-wide convert/extract unit in addition to CVT/BFEI (hypothesis test: 17168, the unclassed 16-bit extract, 33 per q3_K k-step)')
ap.add_argument('--mma-port-hold', type=float, default=0.0, help='REFUTED 2026-11-01 night (mmx2 at 3-4 per port, mmxh heterogeneous streams): kept for scoring. The 11-01 evening reading - an MMA holds its PORT\'s issue 16 clocks - came from dense INT rows that are the INT pipe\'s own rate. Use --mma-unit 11.7 --mma-issue 11.7 --mma-fp32 11.7 --mma-pipe -1 (rule N).')
ap.add_argument('--top-waits', type=int, default=0, help='print the N hot-loop sites with the largest operand wait per sg-iter (consumer, its waited-on producer)')
ap.add_argument('--store-fwd', action='store_true', help='candidate rule (2026-11-01 evening): a store (spill store, threadgroup store, device store) does not wait for its data operand at issue - it is queued and completes when the operand arrives (the nsg 4 FA body loads a Q^T tile and spills it in the next instruction at 21 sites: the sim exposed 36 ns each, the profiler charges spill stores 39 ns per chunk in total)')
ap.add_argument('--dump-waits', default='', help='write the per-site operand wait (ns per sg-iter, keyed by hot-loop pc) of the last N to this json, for a join against the profiler\'s per-site stall')
ap.add_argument('--tgmem-core', action='store_true', help='threadgroup memory as ONE core-wide unit: tile load 0.9 ns, 16-byte store 3.9, 2-byte store 1.2 (tldS/tstA/tstB probes at 16 simdgroups) instead of per-port pipes')
a = ap.parse_args()
T = json.load(open(a.table)); LAT_OP = {int(k): v for k, v in T['opcodes'].items()}; MEM = T['memory']
DEFAULT_LAT = {'FP32': 1.7, 'FP16': 1.6, 'INT': 1.8, 'CVT': 2.5, 'BFE': 2.0, 'SHF': 2.0, 'MMA': 11.7, 'BFEI': 2.0, 'CLD': 25.0, 'TLD': MEM['tg_load'], 'TST2': MEM['tg_store_to_load'] - MEM['tg_load'], 'TST16': MEM['tg_store_to_load'] - MEM['tg_load'], 'DST': 1.0, 'DLD': MEM['device_l1'], 'SPL_LD': 8.5, 'SPL_ST': 1.0, 'NONE': 1.0}
OWN = {'TST2': 3.3, 'TST16': 11.7, 'CVT': 1.4, 'BFE': 1.3, 'MMA': 11.7 if a.mma_queue == 0 else 0.0}   # one simdgroup's own spacing per kind
XU = {'CVT', 'BFEI'}   # the core-wide unit: converts AND the immediate bit-field extract 17165 (rng_cv / rng_bf / rng_is rings 2026-11-01 night: one per clock for the whole core); the register bfe 17166 and the shifts scale per port
TGM = {'TLD': 0.9, 'TST16': 3.9, 'TST2': 0.66}   # core-wide threadgroup-memory costs when --tgmem-core (TST2 1.2 -> 0.66: mmx3_s32 at 3-4 per port saturates the unit at 0.66 ns per 2-byte store, 2026-11-01 night)
stream_lat = MEM['device_l1'] if a.loads == 'cached' else float(a.loads)
body = pipes.hot_body(json.load(open(a.join))['instructions'])
P = []
for i in body:
    t = i['text']; lhs, _, rhs = t.partition(' = ') if ' = ' in t else ('', '', t)
    d = set(); u = set()
    for r in regs(lhs): d |= comps(r)
    for r in regs(rhs): u |= comps(r)
    sub, pipe, cost = pipes.classify(i)
    width = ''
    lat = LAT_OP.get(i['op'], DEFAULT_LAT.get(sub, 2.0)) if sub not in ('DLD', 'CLD', 'TLD', 'TST2', 'TST16', 'SPL_LD', 'SPL_ST') else DEFAULT_LAT[sub]
    base = regs(rhs) if sub == 'DLD' else None
    act = sub == 'DLD' and '<4 x s32>' in t and base and len(base) == 1 and '_' in REG.search(rhs).group(1)
    if sub == 'DLD' and a.dld_cost > 0: cost = a.dld_cost
    base = None; off = 0
    if sub == 'DLD':
        ops = i['text'].partition(' = ')[2].split(' :: ')[0]
        base = tuple(re.findall(r'\$r\d+(?:_r\d+)*', ops)); imms = re.findall(r'(?<![\w$])(-?\d+)(?![\w])', ops)
        off = int(imms[-2]) if len(imms) >= 2 else 0
        mw = re.search(r'load \(([^)]*)\)', i['text']); width = mw.group(1) if mw else ''
    nbytes = 0; mwb = re.search(r'load \(([^)]*)\)', i['text'])
    if sub in ('TST2', 'TST16'):
        ms = re.search(r'store \(([^)]*)\)', i['text']); width = ms.group(1) if ms else ''
    if mwb:
        m2 = re.match(r'<(\d+) x s(\d+)>', mwb.group(1)); m3 = re.match(r's(\d+)', mwb.group(1))
        nbytes = 32 * (int(m2.group(1)) * int(m2.group(2)) // 8 if m2 else (int(m3.group(1)) // 8 if m3 else 0))
    if sub == 'TLD' and a.tld_lat > 0: lat = a.tld_lat
    if sub == 'MMA' and a.mma_lat > 0: lat = a.mma_lat
    if sub == 'MMA' and a.mma_pipe != 0: cost = max(a.mma_pipe, 0.0)
    if sub == 'INT' and a.int_cost > 0: cost = a.int_cost
    if a.free_ops and str(i['op']) in a.free_ops.split(','): pipe = 'FP32X'
    if a.xu_ops and str(i['op']) in a.xu_ops.split(','): sub = 'BFEI'; cost = 0.9
    P.append(dict(d=d, u=u, sub=sub, pipe=pipe, cost=cost, lat=lat, act=act, op=i['op'], base=base, off=off, width=(width if sub in ('DLD', 'TST2', 'TST16') else ''), bytes=(nbytes if sub in ('DLD', 'TLD', 'CLD') else 0)))
WPC = Counter(); WPROD = {}
def run(N):
    WPC.clear(); WPROD.clear()
    pipe_free = defaultdict(float); port_free = defaultdict(float); xu_free = 0.0; tgm_free = 0.0; dld_free = 0.0; dp_free = 0.0; sp_free = 0.0
    st = [dict(k=k, port=k % a.ports, pc=0, it=0, last=-a.issue + (k * 131.0) % 400, ready={}, tst=[], wload=False, own=defaultdict(float), iter_end=[], w_op=0.0, w_res=0.0, w_own=0.0, w_bar=0.0, rng=random.Random(a.seed * 1000 + k), w_by=Counter(), prod={}) for k in range(N * a.ports)]
    bars = {}   # (group, it, pc) -> {stream k: arrival time}; released when every member has arrived
    busy = Counter(); total = len(st) * a.iters; done = 0
    while done < total:
        best = None
        for s in st:
            if s['it'] >= a.iters: continue
            p = P[s['pc']]
            mma_ps = 0.0
            t = max(s['last'] + a.issue, (0.0 if (a.store_fwd and p['sub'] in ('SPL_ST', 'TST2', 'TST16', 'DST')) else max([s['ready'].get(c, 0.0) for c in p['u']] + [0.0])), s['own'][p['sub']])
            if p['sub'] == 'TLD' and s['tst'] and not a.no_tst_wait: t = max(t, max(s['tst']))
            if a.tg and p['op'] == 466:
                key = (s['k'] // a.tg, s['it'], s['pc']); arr = bars.setdefault(key, [{}, set()])
                if s['k'] not in arr[0]: arr[0][s['k']] = t
                if len(arr[0]) < a.tg: continue   # waiting for the rest of the threadgroup
                t = max(arr[0].values()) + a.barrier_cost
            if best is None or t < best[0]: best = (t, s)
        t, s = best; p = P[s['pc']]; port = s['port']
        if p['u'] and s['ready'] and not (a.store_fwd and p['sub'] in ('SPL_ST', 'TST2', 'TST16', 'DST')):   # operand-wait attribution to the producer's pipe (once per issued instruction)
            rc = max(p['u'], key=lambda c: s['ready'].get(c, 0.0)); rt = s['ready'].get(rc, 0.0)
            if rt > s['last'] + a.issue: s['w_by'][s['prod'].get(rc, '-')] += rt - (s['last'] + a.issue)
            if (a.top_waits or a.dump_waits) and rt > s['last'] + a.issue: WPC[s['pc']] += rt - (s['last'] + a.issue); WPROD[s['pc']] = s.get('prodpc', {}).get(rc, -1)
        if a.tg and p['op'] == 466:
            key = (s['k'] // a.tg, s['it'], s['pc']); arr = bars[key]; s['w_bar'] += t - arr[0][s['k']]; arr[1].add(s['k'])
            if len(arr[1]) == a.tg: del bars[key]
        lat = p['lat']
        if p['sub'] == 'DLD':
            if a.batch_addr:
                stream_ld = (not a.batch_width) or p['width'] == a.batch_width
                new = stream_ld and (p['base'] != s.get('last_base') or p['off'] <= s.get('last_off', -1))
                if stream_ld: s['last_base'] = p['base']; s['last_off'] = p['off']
                if new: lat = stream_lat; s['line_ready'] = None
                else: lat = MEM['device_l1']
                s['nmiss'] = s.get('nmiss', 0) + (1 if new else 0); s['nld'] = s.get('nld', 0) + 1
            elif a.batch_lines:
                k = s.get('nld', 0); s['nld'] = k + 1
                if (k + a.batch_phase) % a.batch_lines == 0: lat = stream_lat; s['line_ready'] = None   # opens the lines; its ready time is fixed below once start is known
                else: lat = MEM['device_l1']
            elif a.all_miss: lat = stream_lat
            elif a.miss_random:
                lat = stream_lat if s['rng'].random() < 1.0 / a.miss_random else MEM['device_l1']
            elif a.miss_every:
                s['nld'] = s.get('nld', 0) + 1; lat = stream_lat if s['nld'] % a.miss_every == 1 or a.miss_every == 1 else MEM['device_l1']
            elif p['act'] or s['wload']: lat = MEM['device_l1']
            else: lat = stream_lat; s['wload'] = True
        start = max(t, port_free[port])
        if p['sub'] in XU:
            start = max(start, xu_free); xu_free = start + a.xu; busy['XU(core)'] += a.xu; done_t = start + lat
        elif a.dld_tgmem > 0 and p['sub'] == 'DLD':
            start = max(start, tgm_free); tgm_free = start + a.dld_tgmem; busy['TGMEM(core)'] += a.dld_tgmem; done_t = start + lat
        elif a.dld_core > 0 and p['sub'] == 'DLD':
            start = max(start, dld_free); dld_free = start + a.dld_core; busy['DLD(core)'] += a.dld_core; done_t = start + lat
        elif a.tgmem_core and p['sub'] in TGM:
            start = max(start, tgm_free); tgm_free = start + TGM[p['sub']]; busy['TGMEM(core)'] += TGM[p['sub']]; done_t = start + lat
        elif p['sub'] == 'MMA' and a.mma_queue > 0:
            key = (port, p['pipe']); pipe_start = max(pipe_free[key], start)
            if a.mma_unit > 0: pipe_start = max(pipe_start, pipe_free[(port, 'MMA')])
            hold = a.mma_fp32 if p['op'] in (2884, 2868, 2864) else a.mma_fp32_h
            if hold > 0: pipe_start = max(pipe_start, pipe_free[(port, 'FP32')]); pipe_free[(port, 'FP32')] = pipe_start + hold; busy['FP32'] += hold
            if a.mma_xu > 0: pipe_start = max(pipe_start, xu_free); xu_free = pipe_start + a.mma_xu; busy['XU(core)'] += a.mma_xu
            pipe_free[key] = pipe_start + p['cost']; busy[p['pipe']] += p['cost']
            if a.mma_unit > 0: pipe_free[(port, 'MMA')] = pipe_start + a.mma_unit; busy['MMA(unit)'] += a.mma_unit; mma_ps = pipe_start
            done_t = pipe_start + lat
        elif p['cost'] > 0 and a.fp32_queue and p['pipe'] == 'FP32':
            key = (port, p['pipe']); ps = max(start, pipe_free[key]); pipe_free[key] = ps + p['cost']; busy[p['pipe']] += p['cost']; done_t = ps + lat   # queued: the stream does not wait for the pipe
        elif p['cost'] > 0:
            key = (port, p['pipe']); start = max(start, pipe_free[key]); pipe_free[key] = start + p['cost']; busy[p['pipe']] += p['cost']; done_t = start + lat
        else: done_t = start + lat
        if a.store_path > 0 and p['sub'] in ('TST2', 'TST16'):
            sl = a.tst2_lines if p['sub'] == 'TST2' and 'x s16' not in p.get('width', '') else a.tst16_lines
            if a.store_block >= 0 and sp_free - start > a.store_block * a.store_path: start = sp_free - a.store_block * a.store_path   # the queue is full: issue waits
            sp_free = max(sp_free, start) + sl * a.store_path; busy['STLINES(core)'] += sl * a.store_path; done_t = max(done_t, sp_free)
        if a.xu_tld > 0 and p['sub'] == 'TLD':
            xs = max(start, xu_free); xu_free = xs + a.xu_tld; busy['XU(core)'] += a.xu_tld; done_t = max(done_t, xu_free)
        if a.data_path > 0 and p.get('bytes', 0) > 0:
            lines = max(1, -(-p['bytes'] // 128)); dp_free = max(dp_free, start) + lines * a.data_path; busy['LINES(core)'] += lines * a.data_path; done_t = max(done_t, dp_free)
        ready_ops = max([s['ready'].get(c, 0.0) for c in p['u']] + [0.0])
        if a.store_fwd and p['sub'] in ('SPL_ST', 'TST2', 'TST16', 'DST'): done_t = max(done_t, ready_ops + lat)
        if p['sub'] == 'TLD' and s['tst'] and not a.no_tst_wait: ready_ops = max(ready_ops, max(s['tst']))
        if a.store_fwd and p['sub'] in ('SPL_ST', 'TST2', 'TST16', 'DST'): ready_ops = 0.0
        s['w_op'] += max(0.0, ready_ops - (s['last'] + a.issue)); s['w_res'] += start - max(t, s['last'] + a.issue); s['w_own'] += max(0.0, t - max(ready_ops, s['last'] + a.issue))
        port_free[port] = start + (a.port_slot_fp16 if (a.port_slot_fp16 > 0 and p['pipe'] == 'FP16' and p['sub'] != 'MMA') else a.port_slot); s['last'] = start
        if p['sub'] == 'MMA' and a.mma_issue > 0: s['last'] = (mma_ps if a.mma_unit > 0 else start) + a.mma_issue - a.issue   # the MMA holds this stream's issue (from the unit's start under --mma-unit)
        if p['sub'] == 'MMA' and a.mma_port_hold > 0: port_free[port] = (mma_ps if a.mma_unit > 0 else start) + a.mma_port_hold   # the MMA holds the port's issue (from the unit's start under --mma-unit)
        if p['sub'] in OWN and OWN[p['sub']] > 0: s['own'][p['sub']] = start + OWN[p['sub']]
        if (a.batch_lines or a.batch_addr) and p['sub'] == 'DLD':
            if s.get('line_ready') is None: s['line_ready'] = done_t   # the miss that opened the lines
            elif (not a.batch_addr) or (not a.batch_width) or p['width'] == a.batch_width: done_t = max(done_t, s['line_ready'])   # a slice of the same lines: ready when the miss returns
        for c in p['d']: s['ready'][c] = done_t; s['prod'][c] = p['sub']; s.setdefault('prodpc', {})[c] = s['pc']
        if p['sub'] in ('TST2', 'TST16'): s['tst'].append(done_t)
        s['pc'] += 1
        if s['pc'] == len(P):
            s['pc'] = 0; s['it'] += 1; s['tst'] = []; s['wload'] = False; s['iter_end'].append(start); done += 1
    per = []
    for s in st:
        e = s['iter_end']; h = len(e) // 2; per.append((e[-1] - e[h - 1]) / (len(e) - h))
    t_sg = sum(per) / len(per)
    nit = sum(s['it'] for s in st); waits = {k: sum(s[k] for s in st) / nit for k in ('w_op', 'w_res', 'w_own', 'w_bar')}
    wb = Counter()
    for s_ in st: wb.update(s_['w_by'])
    if a.batch_addr: waits['misses'] = sum(s_.get('nmiss', 0) for s_ in st) / nit; waits['loads'] = sum(s_.get('nld', 0) for s_ in st) / nit
    waits['w_by'] = Counter({k: v / nit for k, v in wb.items()})
    span = max(s['iter_end'][-1] for s in st); n_ports = a.ports
    util = {k: (busy[k] / span) / (n_ports if not k.endswith('(core)') else 1) for k in busy}
    return t_sg, util, waits
print(f"{os.path.basename(a.join)}: {len(P)} instructions per iteration; loads {a.loads}; issue {a.issue}; port slot {a.port_slot}; MMA queue {a.mma_queue}; {a.ports} ports; convert unit {a.xu} ns core-wide" + (f"; threadgroups of {a.tg} streams sync at op 466" if a.tg else ""))
print(f"{'sg/port':>7s} {'sgs/core':>8s} {'ns per sg-iter':>14s} {'iter/us/core':>12s}   busy share (per-port pipes averaged; XU = the core's convert/bfe unit)")
for N in [int(x) for x in a.sgs.split(',')]:
    t_sg, util, w = run(N)
    print(f"{N:7d} {N * a.ports:8d} {t_sg:14.0f} {N * a.ports / t_sg * 1e3:12.1f}   " + ' '.join(f"{k} {v:4.2f}" for k, v in sorted(util.items(), key=lambda x: -x[1]) if v > 0.02)
          + f"   | per sg-iter: operand wait {w['w_op']:.0f} ns, own-unit wait {w['w_own']:.0f}, blocked by port/pipe {w['w_res']:.0f}, at barriers {w['w_bar']:.0f}, issuing {len(P) * a.issue:.0f}")
    if a.dump_waits:
        nit_ = N * a.ports * a.iters; json.dump({str(pc): {'wait': w_ / nit_, 'sub': P[pc]['sub'], 'text': body[pc]['text'][:90], 'prod_pc': WPROD.get(pc, -1), 'prod_sub': (P[WPROD[pc]]['sub'] if WPROD.get(pc, -1) >= 0 else '-')} for pc, w_ in WPC.items()}, open(a.dump_waits, 'w'))
    if a.top_waits:
        nit_ = N * a.ports * a.iters
        pairs = Counter()
        for pc, w_ in WPC.items(): pairs[(P[pc]['sub'], P[WPROD[pc]]['sub'] if WPROD.get(pc, -1) >= 0 else '-')] += w_ / nit_
        print('      operand wait by (consumer <- producer) class, ns/iter: ' + ' '.join(f"{c}<-{pr}:{v:.0f}" for (c, pr), v in pairs.most_common(12)))
        for pc, w_ in WPC.most_common(a.top_waits): print(f"      wait {w_ / nit_:6.0f} ns/iter  @{pc:4d} {P[pc]['sub']:6s} {body[pc]['text'][:70]:70s} <- @{WPROD.get(pc, -1):4d} {(P[WPROD[pc]]['sub'] if WPROD.get(pc, -1) >= 0 else '-'):6s} {(body[WPROD[pc]]['text'][:60] if WPROD.get(pc, -1) >= 0 else '')}")
    if a.batch_addr: print(f"      line model: {w['misses']:.1f} line-opening loads of {w['loads']:.0f} device loads per sg-iter")
    print('      operand wait by producer pipe (ns per sg-iter): ' + ' '.join(f"{k}:{v:.0f}" for k, v in w['w_by'].most_common(8)))
