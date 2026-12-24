#!/usr/bin/env python3
"""Check the five inspected probe bodies against their runtime profile joins."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

TREE = Path(__file__).resolve().parents[1]
BUILD = TREE / 'build-latency'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    campaign, evidence = map(Path, sys.argv[1:])
    spec = importlib.util.spec_from_file_location('disasm', TREE / 'perf/agx-disasm.py')
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    captures = [r for r in map(json.loads, (evidence / 'capture.jsonl').read_text().splitlines())
                if r['kind'] == 'measurement']
    summary = []
    for kernel, chains, regs, count in [('chase1', 1, 3, 16), ('chase2', 2, 4, 18),
                                       ('chase4', 4, 7, 20), ('chase8', 8, 12, 27), ('alu1', 0, 3, 16)]:
        debug = BUILD / (kernel + '.debug.gpubin')
        if not debug.exists():
            debug = TREE / (kernel + '.gpubin')
        a = decoder.text_section(decoder.native_image(str(debug)))
        b = decoder.text_section(decoder.native_image(str(BUILD / 'native' / (kernel + '.gpubin'))))
        require(a == b, kernel + ': MIR extraction changed native text')
        joined = json.loads((evidence / (kernel + '.join.json')).read_text())['instructions']
        loop = [i for i in joined if i['bb'].startswith('bb.2')]
        loads = [i for i in loop if i['mem'] == 'load s32']
        require(len(joined) == count and len(loads) == chains, kernel + ': unexpected body')
        require(len(loop) == (chains + 4 if chains else 5), kernel + ': unexpected loop')
        require(all(i['executed'] == 8193 for i in loop), kernel + ': wrong dynamic counts')
        destinations = []
        for row in loads:
            text = row['text'].replace('killed ', '').replace('renamable ', '')
            dest = re.search(r'\$(r\d+) =', text).group(1)
            require(f', ${dest}, 16, 0, 4 :: (load (s32)' in text,
                    kernel + ': load address does not use its previous result')
            destinations.append(dest)
        require(len(set(destinations)) == chains, kernel + ': shared dependency register')
        stats = (evidence / (kernel + '-stats.txt')).read_text()
        for field, expected in [('Spilled bytes', 0), ('Temporary register count', regs), ('Instruction count', count)]:
            observed = int(re.search(r'\n   ' + field + r'\s+(\d+)', stats).group(1))
            require(observed == expected, kernel + ': unexpected ' + field)
        rows = [r for r in captures if r['kernel'] == kernel]
        require(len(rows) == 1 and rows[0]['captured'] and rows[0]['steps'] == 8193
                and rows[0]['validated_outputs'] == 32 * max(1, chains), kernel + ': invalid capture outputs')
        summary.append(dict(kernel=kernel, body_instructions=count, hot_instructions=len(loop),
                            dependent_loads=chains, registers=regs, spill_bytes=0,
                            executions_per_loop_instruction=8193,
                            offline_debug_and_regular_native_text_identical=True))
    record = dict(passed=True, checked=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  metallib_sha256=hashlib.sha256((BUILD / 'dependent-loads.metallib').read_bytes()).hexdigest(),
                  scope='Offline final MIR and identical debug/regular native text; runtime instruction offsets/sizes, '
                        'static counts, registers/spills, exact dynamic loop counts. Runtime bytes have NOT been compared.',
                  capture_steps=8193, kernels=summary, evidence=str(evidence.resolve()))
    with (campaign / 'code-validation.json').open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print('Compiler/runtime structural checks passed for all five campaign kernels.')


if __name__ == '__main__':
    main()
