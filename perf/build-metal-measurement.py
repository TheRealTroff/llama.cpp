#!/usr/bin/env python3
"""Build the unchanged production shader plus a runtime-window diagnostic clone."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
out = root / 'build-measurement'
out.mkdir(exist_ok=True)
source = (root / 'ggml/src/ggml-metal/ggml-metal.metal').read_text()
name = 'kernel_mul_mm_skinny_q4_0_soa_f32'
start = source.index('kernel void ' + name + '(')
end = source.index('\n// 16-column variant', start)
body = source[start:end].replace(name, 'skinny_window')
old = 'ushort sgitg[[simdgroup_index_in_threadgroup]])'
assert body.count(old) == 1
body = body.replace(old, 'ushort sgitg[[simdgroup_index_in_threadgroup]],\n        constant uint & window_mask [[buffer(4)]])')
address = '(FC_mul_mm_sk_probe == 2) ? (ib & 1u) : ib'
assert body.count(address) == 2
body = body.replace(address, 'ib & window_mask')
control = '''
kernel void measurement_alu(device uint * out [[buffer(0)]], constant uint & steps [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    uint x = tid + 1;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < steps; ++i) { x = x*1664525u + 1013904223u; }
    out[tid] = x;
}
'''
(out / 'experiment.metal').write_text(source + '\n' + body + control)
subprocess.run(['xcrun', 'metal', '-fmodules-cache-path=' + str(out / 'module-cache'),
                '-DTURBO_USE_PAIR_LUT=1', '-I', str(root / 'ggml/src'), '-I', str(root / 'ggml/src/ggml-metal'),
                '-c', str(out / 'experiment.metal'), '-o', str(out / 'experiment.air')], check=True)
subprocess.run(['xcrun', 'metallib', str(out / 'experiment.air'), '-o', str(out / 'experiment.metallib')], check=True)
subprocess.run(['xcrun', 'clang++', '-O2', '-std=c++17', '-fobjc-arc', '-framework', 'Foundation',
                '-framework', 'Metal', '-I', str(root / 'ggml/src/ggml-metal'),
                str(root / 'perf/metal-measurement.mm'), '-o', str(out / 'metal-measurement')], check=True)
