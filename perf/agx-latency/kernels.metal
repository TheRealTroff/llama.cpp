#include <metal_stdlib>
using namespace metal;
// Each kernel: one dependent chain, U ops per loop iteration (U given in the name); the harness reports ns per iteration.
#define LOOP(U_BODY) for (uint i = 0; i < n; ++i) { U_BODY }
#define R8(X) X X X X X X X X
#define R16(X) R8(X) R8(X)

kernel void fma_f32_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    float x = as_type<float>(d[t]) * 1e-30f, a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    LOOP(R16(x = fma(x, a, b);)) o[t] = x; }
kernel void add_f32_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    float x = as_type<float>(d[t]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    LOOP(R16(x = x + b;)) o[t] = x; }
kernel void fma_f16_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    half x = half(d[t] & 7), a = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), b = half(d[t+1] & 1) * half(1e-3f);
    LOOP(R16(x = fma(x, a, b);)) o[t] = float(x); }
kernel void iadd_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint x = d[t], b = d[t+1];
    LOOP(R16(x = (x + b) ^ i;)) o[t] = float(x); }
kernel void imul_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint x = d[t], b = d[t+1] | 1u;
    LOOP(R16(x = (x * b) ^ i;)) o[t] = float(x); }
kernel void shiftand_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint x = d[t], b = d[t+1];
    LOOP(R16(x = ((x >> 3) & 0x0F0F0F0Fu) + b;)) o[t] = float(x); }
kernel void cvt_h2f_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // the dequant idiom: integer -> half -> scaled float, chained through the float
    float x = float(d[t] & 15); half s = half(d[t+1] & 1) + half(0.5f);
    LOOP(R16(x = float(half(x) * s) + 1.0f;)) o[t] = x; }
kernel void tg_rt_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], threadgroup uint * sm [[threadgroup(0)]]) {
    // threadgroup store -> load round trip through the stored value (own slot)
    uint x = d[t];
    LOOP(R16(sm[t] = x; x = sm[(t + (x >> 31)) & 31] + 1u;)) o[t] = float(x); }
kernel void tg_ld_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], threadgroup uint * sm [[threadgroup(0)]]) {
    // dependent threadgroup loads: pointer chase inside threadgroup memory (ring of 1024 entries)
    for (uint j = t; j < 1024; j += 32) sm[j] = (j + 37) & 1023;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint x = t;
    LOOP(R16(x = sm[x];)) o[t] = float(x); }
kernel void ld_chase_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // dependent device loads: pointer chase over buffer 0 (ring, --bytes sets the footprint: L1 / L2 / DRAM)
    uint x = d[t];
    LOOP(R16(x = d[x];)) o[t] = float(x); }
kernel void barrier_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], threadgroup uint * sm [[threadgroup(0)]]) {
    uint x = d[t];
    LOOP(R16(sm[t] = x; threadgroup_barrier(mem_flags::mem_threadgroup); x = sm[(t + 1) & 31] + 1u;)) o[t] = float(x); }
kernel void mma_f16_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // dependent simdgroup MMA: C = A*B + C, the accumulator chain of the tile
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8>(0.f);
    LOOP(R16(simdgroup_multiply_accumulate(c, a, b, c);))
    threadgroup float sm2[64]; simdgroup_store(c, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = sm2[t]; }
// FOLDED PROBE (kept for the record, 2026-10-30 evening): the four accumulators start equal and share a, b, so the compiler
// keeps ONE chain - the MIR has 8 MMAs per iteration, not 32. Same for mma4_u8, mma4_f32x16_u8, mma_h_indep4_u32, mma4_h_ctl_u4.
// Use mma16_regs_u16 / mmaf16_regs_u16 (operands loaded once, 16 distinct products) for MMA throughput.
kernel void mma_f16_indep4_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // four independent accumulators: throughput of the MMA unit from one simdgroup
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
    LOOP(R8(simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1); simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);))
    threadgroup float sm2[64]; simdgroup_store(c0, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = sm2[t]; }
kernel void fma_f32_indep4_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // four independent FMA chains: issue interval of one simdgroup
    float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, a = 1.0000001f, b = as_type<float>(d[t+1]) * 1e-30f;
    LOOP(R8(x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);)) o[t] = x0 + x1 + x2 + x3; }
kernel void add_f16_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    half x = half(d[t] & 7), b = half(d[t+1] & 1) * half(1e-3f);
    LOOP(R16(x = x + b;)) o[t] = float(x); }
kernel void cvt_i2h_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // the nibble -> half -> scaled -> back to int idiom, chained through the int
    uint x = d[t] & 15; half s = half(d[t+1] & 1) + half(0.5f);
    LOOP(R16(x = uint(half(x) * s) & 15u;)) o[t] = float(x); }

// ---- dual-issue and port-count probes (2026-10-30 afternoon) ----
// Throughput-bound chains (4+ independent) of two classes interleaved: if a simdgroup can issue the two classes together,
// the pair costs one issue slot; if not, two. Controls: 8 chains of one class. 'int' chain = xor with a loop-variant value.
#define F32X4 x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);
#define F16X4 h0 = fma(h0, ha, hb); h1 = fma(h1, ha, hb); h2 = fma(h2, ha, hb); h3 = fma(h3, ha, hb);
#define INTX4 y0 = (y0 << 1) ^ tt; y1 = (y1 << 1) ^ tt; y2 = (y2 << 1) ^ tt; y3 = (y3 << 1) ^ tt;   /* 2 ops each: shift, xor */
#define F32X4B x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b);
#define F16X4B h4 = fma(h4, ha, hb); h5 = fma(h5, ha, hb); h6 = fma(h6, ha, hb); h7 = fma(h7, ha, hb);
#define INTX4B y4 = (y4 << 1) ^ tt; y5 = (y5 << 1) ^ tt; y6 = (y6 << 1) ^ tt; y7 = (y7 << 1) ^ tt;
#define SETUP float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; \
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f; \
    half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); \
    half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f); \
    uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
#define FINISH o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7) + float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7);
#define DUAL_KERNEL(NAME, BODY) \
kernel void NAME(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) { \
    SETUP for (uint i = 0; i < n; ++i) { uint tt = c + i; R8(BODY) } FINISH }
DUAL_KERNEL(ctl_f32x8_u64,     F32X4 F32X4B)      // 64 f32 ops per iteration, one class
DUAL_KERNEL(ctl_f16x8_u64,     F16X4 F16X4B)
DUAL_KERNEL(ctl_intx8_u64,     INTX4 INTX4B)
DUAL_KERNEL(dual_f32x4_f16x4_u64, F32X4 F16X4)   // 32 + 32 ops of two classes
DUAL_KERNEL(dual_f32x4_intx4_u64, F32X4 INTX4)
DUAL_KERNEL(dual_f16x4_intx4_u64, F16X4 INTX4)
DUAL_KERNEL(ctl_f32x4_u32,     F32X4)             // 32 ops: the one-class half of the pair, for the baseline per iteration
// MMA against ALU: four independent MMA chains (issue-bound at 3.2 ns each) with 16 f32 fma per 4 MMAs
kernel void mma4_f32x16_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    SETUP
    simdgroup_half8x8 ma = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 mb = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; R8(simdgroup_multiply_accumulate(c0, ma, mb, c0); F32X4 simdgroup_multiply_accumulate(c1, ma, mb, c1); F32X4 simdgroup_multiply_accumulate(c2, ma, mb, c2); F32X4 simdgroup_multiply_accumulate(c3, ma, mb, c3); F32X4) }
    threadgroup float sm2[64]; simdgroup_store(c0, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = sm2[t] + x0 + x1 + x2 + x3 + float(h0) + float(y0); }
kernel void mma4_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    simdgroup_half8x8 ma = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 mb = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) { R8(simdgroup_multiply_accumulate(c0, ma, mb, c0); simdgroup_multiply_accumulate(c1, ma, mb, c1); simdgroup_multiply_accumulate(c2, ma, mb, c2); simdgroup_multiply_accumulate(c3, ma, mb, c3);) }
    threadgroup float sm2[64]; simdgroup_store(c0, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = sm2[t]; }
kernel void ctl_f32x16_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    SETUP for (uint i = 0; i < n; ++i) { uint tt = c + i; R8(F32X4 F32X4 F32X4 F32X4) } FINISH }

// ---- mul_mm tile unit costs (2026-10-30 afternoon, perf/kernel-perf-model.md 'Where the mul_mm tile's three quarters go') ----
// The acch n64 tile's per-simdgroup iteration: 64 half-accumulate MMAs (op860, not the half->float 2884 in the table),
// 32 simdgroup_load of 8x8 half tiles from threadgroup memory, 16 scattered 2-byte staging stores, two threadgroup barriers.
// half-accumulate MMA: dependent chain (latency), four independent chains (issue), core scaling (port slots)
kernel void mma_h_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c = make_filled_simdgroup_matrix<half, 8>(half(0.f));
    LOOP(R16(simdgroup_multiply_accumulate(c, a, b, c);))
    threadgroup half sm2[64]; simdgroup_store(c, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm2[t & 63]); }
kernel void mma_h_indep4_u32(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    LOOP(R8(simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1); simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);))
    threadgroup half sm2[64]; simdgroup_store(c0, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm2[t & 63]); }
// fill the 16 KB threadgroup buffer (8192 halves) from the data ring; every thread of the group participates
#define FILL_TG(SM) for (uint k = tid; k < 8192; k += tpg) SM[k] = half(d[k & 1023] & 7) * half(1e-3f); threadgroup_barrier(mem_flags::mem_threadgroup);
// simdgroup_load of 8x8 half tiles from threadgroup memory: 8 loads + 4 MMAs per iteration (the MMAs consume the tiles);
// loop-variant base so nothing hoists. Control: the same 4 MMAs with register-resident operands.
kernel void sgld8_mma4_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7;
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) {
        threadgroup const half * p = sm + (i & 7) * 512;
        simdgroup_load(m0, p, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false);
        simdgroup_load(m4, p + 256, 8, 0, false); simdgroup_load(m5, p + 320, 8, 0, false); simdgroup_load(m6, p + 384, 8, 0, false); simdgroup_load(m7, p + 448, 8, 0, false);
        simdgroup_multiply_accumulate(c0, m0, m1, c0); simdgroup_multiply_accumulate(c1, m2, m3, c1); simdgroup_multiply_accumulate(c2, m4, m5, c2); simdgroup_multiply_accumulate(c3, m6, m7, c3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
kernel void mma4_h_ctl_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f));
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    LOOP(simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1); simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);)
    threadgroup half sm2[64]; simdgroup_store(c0, sm2, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm2[t & 63]); }
// the tile's staging stores: 16 scattered 2-byte threadgroup stores per lane per iteration with the exact address pattern of
// kernel_mul_mm (sa + 64*ib + 8*ly + lx; NL0 = 2), rotating over four 4 KB regions so nothing is elided
kernel void tst16_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8;
    half v = half(d[t] & 7) * half(1e-3f);
    for (uint i = 0; i < n; ++i) {
        threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f);
#define ST(I) sa[64 * (8 * (2 * il0 + (I) / 8) + sy) + 8 * ((I) % 8) + lx] = vi;
        ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[tid]); }
// the same 16 values stored as two 16-byte vector stores (what a transposed staging would cost)
kernel void tst2v_u2(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    half v = half(d[t] & 7) * half(1e-3f);
    for (uint i = 0; i < n; ++i) {
        threadgroup half4 * sa = (threadgroup half4 *)(sm + (i & 3) * 2048) + 2 * (tid & 255); const half vi = v + half(i & 7) * half(1e-4f);
        sa[0] = half4(vi, vi, vi, vi); sa[1] = half4(vi, vi, vi, vi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[tid]); }
// one 8-wide k sub-step of the n64 tile: 4 A loads + 4 B loads + 16 half-accumulate MMAs into 16 accumulators (explicitly
// unrolled: a loop over an array of simdgroup matrices indexes it dynamically and spills, 1397 ns per iteration measured)
#define LD4(M, P) simdgroup_load(M##0, P, 8, 0, false); simdgroup_load(M##1, P + 64, 8, 0, false); simdgroup_load(M##2, P + 128, 8, 0, false); simdgroup_load(M##3, P + 192, 8, 0, false);
#define MMA4(A, C) simdgroup_multiply_accumulate(C##0, A, b0, C##0); simdgroup_multiply_accumulate(C##1, A, b1, C##1); simdgroup_multiply_accumulate(C##2, A, b2, C##2); simdgroup_multiply_accumulate(C##3, A, b3, C##3);
#define ST4(C) simdgroup_store(C##0, sm + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += float(sm[64 * sg + (tid & 63)]); \
    simdgroup_store(C##1, sm + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += float(sm[64 * sg + (tid & 63)]); \
    simdgroup_store(C##2, sm + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += float(sm[64 * sg + (tid & 63)]); \
    simdgroup_store(C##3, sm + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += float(sm[64 * sg + (tid & 63)]);
kernel void substep_h_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    for (uint i = 0; i < n; ++i) {
        threadgroup const half * la = sm + (i & 3) * 1024 + 256 * (sg % 2);
        threadgroup const half * lb = sm + (i & 3) * 1024 + 512 + 256 * ((sg / 2) % 2);
        LD4(a, la) LD4(b, lb)
        MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f;
    ST4(c0) ST4(c1) ST4(c2) ST4(c3)
    o[t] = acc; }
// load-count ladder at fixed 4 MMAs: 4 and 16 tile loads per iteration (8 is sgld8_mma4_u8) -> the per-load cost is the slope
kernel void sgld4_mma4_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3;
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) {
        threadgroup const half * p = sm + (i & 7) * 512;
        simdgroup_load(m0, p, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false);
        simdgroup_multiply_accumulate(c0, m0, b, c0); simdgroup_multiply_accumulate(c1, m1, b, c1); simdgroup_multiply_accumulate(c2, m2, b, c2); simdgroup_multiply_accumulate(c3, m3, b, c3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
kernel void sgld16_mma4_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15;
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) {
        threadgroup const half * p = sm + (i & 7) * 1024;
        simdgroup_load(m0, p, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false);
        simdgroup_load(m4, p + 256, 8, 0, false); simdgroup_load(m5, p + 320, 8, 0, false); simdgroup_load(m6, p + 384, 8, 0, false); simdgroup_load(m7, p + 448, 8, 0, false);
        simdgroup_load(m8, p + 512, 8, 0, false); simdgroup_load(m9, p + 576, 8, 0, false); simdgroup_load(m10, p + 640, 8, 0, false); simdgroup_load(m11, p + 704, 8, 0, false);
        simdgroup_load(m12, p + 768, 8, 0, false); simdgroup_load(m13, p + 832, 8, 0, false); simdgroup_load(m14, p + 896, 8, 0, false); simdgroup_load(m15, p + 960, 8, 0, false);
        simdgroup_multiply_accumulate(c0, m0, m1, c0); simdgroup_multiply_accumulate(c1, m2, m3, c1); simdgroup_multiply_accumulate(c2, m4, m5, c2); simdgroup_multiply_accumulate(c3, m6, m7, c3);
        simdgroup_multiply_accumulate(c0, m8, m9, c0); simdgroup_multiply_accumulate(c1, m10, m11, c1); simdgroup_multiply_accumulate(c2, m12, m13, c2); simdgroup_multiply_accumulate(c3, m14, m15, c3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }

// ---- tile-load probes (2026-10-30): load->MMA latency, load->ALU latency, outstanding-load ladder, pure tile-load throughput ----
// one tile load feeding one MMA (c carried): the load->MMA latency plus one MMA issue
kernel void ld1_mma1_u1(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0; simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f));
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 7) * 512; simdgroup_load(m0, p, 8, 0, false); simdgroup_multiply_accumulate(c0, m0, b, c0); }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 63]); }
// one tile load consumed by a half add through thread_elements (load->ALU latency of the same instruction)
kernel void ld1_te1_u1(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0; half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 7) * 512; simdgroup_load(m0, p, 8, 0, false); h += m0.thread_elements()[0]; }
    o[t] = float(h); }
// 2 tile loads, one MMA on the first, the other 1 consumed by half adds
kernel void ld2_mma1_u2(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1; simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)); half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 3) * 1024; simdgroup_load(m0, p + 0, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_multiply_accumulate(c0, m0, b, c0); h += m1.thread_elements()[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 63]) + float(h); }
// 4 tile loads, one MMA on the first, the other 3 consumed by half adds
kernel void ld4_mma1_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3; simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)); half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 3) * 1024; simdgroup_load(m0, p + 0, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false); simdgroup_multiply_accumulate(c0, m0, b, c0); h += m1.thread_elements()[0]; h += m2.thread_elements()[0]; h += m3.thread_elements()[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 63]) + float(h); }
// 8 tile loads, one MMA on the first, the other 7 consumed by half adds
kernel void ld8_mma1_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)); half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 3) * 1024; simdgroup_load(m0, p + 0, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false); simdgroup_load(m4, p + 256, 8, 0, false); simdgroup_load(m5, p + 320, 8, 0, false); simdgroup_load(m6, p + 384, 8, 0, false); simdgroup_load(m7, p + 448, 8, 0, false); simdgroup_multiply_accumulate(c0, m0, b, c0); h += m1.thread_elements()[0]; h += m2.thread_elements()[0]; h += m3.thread_elements()[0]; h += m4.thread_elements()[0]; h += m5.thread_elements()[0]; h += m6.thread_elements()[0]; h += m7.thread_elements()[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 63]) + float(h); }
// 12 tile loads, one MMA on the first, the other 11 consumed by half adds
kernel void ld12_mma1_u12(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11; simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)); half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 3) * 1024; simdgroup_load(m0, p + 0, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false); simdgroup_load(m4, p + 256, 8, 0, false); simdgroup_load(m5, p + 320, 8, 0, false); simdgroup_load(m6, p + 384, 8, 0, false); simdgroup_load(m7, p + 448, 8, 0, false); simdgroup_load(m8, p + 512, 8, 0, false); simdgroup_load(m9, p + 576, 8, 0, false); simdgroup_load(m10, p + 640, 8, 0, false); simdgroup_load(m11, p + 704, 8, 0, false); simdgroup_multiply_accumulate(c0, m0, b, c0); h += m1.thread_elements()[0]; h += m2.thread_elements()[0]; h += m3.thread_elements()[0]; h += m4.thread_elements()[0]; h += m5.thread_elements()[0]; h += m6.thread_elements()[0]; h += m7.thread_elements()[0]; h += m8.thread_elements()[0]; h += m9.thread_elements()[0]; h += m10.thread_elements()[0]; h += m11.thread_elements()[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 63]) + float(h); }
// 16 tile loads, one MMA on the first, the other 15 consumed by half adds
kernel void ld16_mma1_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15; simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)); half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 3) * 1024; simdgroup_load(m0, p + 0, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false); simdgroup_load(m4, p + 256, 8, 0, false); simdgroup_load(m5, p + 320, 8, 0, false); simdgroup_load(m6, p + 384, 8, 0, false); simdgroup_load(m7, p + 448, 8, 0, false); simdgroup_load(m8, p + 512, 8, 0, false); simdgroup_load(m9, p + 576, 8, 0, false); simdgroup_load(m10, p + 640, 8, 0, false); simdgroup_load(m11, p + 704, 8, 0, false); simdgroup_load(m12, p + 768, 8, 0, false); simdgroup_load(m13, p + 832, 8, 0, false); simdgroup_load(m14, p + 896, 8, 0, false); simdgroup_load(m15, p + 960, 8, 0, false); simdgroup_multiply_accumulate(c0, m0, b, c0); h += m1.thread_elements()[0]; h += m2.thread_elements()[0]; h += m3.thread_elements()[0]; h += m4.thread_elements()[0]; h += m5.thread_elements()[0]; h += m6.thread_elements()[0]; h += m7.thread_elements()[0]; h += m8.thread_elements()[0]; h += m9.thread_elements()[0]; h += m10.thread_elements()[0]; h += m11.thread_elements()[0]; h += m12.thread_elements()[0]; h += m13.thread_elements()[0]; h += m14.thread_elements()[0]; h += m15.thread_elements()[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 63]) + float(h); }
// 8 tile loads consumed by half adds only: pure tile-load cost per simdgroup and per core
kernel void ld8_te_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; half h = half(d[t] & 7);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 7) * 512;
        simdgroup_load(m0, p, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false);
        simdgroup_load(m4, p + 256, 8, 0, false); simdgroup_load(m5, p + 320, 8, 0, false); simdgroup_load(m6, p + 384, 8, 0, false); simdgroup_load(m7, p + 448, 8, 0, false);
        h += m0.thread_elements()[0]; h += m1.thread_elements()[0]; h += m2.thread_elements()[0]; h += m3.thread_elements()[0]; h += m4.thread_elements()[0]; h += m5.thread_elements()[0]; h += m6.thread_elements()[0]; h += m7.thread_elements()[0]; }
    o[t] = float(h); }
// 4 tile loads consumed by half adds beside 4 MMAs on register operands: loads present, MMAs not fed by them
kernel void ld4_te_mma4reg_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3; half h = half(d[t] & 7);
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f)), b = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 7) * 512;
        simdgroup_load(m0, p, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false);
        simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1); simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);
        h += m0.thread_elements()[0]; h += m1.thread_elements()[0]; h += m2.thread_elements()[0]; h += m3.thread_elements()[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]) + float(h); }

// ---- MMA operand-source probes (2026-10-30): is the slow MMA (16 clocks) about operands changing, or operands written by a load? ----
// four distinct register-resident (a,b) pairs, loop-invariant: operands change every MMA, nothing loaded
kernel void mma4_regvar_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    simdgroup_half8x8 a0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+0] & 1) * half(1e-3f)); simdgroup_half8x8 a1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f)); simdgroup_half8x8 a2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+2] & 1) * half(1e-3f)); simdgroup_half8x8 a3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+3] & 1) * half(1e-3f));
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)); simdgroup_half8x8 b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)); simdgroup_half8x8 b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)); simdgroup_half8x8 b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    LOOP(simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a1, b1, c1); simdgroup_multiply_accumulate(c2, a2, b2, c2); simdgroup_multiply_accumulate(c3, a3, b3, c3);)
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
// a fixed, b varies
kernel void mma4_bvar_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    simdgroup_half8x8 a0 = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f)); simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)); simdgroup_half8x8 b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)); simdgroup_half8x8 b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)); simdgroup_half8x8 b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    LOOP(simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a0, b1, c1); simdgroup_multiply_accumulate(c2, a0, b2, c2); simdgroup_multiply_accumulate(c3, a0, b3, c3);)
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
// a varies, b fixed
kernel void mma4_avar_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    simdgroup_half8x8 a0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+0] & 1) * half(1e-3f)); simdgroup_half8x8 a1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f)); simdgroup_half8x8 a2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+2] & 1) * half(1e-3f)); simdgroup_half8x8 a3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+3] & 1) * half(1e-3f)); simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    LOOP(simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a1, b0, c1); simdgroup_multiply_accumulate(c2, a2, b0, c2); simdgroup_multiply_accumulate(c3, a3, b0, c3);)
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
// one (a,b) pair rewritten by ALU every iteration (thread_elements), then four MMAs on it
kernel void mma4_aluvar_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    simdgroup_half8x8 a0 = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f)); simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)); half h = half(d[t+1] & 1) * half(1e-4f);
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    LOOP(a0.thread_elements()[0] += h; b0.thread_elements()[1] += h; simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a0, b0, c1); simdgroup_multiply_accumulate(c2, a0, b0, c2); simdgroup_multiply_accumulate(c3, a0, b0, c3);)
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
// one tile load into a per iteration, then four MMAs on (a, b fixed): a load-written operand reused four times
kernel void mma4_ldA_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0; simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + (i & 7) * 512; simdgroup_load(a0, p, 8, 0, false); simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a0, b0, c1); simdgroup_multiply_accumulate(c2, a0, b0, c2); simdgroup_multiply_accumulate(c3, a0, b0, c3); }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
// four tile loads from DEVICE memory (L1-resident 4 KB), then four MMAs on them: the staging-free path
kernel void ld4dev_mma4_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    simdgroup_half8x8 m0, m1, m2, m3; simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f));
    simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c1 = c0, c2 = c0, c3 = c0;
    device const half * dh = (device const half *) d;
    for (uint i = 0; i < n; ++i) { device const half * p = dh + (i & 7) * 256;
        simdgroup_load(m0, p, 8, 0, false); simdgroup_load(m1, p + 64, 8, 0, false); simdgroup_load(m2, p + 128, 8, 0, false); simdgroup_load(m3, p + 192, 8, 0, false);
        simdgroup_multiply_accumulate(c0, m0, b0, c0); simdgroup_multiply_accumulate(c1, m1, b0, c1); simdgroup_multiply_accumulate(c2, m2, b0, c2); simdgroup_multiply_accumulate(c3, m3, b0, c3); }
    threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sm, 8); simdgroup_store(c1, sm + 64, 8); simdgroup_store(c2, sm + 128, 8); simdgroup_store(c3, sm + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[t & 255]); }
// float-accumulate MMA with four distinct register pairs (is the operand cost the same for the half->float form?)
kernel void mmaf4_regvar_u4(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    simdgroup_half8x8 a0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+0] & 1) * half(1e-3f)); simdgroup_half8x8 a1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f)); simdgroup_half8x8 a2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+2] & 1) * half(1e-3f)); simdgroup_half8x8 a3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+3] & 1) * half(1e-3f));
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)); simdgroup_half8x8 b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)); simdgroup_half8x8 b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)); simdgroup_half8x8 b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
    LOOP(simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a1, b1, c1); simdgroup_multiply_accumulate(c2, a2, b2, c2); simdgroup_multiply_accumulate(c3, a3, b3, c3);)
    threadgroup float * sf = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sf, 8); simdgroup_store(c1, sf + 64, 8); simdgroup_store(c2, sf + 128, 8); simdgroup_store(c3, sf + 192, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = sf[t & 255]; }

// ---- CLEAN MMA probes (2026-10-30 evening). The morning probes (mma_f16_indep4_u16, mma4_u8, mma4_f32x16_u8, mma_h_indep4_u32)
// had four accumulator chains with identical inputs; the compiler folded them into ONE chain (8 MMAs per iteration, not 32),
// so their issue/slot/pipe numbers were 4x too optimistic. Here the 4 A and 4 B operands are loaded once before the loop
// (distinct data), the 16 products are distinct, nothing folds; the loop body is 16 MMAs and nothing else.
kernel void mma16_regs_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc; }
kernel void mmaf16_regs_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8>(0.f), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
    threadgroup float * sf = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f;
#define STF4(C) simdgroup_store(C##0, sf + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += sf[64 * sg + (tid & 63)]; \
    simdgroup_store(C##1, sf + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += sf[64 * sg + (tid & 63)]; \
    simdgroup_store(C##2, sf + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += sf[64 * sg + (tid & 63)]; \
    simdgroup_store(C##3, sf + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); acc += sf[64 * sg + (tid & 63)];
    STF4(c0) STF4(c1) STF4(c2) STF4(c3) o[t] = acc; }
// 16 MMAs + 64 FP32 FMAs (8 chains) per iteration, and 16 MMAs + 64 FP16 FMAs: additive or overlapped?
kernel void mma16_f32x64_u80(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    SETUP
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc + x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
kernel void mma16_f16x64_u80(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    SETUP
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc + float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
// control: 64 FP16 FMAs alone with the same 8-chain structure (the FP32 control is ctl_f32x8_u64)
kernel void f16x64_u64(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    SETUP
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
    o[t] = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
// 16 MMAs interleaved with 64 FP32 FMAs in program order (4 FMAs after each MMA): if the MMA only holds the matrix pipe,
// the FMAs hide under it and the iteration stays near 16 x 11.7; if it holds the issue slot, this equals mma16_f32x64_u80 (223)
kernel void mma16_f32x64_il_u80(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    SETUP
#define MI(C, A, B) simdgroup_multiply_accumulate(C, A, B, C); F32X4
#define MIB(C, A, B) simdgroup_multiply_accumulate(C, A, B, C); F32X4B
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt;
        MI(c00, a0, b0) MIB(c01, a0, b1) MI(c02, a0, b2) MIB(c03, a0, b3) MI(c10, a1, b0) MIB(c11, a1, b1) MI(c12, a1, b2) MIB(c13, a1, b3)
        MI(c20, a2, b0) MIB(c21, a2, b1) MI(c22, a2, b2) MIB(c23, a2, b3) MI(c30, a3, b0) MIB(c31, a3, b1) MI(c32, a3, b2) MIB(c33, a3, b3) }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc + x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
// the same interleave with a simdgroup_barrier(mem_none) after each MMA+4 FMA group: a compiler scheduling fence (the mul_mm
// tile uses the same fence), so the program order is MMA, 4 FMAs, MMA, 4 FMAs, ...
kernel void mma16_f32x64_fence_u80(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    SETUP
#define MF(C, A, B) simdgroup_multiply_accumulate(C, A, B, C); F32X4 simdgroup_barrier(mem_flags::mem_none);
#define MFB(C, A, B) simdgroup_multiply_accumulate(C, A, B, C); F32X4B simdgroup_barrier(mem_flags::mem_none);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt;
        MF(c00, a0, b0) MFB(c01, a0, b1) MF(c02, a0, b2) MFB(c03, a0, b3) MF(c10, a1, b0) MFB(c11, a1, b1) MF(c12, a1, b2) MFB(c13, a1, b3)
        MF(c20, a2, b0) MFB(c21, a2, b1) MF(c22, a2, b2) MFB(c23, a2, b3) MF(c30, a3, b0) MFB(c31, a3, b1) MF(c32, a3, b2) MFB(c33, a3, b3) }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc + x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
// 16 MMAs with a fence after each and nothing else: the fence's own cost
kernel void mma16_fence_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
#define MX(C, A, B) simdgroup_multiply_accumulate(C, A, B, C); simdgroup_barrier(mem_flags::mem_none);
    for (uint i = 0; i < n; ++i) {
        MX(c00, a0, b0) MX(c01, a0, b1) MX(c02, a0, b2) MX(c03, a0, b3) MX(c10, a1, b0) MX(c11, a1, b1) MX(c12, a1, b2) MX(c13, a1, b3)
        MX(c20, a2, b0) MX(c21, a2, b1) MX(c22, a2, b2) MX(c23, a2, b3) MX(c30, a3, b0) MX(c31, a3, b1) MX(c32, a3, b2) MX(c33, a3, b3) }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc; }
// 16 MMAs + 64 INT ops (8 shift/xor chains): do integer instructions issue while the matrix pipe is busy? (FP32 FMAs did not: 223 = 175 + 48)
kernel void mma16_intx64_u80(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    SETUP
    for (uint i = 0; i < n; ++i) { uint tt = c + i; MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) INTX4 INTX4B INTX4 INTX4B INTX4 INTX4B INTX4 INTX4B }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc + float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// 16 MMAs + 32 threadgroup tile loads consumed by integer adds (thread_elements bit-cast): memory instructions beside the pipe
kernel void mma16_ld32_u48(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7)))
    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
#define LD8TE(P) simdgroup_load(m0, P, 8, 0, false); simdgroup_load(m1, P + 64, 8, 0, false); simdgroup_load(m2, P + 128, 8, 0, false); simdgroup_load(m3, P + 192, 8, 0, false); \
    simdgroup_load(m4, P + 256, 8, 0, false); simdgroup_load(m5, P + 320, 8, 0, false); simdgroup_load(m6, P + 384, 8, 0, false); simdgroup_load(m7, P + 448, 8, 0, false); \
    y += (uint) as_type<ushort>(m0.thread_elements()[0]) ^ (uint) as_type<ushort>(m1.thread_elements()[0]) ^ (uint) as_type<ushort>(m2.thread_elements()[0]) ^ (uint) as_type<ushort>(m3.thread_elements()[0]) ^ (uint) as_type<ushort>(m4.thread_elements()[0]) ^ (uint) as_type<ushort>(m5.thread_elements()[0]) ^ (uint) as_type<ushort>(m6.thread_elements()[0]) ^ (uint) as_type<ushort>(m7.thread_elements()[0]);
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) LD8TE(p) LD8TE((p + 512)) LD8TE((p + 64)) LD8TE((p + 576)) }
    threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) o[t] = acc + float(y & 1); }
kernel void ld32_u32(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
    for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8TE(p) LD8TE((p + 512)) LD8TE((p + 64)) LD8TE((p + 576)) }
    o[t] = float(y & 1); }

// ---- class-mix matrix (2026-10-30 night): simdgroups with (sg & 4) == 0 run class A (0-3, 8-11), the others class B, in one
// threadgroup (= one core). The first version split even/odd and every MMA pair came out at the 16-simdgroup pure-MMA time: the
// port is chosen by simdgroup index, and even/odd put one class on two ports; (sg & 4) covers all four with either half.
// Second version: three class bodies were not what their names said (checked with mir-check.py): the shift/xor int chain folded
// to 21 ops, thread_elements()[0] turned the tile loads into 2-byte loads, float(half(v)) became one round op. Bodies below are
// the checked ones; work per simdgroup per iteration as the comment on each class says. Analyzer: mix-matrix.py
#define CVT8 v0 = float(half(v0)) + vc; v1 = float(half(v1)) + vc; v2 = float(half(v2)) + vc; v3 = float(half(v3)) + vc; v4 = float(half(v4)) + vc; v5 = float(half(v5)) + vc; v6 = float(half(v6)) + vc; v7 = float(half(v7)) + vc;
#define INT8S y0 = (y0 ^ tt) + (y0 >> 3); y1 = (y1 ^ tt) + (y1 >> 3); y2 = (y2 ^ tt) + (y2 >> 3); y3 = (y3 ^ tt) + (y3 >> 3); y4 = (y4 ^ tt) + (y4 >> 3); y5 = (y5 ^ tt) + (y5 >> 3); y6 = (y6 ^ tt) + (y6 >> 3); y7 = (y7 ^ tt) + (y7 >> 3);
#define DEQ8 q0 = uint(half(q0) * qs) & 15u; q1 = uint(half(q1) * qs) & 15u; q2 = uint(half(q2) * qs) & 15u; q3 = uint(half(q3) * qs) & 15u; q4 = uint(half(q4) * qs) & 15u; q5 = uint(half(q5) * qs) & 15u; q6 = uint(half(q6) * qs) & 15u; q7 = uint(half(q7) * qs) & 15u;
#define W(M) as_type<uint>(half2(M.thread_elements()[0], M.thread_elements()[1]))
#define LD8W(P) simdgroup_load(m0, P, 8, 0, false); simdgroup_load(m1, P + 64, 8, 0, false); simdgroup_load(m2, P + 128, 8, 0, false); simdgroup_load(m3, P + 192, 8, 0, false); \
    simdgroup_load(m4, P + 256, 8, 0, false); simdgroup_load(m5, P + 320, 8, 0, false); simdgroup_load(m6, P + 384, 8, 0, false); simdgroup_load(m7, P + 448, 8, 0, false); \
    y += W(m0) ^ W(m1) ^ W(m2) ^ W(m3) ^ W(m4) ^ W(m5) ^ W(m6) ^ W(m7);
// f32: 64 f32 fma (2212)
kernel void pure_f32(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    o[t] = r; }
// f16: 64 f16 fma (820)
kernel void pure_f16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    o[t] = r; }
// int: 96 int ops: 32 xor + 32 shift + 32 add
kernel void pure_int(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    o[t] = r; }
// cvt: 64 round-to-half (1037) + 16 f32 add
kernel void pure_cvt(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    o[t] = r; }
// deq: 32 x (int->half cvt, f16 mul, half->int cvt, and)
kernel void pure_deq(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    o[t] = r; }
// tld: 32 tile loads (13201) + 32 xor
kernel void pure_tld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    o[t] = r; }
// tst: 16 x 2-byte tg stores (14161)
kernel void pure_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
// mma: 16 MMA (860)
kernel void pure_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
// dld: 1 x 16 B device load + 4 xor
kernel void pure_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_f32_f16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    o[t] = r; }
kernel void mix_f32_int(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    o[t] = r; }
kernel void mix_f32_cvt(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    o[t] = r; }
kernel void mix_f32_deq(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    o[t] = r; }
kernel void mix_f32_tld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    o[t] = r; }
kernel void mix_f32_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
kernel void mix_f32_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_f32_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
          for (uint i = 0; i < n; ++i) { F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B F32X4 F32X4B }
          r = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_f16_int(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    o[t] = r; }
kernel void mix_f16_cvt(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    o[t] = r; }
kernel void mix_f16_deq(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    o[t] = r; }
kernel void mix_f16_tld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    o[t] = r; }
kernel void mix_f16_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
kernel void mix_f16_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_f16_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { half h0 = half(d[t] & 7), h1 = h0 + half(1e-3f), h2 = h0 + half(2e-3f), h3 = h0 + half(3e-3f), h4 = h0 + half(4e-3f), h5 = h0 + half(5e-3f), h6 = h0 + half(6e-3f), h7 = h0 + half(7e-3f); half ha = half(1.0f) + half(d[t+2] & 1) * half(1e-3f), hb = half(d[t+1] & 1) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B F16X4 F16X4B }
          r = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_int_cvt(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    else
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    o[t] = r; }
kernel void mix_int_deq(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    else
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    o[t] = r; }
kernel void mix_int_tld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    else
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    o[t] = r; }
kernel void mix_int_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    else
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
kernel void mix_int_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_int_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint y0 = d[t], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7, c = d[t+1];
          for (uint i = 0; i < n; ++i) { uint tt = c + i; INT8S INT8S INT8S INT8S }
          r = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_cvt_deq(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    else
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    o[t] = r; }
kernel void mix_cvt_tld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    else
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    o[t] = r; }
kernel void mix_cvt_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    else
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
kernel void mix_cvt_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_cvt_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { float v0 = as_type<float>(d[t]) * 1e-30f + 1.0f, v1 = v0 + 0.1f, v2 = v0 + 0.2f, v3 = v0 + 0.3f, v4 = v0 + 0.4f, v5 = v0 + 0.5f, v6 = v0 + 0.6f, v7 = v0 + 0.7f; float vc = as_type<float>(d[t+1]) * 1e-30f + 1e-3f;
          for (uint i = 0; i < n; ++i) { CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 CVT8 }
          r = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7; }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_deq_tld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    else
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    o[t] = r; }
kernel void mix_deq_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    else
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
kernel void mix_deq_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_deq_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { uint q0 = d[t] & 15, q1 = (d[t] >> 4) & 15, q2 = (d[t] >> 8) & 15, q3 = (d[t] >> 12) & 15, q4 = (d[t+1]) & 15, q5 = (d[t+1] >> 4) & 15, q6 = (d[t+1] >> 8) & 15, q7 = (d[t+1] >> 12) & 15; half qs = half(d[t+2] & 1) + half(0.5f);
          for (uint i = 0; i < n; ++i) { DEQ8 DEQ8 DEQ8 DEQ8 }
          r = float(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7); }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_tld_tst(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    else
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    o[t] = r; }
kernel void mix_tld_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_tld_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
          for (uint i = 0; i < n; ++i) { threadgroup const half * p = sm + 4096 + (i & 3) * 1024; LD8W(p) LD8W((p + 512)) LD8W((p + 64)) LD8W((p + 576)) }
          r = float(y & 1); }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_tst_mma(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    else
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    o[t] = r; }
kernel void mix_tst_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { const short il0 = tid % 2, lx = (tid / 2) % 8, sy = ((tid / 2) / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
          for (uint i = 0; i < n; ++i) { threadgroup half * sa = sm + (i & 3) * 2048; const half vi = v + half(i & 7) * half(1e-4f); ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7) ST(8) ST(9) ST(10) ST(11) ST(12) ST(13) ST(14) ST(15) }
          r = float(sm[tid]); }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
kernel void mix_mma_dld(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    else
        { device const uint4 * d4 = (device const uint4 *) d; const uint mask = (nbytes / 16) - 1; uint4 z = uint4(0);
          for (uint i = 0; i < n; ++i) { z ^= d4[(i * tpg + tid) & mask]; }
          r = float((z.x ^ z.y ^ z.z ^ z.w) & 1); }
    o[t] = r; }
// port-mapping probes: 16 MMAs on half the simdgroups, the rest idle (even half: 673 ns = the 16-simdgroup time; (sg & 4) and (sg & 2) halves: 347 = the 8-simdgroup time)
kernel void port_mma_even(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 1) == 0)
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    else
        { uint w = d[t]; r = float(w & 1); }
    o[t] = r; }
kernel void port_mma_low(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 4) == 0)
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    else
        { uint w = d[t]; r = float(w & 1); }
    o[t] = r; }
kernel void port_mma_pair(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    float r = 0.f;
    if ((sg & 2) == 0)
        { simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3; LD4(a, (sm + 256 * (sg & 7))) LD4(b, (sm + 2048 + 256 * (sg & 7))) simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8>(half(0.f)), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
          for (uint i = 0; i < n; ++i) { MMA4(a0, c0) MMA4(a1, c1) MMA4(a2, c2) MMA4(a3, c3) }
          threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f; ST4(c0) ST4(c1) ST4(c2) ST4(c3) r = acc; }
    else
        { uint w = d[t]; r = float(w & 1); }
    o[t] = r; }

// ---- per-opcode port costs of the dequant ops (2026-10-30 night): 8 independent chains x 4 steps = 32 ops per iteration, one op per step
// bfe: bitfield extract with a register offset (17165)
kernel void op_bfe(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1]; half hs = half(d[t+2] & 1) + half(0.75f);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = extract_bits(y0, (tt + 0) & 7u, 12u); y1 = extract_bits(y1, (tt + 1) & 7u, 12u); y2 = extract_bits(y2, (tt + 2) & 7u, 12u); y3 = extract_bits(y3, (tt + 3) & 7u, 12u); y4 = extract_bits(y4, (tt + 4) & 7u, 12u); y5 = extract_bits(y5, (tt + 5) & 7u, 12u); y6 = extract_bits(y6, (tt + 6) & 7u, 12u); y7 = extract_bits(y7, (tt + 7) & 7u, 12u); y0 = extract_bits(y0, (tt + 0) & 7u, 12u); y1 = extract_bits(y1, (tt + 1) & 7u, 12u); y2 = extract_bits(y2, (tt + 2) & 7u, 12u); y3 = extract_bits(y3, (tt + 3) & 7u, 12u); y4 = extract_bits(y4, (tt + 4) & 7u, 12u); y5 = extract_bits(y5, (tt + 5) & 7u, 12u); y6 = extract_bits(y6, (tt + 6) & 7u, 12u); y7 = extract_bits(y7, (tt + 7) & 7u, 12u); y0 = extract_bits(y0, (tt + 0) & 7u, 12u); y1 = extract_bits(y1, (tt + 1) & 7u, 12u); y2 = extract_bits(y2, (tt + 2) & 7u, 12u); y3 = extract_bits(y3, (tt + 3) & 7u, 12u); y4 = extract_bits(y4, (tt + 4) & 7u, 12u); y5 = extract_bits(y5, (tt + 5) & 7u, 12u); y6 = extract_bits(y6, (tt + 6) & 7u, 12u); y7 = extract_bits(y7, (tt + 7) & 7u, 12u); y0 = extract_bits(y0, (tt + 0) & 7u, 12u); y1 = extract_bits(y1, (tt + 1) & 7u, 12u); y2 = extract_bits(y2, (tt + 2) & 7u, 12u); y3 = extract_bits(y3, (tt + 3) & 7u, 12u); y4 = extract_bits(y4, (tt + 4) & 7u, 12u); y5 = extract_bits(y5, (tt + 5) & 7u, 12u); y6 = extract_bits(y6, (tt + 6) & 7u, 12u); y7 = extract_bits(y7, (tt + 7) & 7u, 12u); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// i2h: uint -> half convert (12107), bit-cast back
kernel void op_i2h(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1]; half hs = half(d[t+2] & 1) + half(0.75f);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = as_type<ushort>(half(y0)); y1 = as_type<ushort>(half(y1)); y2 = as_type<ushort>(half(y2)); y3 = as_type<ushort>(half(y3)); y4 = as_type<ushort>(half(y4)); y5 = as_type<ushort>(half(y5)); y6 = as_type<ushort>(half(y6)); y7 = as_type<ushort>(half(y7)); y0 = as_type<ushort>(half(y0)); y1 = as_type<ushort>(half(y1)); y2 = as_type<ushort>(half(y2)); y3 = as_type<ushort>(half(y3)); y4 = as_type<ushort>(half(y4)); y5 = as_type<ushort>(half(y5)); y6 = as_type<ushort>(half(y6)); y7 = as_type<ushort>(half(y7)); y0 = as_type<ushort>(half(y0)); y1 = as_type<ushort>(half(y1)); y2 = as_type<ushort>(half(y2)); y3 = as_type<ushort>(half(y3)); y4 = as_type<ushort>(half(y4)); y5 = as_type<ushort>(half(y5)); y6 = as_type<ushort>(half(y6)); y7 = as_type<ushort>(half(y7)); y0 = as_type<ushort>(half(y0)); y1 = as_type<ushort>(half(y1)); y2 = as_type<ushort>(half(y2)); y3 = as_type<ushort>(half(y3)); y4 = as_type<ushort>(half(y4)); y5 = as_type<ushort>(half(y5)); y6 = as_type<ushort>(half(y6)); y7 = as_type<ushort>(half(y7)); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// h2i: half -> uint convert (10226)
kernel void op_h2i(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1]; half hs = half(d[t+2] & 1) + half(0.75f);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = uint(as_type<half>(ushort(y0))); y1 = uint(as_type<half>(ushort(y1))); y2 = uint(as_type<half>(ushort(y2))); y3 = uint(as_type<half>(ushort(y3))); y4 = uint(as_type<half>(ushort(y4))); y5 = uint(as_type<half>(ushort(y5))); y6 = uint(as_type<half>(ushort(y6))); y7 = uint(as_type<half>(ushort(y7))); y0 = uint(as_type<half>(ushort(y0))); y1 = uint(as_type<half>(ushort(y1))); y2 = uint(as_type<half>(ushort(y2))); y3 = uint(as_type<half>(ushort(y3))); y4 = uint(as_type<half>(ushort(y4))); y5 = uint(as_type<half>(ushort(y5))); y6 = uint(as_type<half>(ushort(y6))); y7 = uint(as_type<half>(ushort(y7))); y0 = uint(as_type<half>(ushort(y0))); y1 = uint(as_type<half>(ushort(y1))); y2 = uint(as_type<half>(ushort(y2))); y3 = uint(as_type<half>(ushort(y3))); y4 = uint(as_type<half>(ushort(y4))); y5 = uint(as_type<half>(ushort(y5))); y6 = uint(as_type<half>(ushort(y6))); y7 = uint(as_type<half>(ushort(y7))); y0 = uint(as_type<half>(ushort(y0))); y1 = uint(as_type<half>(ushort(y1))); y2 = uint(as_type<half>(ushort(y2))); y3 = uint(as_type<half>(ushort(y3))); y4 = uint(as_type<half>(ushort(y4))); y5 = uint(as_type<half>(ushort(y5))); y6 = uint(as_type<half>(ushort(y6))); y7 = uint(as_type<half>(ushort(y7))); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// i2f: uint -> float convert
kernel void op_i2f(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1]; half hs = half(d[t+2] & 1) + half(0.75f);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = as_type<uint>(float(y0)); y1 = as_type<uint>(float(y1)); y2 = as_type<uint>(float(y2)); y3 = as_type<uint>(float(y3)); y4 = as_type<uint>(float(y4)); y5 = as_type<uint>(float(y5)); y6 = as_type<uint>(float(y6)); y7 = as_type<uint>(float(y7)); y0 = as_type<uint>(float(y0)); y1 = as_type<uint>(float(y1)); y2 = as_type<uint>(float(y2)); y3 = as_type<uint>(float(y3)); y4 = as_type<uint>(float(y4)); y5 = as_type<uint>(float(y5)); y6 = as_type<uint>(float(y6)); y7 = as_type<uint>(float(y7)); y0 = as_type<uint>(float(y0)); y1 = as_type<uint>(float(y1)); y2 = as_type<uint>(float(y2)); y3 = as_type<uint>(float(y3)); y4 = as_type<uint>(float(y4)); y5 = as_type<uint>(float(y5)); y6 = as_type<uint>(float(y6)); y7 = as_type<uint>(float(y7)); y0 = as_type<uint>(float(y0)); y1 = as_type<uint>(float(y1)); y2 = as_type<uint>(float(y2)); y3 = as_type<uint>(float(y3)); y4 = as_type<uint>(float(y4)); y5 = as_type<uint>(float(y5)); y6 = as_type<uint>(float(y6)); y7 = as_type<uint>(float(y7)); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// f2i: float -> uint convert + one f32 mul
kernel void op_f2i(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1]; half hs = half(d[t+2] & 1) + half(0.75f);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = uint(as_type<float>(y0) * 0.5f); y1 = uint(as_type<float>(y1) * 0.5f); y2 = uint(as_type<float>(y2) * 0.5f); y3 = uint(as_type<float>(y3) * 0.5f); y4 = uint(as_type<float>(y4) * 0.5f); y5 = uint(as_type<float>(y5) * 0.5f); y6 = uint(as_type<float>(y6) * 0.5f); y7 = uint(as_type<float>(y7) * 0.5f); y0 = uint(as_type<float>(y0) * 0.5f); y1 = uint(as_type<float>(y1) * 0.5f); y2 = uint(as_type<float>(y2) * 0.5f); y3 = uint(as_type<float>(y3) * 0.5f); y4 = uint(as_type<float>(y4) * 0.5f); y5 = uint(as_type<float>(y5) * 0.5f); y6 = uint(as_type<float>(y6) * 0.5f); y7 = uint(as_type<float>(y7) * 0.5f); y0 = uint(as_type<float>(y0) * 0.5f); y1 = uint(as_type<float>(y1) * 0.5f); y2 = uint(as_type<float>(y2) * 0.5f); y3 = uint(as_type<float>(y3) * 0.5f); y4 = uint(as_type<float>(y4) * 0.5f); y5 = uint(as_type<float>(y5) * 0.5f); y6 = uint(as_type<float>(y6) * 0.5f); y7 = uint(as_type<float>(y7) * 0.5f); y0 = uint(as_type<float>(y0) * 0.5f); y1 = uint(as_type<float>(y1) * 0.5f); y2 = uint(as_type<float>(y2) * 0.5f); y3 = uint(as_type<float>(y3) * 0.5f); y4 = uint(as_type<float>(y4) * 0.5f); y5 = uint(as_type<float>(y5) * 0.5f); y6 = uint(as_type<float>(y6) * 0.5f); y7 = uint(as_type<float>(y7) * 0.5f); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// hmul: f16 mul alone (884)
kernel void op_hmul(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1]; half hs = half(d[t+2] & 1) + half(0.75f);
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = as_type<ushort>(as_type<half>(ushort(y0)) * hs); y1 = as_type<ushort>(as_type<half>(ushort(y1)) * hs); y2 = as_type<ushort>(as_type<half>(ushort(y2)) * hs); y3 = as_type<ushort>(as_type<half>(ushort(y3)) * hs); y4 = as_type<ushort>(as_type<half>(ushort(y4)) * hs); y5 = as_type<ushort>(as_type<half>(ushort(y5)) * hs); y6 = as_type<ushort>(as_type<half>(ushort(y6)) * hs); y7 = as_type<ushort>(as_type<half>(ushort(y7)) * hs); y0 = as_type<ushort>(as_type<half>(ushort(y0)) * hs); y1 = as_type<ushort>(as_type<half>(ushort(y1)) * hs); y2 = as_type<ushort>(as_type<half>(ushort(y2)) * hs); y3 = as_type<ushort>(as_type<half>(ushort(y3)) * hs); y4 = as_type<ushort>(as_type<half>(ushort(y4)) * hs); y5 = as_type<ushort>(as_type<half>(ushort(y5)) * hs); y6 = as_type<ushort>(as_type<half>(ushort(y6)) * hs); y7 = as_type<ushort>(as_type<half>(ushort(y7)) * hs); y0 = as_type<ushort>(as_type<half>(ushort(y0)) * hs); y1 = as_type<ushort>(as_type<half>(ushort(y1)) * hs); y2 = as_type<ushort>(as_type<half>(ushort(y2)) * hs); y3 = as_type<ushort>(as_type<half>(ushort(y3)) * hs); y4 = as_type<ushort>(as_type<half>(ushort(y4)) * hs); y5 = as_type<ushort>(as_type<half>(ushort(y5)) * hs); y6 = as_type<ushort>(as_type<half>(ushort(y6)) * hs); y7 = as_type<ushort>(as_type<half>(ushort(y7)) * hs); y0 = as_type<ushort>(as_type<half>(ushort(y0)) * hs); y1 = as_type<ushort>(as_type<half>(ushort(y1)) * hs); y2 = as_type<ushort>(as_type<half>(ushort(y2)) * hs); y3 = as_type<ushort>(as_type<half>(ushort(y3)) * hs); y4 = as_type<ushort>(as_type<half>(ushort(y4)) * hs); y5 = as_type<ushort>(as_type<half>(ushort(y5)) * hs); y6 = as_type<ushort>(as_type<half>(ushort(y6)) * hs); y7 = as_type<ushort>(as_type<half>(ushort(y7)) * hs); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// ---- per-opcode port costs, integer ops and f2h (2026-10-30 night): 8 chains x 4 steps, one op per step; the per-step register operand
// (s#/m#/a#) is rotated by one int op per step so no two steps fold
// shr: shift right by a register amount (442)
kernel void op_shr(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint s0 = d[t+2] & 3, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3, s4 = s0 ^ 1, s5 = s0 ^ 2, s6 = s0 ^ 3, s7 = (s0 + 5) & 3; uint m0 = d[t+2] | 0xF0F0u, m1 = m0 ^ 0x1u, m2 = m0 ^ 0x2u, m3 = m0 ^ 0x4u, m4 = m0 ^ 0x8u, m5 = m0 ^ 0x10u, m6 = m0 ^ 0x20u, m7 = m0 ^ 0x40u;
    uint a0 = d[t+2], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; (void) s0; (void) m0; (void) a0;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = y0 >> s0; y1 = y1 >> s1; y2 = y2 >> s2; y3 = y3 >> s3; y4 = y4 >> s4; y5 = y5 >> s5; y6 = y6 >> s6; y7 = y7 >> s7; s0 += 1u; s1 += 1u; s2 += 1u; s3 += 1u; s4 += 1u; s5 += 1u; s6 += 1u; s7 += 1u; y0 = y0 >> s0; y1 = y1 >> s1; y2 = y2 >> s2; y3 = y3 >> s3; y4 = y4 >> s4; y5 = y5 >> s5; y6 = y6 >> s6; y7 = y7 >> s7; s0 += 1u; s1 += 1u; s2 += 1u; s3 += 1u; s4 += 1u; s5 += 1u; s6 += 1u; s7 += 1u; y0 = y0 >> s0; y1 = y1 >> s1; y2 = y2 >> s2; y3 = y3 >> s3; y4 = y4 >> s4; y5 = y5 >> s5; y6 = y6 >> s6; y7 = y7 >> s7; s0 += 1u; s1 += 1u; s2 += 1u; s3 += 1u; s4 += 1u; s5 += 1u; s6 += 1u; s7 += 1u; y0 = y0 >> s0; y1 = y1 >> s1; y2 = y2 >> s2; y3 = y3 >> s3; y4 = y4 >> s4; y5 = y5 >> s5; y6 = y6 >> s6; y7 = y7 >> s7; s0 += 1u; s1 += 1u; s2 += 1u; s3 += 1u; s4 += 1u; s5 += 1u; s6 += 1u; s7 += 1u; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// and: and with a register mask (443/444); masks rotate so nothing folds
kernel void op_and(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint s0 = d[t+2] & 3, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3, s4 = s0 ^ 1, s5 = s0 ^ 2, s6 = s0 ^ 3, s7 = (s0 + 5) & 3; uint m0 = d[t+2] | 0xF0F0u, m1 = m0 ^ 0x1u, m2 = m0 ^ 0x2u, m3 = m0 ^ 0x4u, m4 = m0 ^ 0x8u, m5 = m0 ^ 0x10u, m6 = m0 ^ 0x20u, m7 = m0 ^ 0x40u;
    uint a0 = d[t+2], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; (void) s0; (void) m0; (void) a0;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = y0 & m0; y1 = y1 & m1; y2 = y2 & m2; y3 = y3 & m3; y4 = y4 & m4; y5 = y5 & m5; y6 = y6 & m6; y7 = y7 & m7; m0 = m0 << 1 | 1u; m1 = m1 << 1 | 1u; m2 = m2 << 1 | 1u; m3 = m3 << 1 | 1u; m4 = m4 << 1 | 1u; m5 = m5 << 1 | 1u; m6 = m6 << 1 | 1u; m7 = m7 << 1 | 1u; y0 = y0 & m0; y1 = y1 & m1; y2 = y2 & m2; y3 = y3 & m3; y4 = y4 & m4; y5 = y5 & m5; y6 = y6 & m6; y7 = y7 & m7; m0 = m0 << 1 | 1u; m1 = m1 << 1 | 1u; m2 = m2 << 1 | 1u; m3 = m3 << 1 | 1u; m4 = m4 << 1 | 1u; m5 = m5 << 1 | 1u; m6 = m6 << 1 | 1u; m7 = m7 << 1 | 1u; y0 = y0 & m0; y1 = y1 & m1; y2 = y2 & m2; y3 = y3 & m3; y4 = y4 & m4; y5 = y5 & m5; y6 = y6 & m6; y7 = y7 & m7; m0 = m0 << 1 | 1u; m1 = m1 << 1 | 1u; m2 = m2 << 1 | 1u; m3 = m3 << 1 | 1u; m4 = m4 << 1 | 1u; m5 = m5 << 1 | 1u; m6 = m6 << 1 | 1u; m7 = m7 << 1 | 1u; y0 = y0 & m0; y1 = y1 & m1; y2 = y2 & m2; y3 = y3 & m3; y4 = y4 & m4; y5 = y5 & m5; y6 = y6 & m6; y7 = y7 & m7; m0 = m0 << 1 | 1u; m1 = m1 << 1 | 1u; m2 = m2 << 1 | 1u; m3 = m3 << 1 | 1u; m4 = m4 << 1 | 1u; m5 = m5 << 1 | 1u; m6 = m6 << 1 | 1u; m7 = m7 << 1 | 1u; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// iadd: int add with a register addend; addends rotate
kernel void op_iadd(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint s0 = d[t+2] & 3, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3, s4 = s0 ^ 1, s5 = s0 ^ 2, s6 = s0 ^ 3, s7 = (s0 + 5) & 3; uint m0 = d[t+2] | 0xF0F0u, m1 = m0 ^ 0x1u, m2 = m0 ^ 0x2u, m3 = m0 ^ 0x4u, m4 = m0 ^ 0x8u, m5 = m0 ^ 0x10u, m6 = m0 ^ 0x20u, m7 = m0 ^ 0x40u;
    uint a0 = d[t+2], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; (void) s0; (void) m0; (void) a0;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = y0 + a0; y1 = y1 + a1; y2 = y2 + a2; y3 = y3 + a3; y4 = y4 + a4; y5 = y5 + a5; y6 = y6 + a6; y7 = y7 + a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; y0 = y0 + a0; y1 = y1 + a1; y2 = y2 + a2; y3 = y3 + a3; y4 = y4 + a4; y5 = y5 + a5; y6 = y6 + a6; y7 = y7 + a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; y0 = y0 + a0; y1 = y1 + a1; y2 = y2 + a2; y3 = y3 + a3; y4 = y4 + a4; y5 = y5 + a5; y6 = y6 + a6; y7 = y7 + a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; y0 = y0 + a0; y1 = y1 + a1; y2 = y2 + a2; y3 = y3 + a3; y4 = y4 + a4; y5 = y5 + a5; y6 = y6 + a6; y7 = y7 + a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// xor: xor with a register operand; operands rotate
kernel void op_xor(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint s0 = d[t+2] & 3, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3, s4 = s0 ^ 1, s5 = s0 ^ 2, s6 = s0 ^ 3, s7 = (s0 + 5) & 3; uint m0 = d[t+2] | 0xF0F0u, m1 = m0 ^ 0x1u, m2 = m0 ^ 0x2u, m3 = m0 ^ 0x4u, m4 = m0 ^ 0x8u, m5 = m0 ^ 0x10u, m6 = m0 ^ 0x20u, m7 = m0 ^ 0x40u;
    uint a0 = d[t+2], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; (void) s0; (void) m0; (void) a0;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = y0 ^ a0; y1 = y1 ^ a1; y2 = y2 ^ a2; y3 = y3 ^ a3; y4 = y4 ^ a4; y5 = y5 ^ a5; y6 = y6 ^ a6; y7 = y7 ^ a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; y0 = y0 ^ a0; y1 = y1 ^ a1; y2 = y2 ^ a2; y3 = y3 ^ a3; y4 = y4 ^ a4; y5 = y5 ^ a5; y6 = y6 ^ a6; y7 = y7 ^ a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; y0 = y0 ^ a0; y1 = y1 ^ a1; y2 = y2 ^ a2; y3 = y3 ^ a3; y4 = y4 ^ a4; y5 = y5 ^ a5; y6 = y6 ^ a6; y7 = y7 ^ a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; y0 = y0 ^ a0; y1 = y1 ^ a1; y2 = y2 ^ a2; y3 = y3 ^ a3; y4 = y4 ^ a4; y5 = y5 ^ a5; y6 = y6 ^ a6; y7 = y7 ^ a7; a0 ^= tt; a1 ^= tt; a2 ^= tt; a3 ^= tt; a4 ^= tt; a5 ^= tt; a6 ^= tt; a7 ^= tt; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// f2h: float -> half convert (3329?), bit-cast back
kernel void op_f2h(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint s0 = d[t+2] & 3, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3, s4 = s0 ^ 1, s5 = s0 ^ 2, s6 = s0 ^ 3, s7 = (s0 + 5) & 3; uint m0 = d[t+2] | 0xF0F0u, m1 = m0 ^ 0x1u, m2 = m0 ^ 0x2u, m3 = m0 ^ 0x4u, m4 = m0 ^ 0x8u, m5 = m0 ^ 0x10u, m6 = m0 ^ 0x20u, m7 = m0 ^ 0x40u;
    uint a0 = d[t+2], a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; (void) s0; (void) m0; (void) a0;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; (void) tt; y0 = as_type<ushort>(half(as_type<float>(y0))); y1 = as_type<ushort>(half(as_type<float>(y1))); y2 = as_type<ushort>(half(as_type<float>(y2))); y3 = as_type<ushort>(half(as_type<float>(y3))); y4 = as_type<ushort>(half(as_type<float>(y4))); y5 = as_type<ushort>(half(as_type<float>(y5))); y6 = as_type<ushort>(half(as_type<float>(y6))); y7 = as_type<ushort>(half(as_type<float>(y7))); y0 = as_type<ushort>(half(as_type<float>(y0))); y1 = as_type<ushort>(half(as_type<float>(y1))); y2 = as_type<ushort>(half(as_type<float>(y2))); y3 = as_type<ushort>(half(as_type<float>(y3))); y4 = as_type<ushort>(half(as_type<float>(y4))); y5 = as_type<ushort>(half(as_type<float>(y5))); y6 = as_type<ushort>(half(as_type<float>(y6))); y7 = as_type<ushort>(half(as_type<float>(y7))); y0 = as_type<ushort>(half(as_type<float>(y0))); y1 = as_type<ushort>(half(as_type<float>(y1))); y2 = as_type<ushort>(half(as_type<float>(y2))); y3 = as_type<ushort>(half(as_type<float>(y3))); y4 = as_type<ushort>(half(as_type<float>(y4))); y5 = as_type<ushort>(half(as_type<float>(y5))); y6 = as_type<ushort>(half(as_type<float>(y6))); y7 = as_type<ushort>(half(as_type<float>(y7))); y0 = as_type<ushort>(half(as_type<float>(y0))); y1 = as_type<ushort>(half(as_type<float>(y1))); y2 = as_type<ushort>(half(as_type<float>(y2))); y3 = as_type<ushort>(half(as_type<float>(y3))); y4 = as_type<ushort>(half(as_type<float>(y4))); y5 = as_type<ushort>(half(as_type<float>(y5))); y6 = as_type<ushort>(half(as_type<float>(y6))); y7 = as_type<ushort>(half(as_type<float>(y7))); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// ---- more single-opcode probes (2026-10-30 night): the q3_K select (12288?) and the iq4_xs lookup-table gather (device loads, 16-byte table)
// sel: compare + select (+ one add/sub each)
kernel void op_sel(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint a0 = d[t+2] | 1u, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; y0 = (y0 > tt) ? (y0 - tt) : (y0 + a0); y1 = (y1 > tt) ? (y1 - tt) : (y1 + a1); y2 = (y2 > tt) ? (y2 - tt) : (y2 + a2); y3 = (y3 > tt) ? (y3 - tt) : (y3 + a3); y4 = (y4 > tt) ? (y4 - tt) : (y4 + a4); y5 = (y5 > tt) ? (y5 - tt) : (y5 + a5); y6 = (y6 > tt) ? (y6 - tt) : (y6 + a6); y7 = (y7 > tt) ? (y7 - tt) : (y7 + a7); y0 = (y0 > tt) ? (y0 - tt) : (y0 + a0); y1 = (y1 > tt) ? (y1 - tt) : (y1 + a1); y2 = (y2 > tt) ? (y2 - tt) : (y2 + a2); y3 = (y3 > tt) ? (y3 - tt) : (y3 + a3); y4 = (y4 > tt) ? (y4 - tt) : (y4 + a4); y5 = (y5 > tt) ? (y5 - tt) : (y5 + a5); y6 = (y6 > tt) ? (y6 - tt) : (y6 + a6); y7 = (y7 > tt) ? (y7 - tt) : (y7 + a7); y0 = (y0 > tt) ? (y0 - tt) : (y0 + a0); y1 = (y1 > tt) ? (y1 - tt) : (y1 + a1); y2 = (y2 > tt) ? (y2 - tt) : (y2 + a2); y3 = (y3 > tt) ? (y3 - tt) : (y3 + a3); y4 = (y4 > tt) ? (y4 - tt) : (y4 + a4); y5 = (y5 > tt) ? (y5 - tt) : (y5 + a5); y6 = (y6 > tt) ? (y6 - tt) : (y6 + a6); y7 = (y7 > tt) ? (y7 - tt) : (y7 + a7); y0 = (y0 > tt) ? (y0 - tt) : (y0 + a0); y1 = (y1 > tt) ? (y1 - tt) : (y1 + a1); y2 = (y2 > tt) ? (y2 - tt) : (y2 + a2); y3 = (y3 > tt) ? (y3 - tt) : (y3 + a3); y4 = (y4 > tt) ? (y4 - tt) : (y4 + a4); y5 = (y5 > tt) ? (y5 - tt) : (y5 + a5); y6 = (y6 > tt) ? (y6 - tt) : (y6 + a6); y7 = (y7 > tt) ? (y7 - tt) : (y7 + a7); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// gather: 1-byte lookup in a 16-entry table in device memory (iq4_nl/iq4_xs kvalues), per lane a different index
kernel void op_gather(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    device const uchar * lut = (device const uchar *) d; uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u;
    for (uint i = 0; i < n; ++i) { y0 = lut[(y0 >> 2) & 15u] + y0; y1 = lut[(y1 >> 2) & 15u] + y1; y2 = lut[(y2 >> 2) & 15u] + y2; y3 = lut[(y3 >> 2) & 15u] + y3; y4 = lut[(y4 >> 2) & 15u] + y4; y5 = lut[(y5 >> 2) & 15u] + y5; y6 = lut[(y6 >> 2) & 15u] + y6; y7 = lut[(y7 >> 2) & 15u] + y7; y0 = lut[(y0 >> 2) & 15u] + y0; y1 = lut[(y1 >> 2) & 15u] + y1; y2 = lut[(y2 >> 2) & 15u] + y2; y3 = lut[(y3 >> 2) & 15u] + y3; y4 = lut[(y4 >> 2) & 15u] + y4; y5 = lut[(y5 >> 2) & 15u] + y5; y6 = lut[(y6 >> 2) & 15u] + y6; y7 = lut[(y7 >> 2) & 15u] + y7; y0 = lut[(y0 >> 2) & 15u] + y0; y1 = lut[(y1 >> 2) & 15u] + y1; y2 = lut[(y2 >> 2) & 15u] + y2; y3 = lut[(y3 >> 2) & 15u] + y3; y4 = lut[(y4 >> 2) & 15u] + y4; y5 = lut[(y5 >> 2) & 15u] + y5; y6 = lut[(y6 >> 2) & 15u] + y6; y7 = lut[(y7 >> 2) & 15u] + y7; y0 = lut[(y0 >> 2) & 15u] + y0; y1 = lut[(y1 >> 2) & 15u] + y1; y2 = lut[(y2 >> 2) & 15u] + y2; y3 = lut[(y3 >> 2) & 15u] + y3; y4 = lut[(y4 >> 2) & 15u] + y4; y5 = lut[(y5 >> 2) & 15u] + y5; y6 = lut[(y6 >> 2) & 15u] + y6; y7 = lut[(y7 >> 2) & 15u] + y7; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// gather from a constant-address-space table (the kernels declare kvalues as constant)
kernel void op_gatherc(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    constant uchar * clut = (constant uchar *) &nbytes; uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u;
    for (uint i = 0; i < n; ++i) { y0 = clut[(y0 >> 2) & 15u] + y0; y1 = clut[(y1 >> 2) & 15u] + y1; y2 = clut[(y2 >> 2) & 15u] + y2; y3 = clut[(y3 >> 2) & 15u] + y3; y4 = clut[(y4 >> 2) & 15u] + y4; y5 = clut[(y5 >> 2) & 15u] + y5; y6 = clut[(y6 >> 2) & 15u] + y6; y7 = clut[(y7 >> 2) & 15u] + y7; y0 = clut[(y0 >> 2) & 15u] + y0; y1 = clut[(y1 >> 2) & 15u] + y1; y2 = clut[(y2 >> 2) & 15u] + y2; y3 = clut[(y3 >> 2) & 15u] + y3; y4 = clut[(y4 >> 2) & 15u] + y4; y5 = clut[(y5 >> 2) & 15u] + y5; y6 = clut[(y6 >> 2) & 15u] + y6; y7 = clut[(y7 >> 2) & 15u] + y7; y0 = clut[(y0 >> 2) & 15u] + y0; y1 = clut[(y1 >> 2) & 15u] + y1; y2 = clut[(y2 >> 2) & 15u] + y2; y3 = clut[(y3 >> 2) & 15u] + y3; y4 = clut[(y4 >> 2) & 15u] + y4; y5 = clut[(y5 >> 2) & 15u] + y5; y6 = clut[(y6 >> 2) & 15u] + y6; y7 = clut[(y7 >> 2) & 15u] + y7; y0 = clut[(y0 >> 2) & 15u] + y0; y1 = clut[(y1 >> 2) & 15u] + y1; y2 = clut[(y2 >> 2) & 15u] + y2; y3 = clut[(y3 >> 2) & 15u] + y3; y4 = clut[(y4 >> 2) & 15u] + y4; y5 = clut[(y5 >> 2) & 15u] + y5; y6 = clut[(y6 >> 2) & 15u] + y6; y7 = clut[(y7 >> 2) & 15u] + y7; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// shl: shift left by an immediate (17168 in the tiles), each step followed by an add with a rotating register so steps do not fold
kernel void op_shl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint a0 = d[t+2] | 1u, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; y0 = (y0 << 3) + a0; a0 ^= tt; y1 = (y1 << 3) + a1; a1 ^= tt; y2 = (y2 << 3) + a2; a2 ^= tt; y3 = (y3 << 3) + a3; a3 ^= tt; y4 = (y4 << 3) + a4; a4 ^= tt; y5 = (y5 << 3) + a5; a5 ^= tt; y6 = (y6 << 3) + a6; a6 ^= tt; y7 = (y7 << 3) + a7; a7 ^= tt; y0 = (y0 << 3) + a0; a0 ^= tt; y1 = (y1 << 3) + a1; a1 ^= tt; y2 = (y2 << 3) + a2; a2 ^= tt; y3 = (y3 << 3) + a3; a3 ^= tt; y4 = (y4 << 3) + a4; a4 ^= tt; y5 = (y5 << 3) + a5; a5 ^= tt; y6 = (y6 << 3) + a6; a6 ^= tt; y7 = (y7 << 3) + a7; a7 ^= tt; y0 = (y0 << 3) + a0; a0 ^= tt; y1 = (y1 << 3) + a1; a1 ^= tt; y2 = (y2 << 3) + a2; a2 ^= tt; y3 = (y3 << 3) + a3; a3 ^= tt; y4 = (y4 << 3) + a4; a4 ^= tt; y5 = (y5 << 3) + a5; a5 ^= tt; y6 = (y6 << 3) + a6; a6 ^= tt; y7 = (y7 << 3) + a7; a7 ^= tt; y0 = (y0 << 3) + a0; a0 ^= tt; y1 = (y1 << 3) + a1; a1 ^= tt; y2 = (y2 << 3) + a2; a2 ^= tt; y3 = (y3 << 3) + a3; a3 ^= tt; y4 = (y4 << 3) + a4; a4 ^= tt; y5 = (y5 << 3) + a5; a5 ^= tt; y6 = (y6 << 3) + a6; a6 ^= tt; y7 = (y7 << 3) + a7; a7 ^= tt; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// ---- encoding-size probes (2026-10-31): the same 64 f32 FMAs per iteration with operands that force a longer instruction encoding
// (uniform-register operands from the constant buffer); if the port is fetch-bound at ~6-8 B/clock, these run slower than the 6-byte register form
kernel void pure_f32u(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    constant float * cp = (constant float *) &nbytes;
    float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f;
    float a = 1.0f + cp[0] * 1e-30f, b = cp[1] * 1e-30f, a2 = 1.0f + cp[2] * 1e-30f, b2 = cp[3] * 1e-30f;
#define U4 x0 = fma(x0, a, b); x1 = fma(x1, a2, b2); x2 = fma(x2, a, b2); x3 = fma(x3, a2, b);
#define U4B x4 = fma(x4, a, b); x5 = fma(x5, a2, b2); x6 = fma(x6, a, b2); x7 = fma(x7, a2, b);
    for (uint i = 0; i < n; ++i) { U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
// the register form with four distinct (a, b) pairs, same structure, for a like-for-like control
kernel void pure_f32r(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, x4 = x0 + 4e-30f, x5 = x0 + 5e-30f, x6 = x0 + 6e-30f, x7 = x0 + 7e-30f;
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f, a2 = 1.0f + as_type<float>(d[t+3]) * 1e-30f, b2 = as_type<float>(d[t+4]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B U4 U4B }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }

// ---- two more tile opcodes (2026-10-31): 3328 (f32 multiply with a half-typed operand, 32 per k-step in q3_K/iq4_xs) and 17168 (shift-left-and-mask, 33 in q3_K)
kernel void op_fmulh(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 1.0f, x1 = x0 + 0.1f, x2 = x0 + 0.2f, x3 = x0 + 0.3f, x4 = x0 + 0.4f, x5 = x0 + 0.5f, x6 = x0 + 0.6f, x7 = x0 + 0.7f;
    half h0 = half(d[t+1] & 7) * half(0.125f) + half(1.0f), h1 = h0 + half(0.01f), h2 = h0 + half(0.02f), h3 = h0 + half(0.03f), h4 = h0 + half(0.04f), h5 = h0 + half(0.05f), h6 = h0 + half(0.06f), h7 = h0 + half(0.07f), hd = half(d[t+2] & 1) * half(1e-3f);
    for (uint i = 0; i < n; ++i) { x0 = x0 * float(h0); h0 = h0 + hd; x1 = x1 * float(h1); h1 = h1 + hd; x2 = x2 * float(h2); h2 = h2 + hd; x3 = x3 * float(h3); h3 = h3 + hd; x4 = x4 * float(h4); h4 = h4 + hd; x5 = x5 * float(h5); h5 = h5 + hd; x6 = x6 * float(h6); h6 = h6 + hd; x7 = x7 * float(h7); h7 = h7 + hd; x0 = x0 * float(h0); h0 = h0 + hd; x1 = x1 * float(h1); h1 = h1 + hd; x2 = x2 * float(h2); h2 = h2 + hd; x3 = x3 * float(h3); h3 = h3 + hd; x4 = x4 * float(h4); h4 = h4 + hd; x5 = x5 * float(h5); h5 = h5 + hd; x6 = x6 * float(h6); h6 = h6 + hd; x7 = x7 * float(h7); h7 = h7 + hd; x0 = x0 * float(h0); h0 = h0 + hd; x1 = x1 * float(h1); h1 = h1 + hd; x2 = x2 * float(h2); h2 = h2 + hd; x3 = x3 * float(h3); h3 = h3 + hd; x4 = x4 * float(h4); h4 = h4 + hd; x5 = x5 * float(h5); h5 = h5 + hd; x6 = x6 * float(h6); h6 = h6 + hd; x7 = x7 * float(h7); h7 = h7 + hd; x0 = x0 * float(h0); h0 = h0 + hd; x1 = x1 * float(h1); h1 = h1 + hd; x2 = x2 * float(h2); h2 = h2 + hd; x3 = x3 * float(h3); h3 = h3 + hd; x4 = x4 * float(h4); h4 = h4 + hd; x5 = x5 * float(h5); h5 = h5 + hd; x6 = x6 * float(h6); h6 = h6 + hd; x7 = x7 * float(h7); h7 = h7 + hd; }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7; }
kernel void op_shlmask(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint a0 = d[t+2] | 1u, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; y0 = ((y0 << 1) & 3u) + a0; a0 ^= tt; y1 = ((y1 << 1) & 3u) + a1; a1 ^= tt; y2 = ((y2 << 1) & 3u) + a2; a2 ^= tt; y3 = ((y3 << 1) & 3u) + a3; a3 ^= tt; y4 = ((y4 << 1) & 3u) + a4; a4 ^= tt; y5 = ((y5 << 1) & 3u) + a5; a5 ^= tt; y6 = ((y6 << 1) & 3u) + a6; a6 ^= tt; y7 = ((y7 << 1) & 3u) + a7; a7 ^= tt; y0 = ((y0 << 1) & 3u) + a0; a0 ^= tt; y1 = ((y1 << 1) & 3u) + a1; a1 ^= tt; y2 = ((y2 << 1) & 3u) + a2; a2 ^= tt; y3 = ((y3 << 1) & 3u) + a3; a3 ^= tt; y4 = ((y4 << 1) & 3u) + a4; a4 ^= tt; y5 = ((y5 << 1) & 3u) + a5; a5 ^= tt; y6 = ((y6 << 1) & 3u) + a6; a6 ^= tt; y7 = ((y7 << 1) & 3u) + a7; a7 ^= tt; y0 = ((y0 << 1) & 3u) + a0; a0 ^= tt; y1 = ((y1 << 1) & 3u) + a1; a1 ^= tt; y2 = ((y2 << 1) & 3u) + a2; a2 ^= tt; y3 = ((y3 << 1) & 3u) + a3; a3 ^= tt; y4 = ((y4 << 1) & 3u) + a4; a4 ^= tt; y5 = ((y5 << 1) & 3u) + a5; a5 ^= tt; y6 = ((y6 << 1) & 3u) + a6; a6 ^= tt; y7 = ((y7 << 1) & 3u) + a7; a7 ^= tt; y0 = ((y0 << 1) & 3u) + a0; a0 ^= tt; y1 = ((y1 << 1) & 3u) + a1; a1 ^= tt; y2 = ((y2 << 1) & 3u) + a2; a2 ^= tt; y3 = ((y3 << 1) & 3u) + a3; a3 ^= tt; y4 = ((y4 << 1) & 3u) + a4; a4 ^= tt; y5 = ((y5 << 1) & 3u) + a5; a5 ^= tt; y6 = ((y6 << 1) & 3u) + a6; a6 ^= tt; y7 = ((y7 << 1) & 3u) + a7; a7 ^= tt; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// ---- fetch/encoding probes (2026-10-31): many independent FMA chains so the operands sit in high registers (long encodings); same pipe, same op
kernel void pure_f32x24(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23; }
kernel void pure_f32x48(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47; }
kernel void pure_f32x96(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f, x48 = as_type<float>(d[t]) * 1e-30f + 48e-30f, x49 = as_type<float>(d[t]) * 1e-30f + 49e-30f, x50 = as_type<float>(d[t]) * 1e-30f + 50e-30f, x51 = as_type<float>(d[t]) * 1e-30f + 51e-30f, x52 = as_type<float>(d[t]) * 1e-30f + 52e-30f, x53 = as_type<float>(d[t]) * 1e-30f + 53e-30f, x54 = as_type<float>(d[t]) * 1e-30f + 54e-30f, x55 = as_type<float>(d[t]) * 1e-30f + 55e-30f, x56 = as_type<float>(d[t]) * 1e-30f + 56e-30f, x57 = as_type<float>(d[t]) * 1e-30f + 57e-30f, x58 = as_type<float>(d[t]) * 1e-30f + 58e-30f, x59 = as_type<float>(d[t]) * 1e-30f + 59e-30f, x60 = as_type<float>(d[t]) * 1e-30f + 60e-30f, x61 = as_type<float>(d[t]) * 1e-30f + 61e-30f, x62 = as_type<float>(d[t]) * 1e-30f + 62e-30f, x63 = as_type<float>(d[t]) * 1e-30f + 63e-30f, x64 = as_type<float>(d[t]) * 1e-30f + 64e-30f, x65 = as_type<float>(d[t]) * 1e-30f + 65e-30f, x66 = as_type<float>(d[t]) * 1e-30f + 66e-30f, x67 = as_type<float>(d[t]) * 1e-30f + 67e-30f, x68 = as_type<float>(d[t]) * 1e-30f + 68e-30f, x69 = as_type<float>(d[t]) * 1e-30f + 69e-30f, x70 = as_type<float>(d[t]) * 1e-30f + 70e-30f, x71 = as_type<float>(d[t]) * 1e-30f + 71e-30f, x72 = as_type<float>(d[t]) * 1e-30f + 72e-30f, x73 = as_type<float>(d[t]) * 1e-30f + 73e-30f, x74 = as_type<float>(d[t]) * 1e-30f + 74e-30f, x75 = as_type<float>(d[t]) * 1e-30f + 75e-30f, x76 = as_type<float>(d[t]) * 1e-30f + 76e-30f, x77 = as_type<float>(d[t]) * 1e-30f + 77e-30f, x78 = as_type<float>(d[t]) * 1e-30f + 78e-30f, x79 = as_type<float>(d[t]) * 1e-30f + 79e-30f, x80 = as_type<float>(d[t]) * 1e-30f + 80e-30f, x81 = as_type<float>(d[t]) * 1e-30f + 81e-30f, x82 = as_type<float>(d[t]) * 1e-30f + 82e-30f, x83 = as_type<float>(d[t]) * 1e-30f + 83e-30f, x84 = as_type<float>(d[t]) * 1e-30f + 84e-30f, x85 = as_type<float>(d[t]) * 1e-30f + 85e-30f, x86 = as_type<float>(d[t]) * 1e-30f + 86e-30f, x87 = as_type<float>(d[t]) * 1e-30f + 87e-30f, x88 = as_type<float>(d[t]) * 1e-30f + 88e-30f, x89 = as_type<float>(d[t]) * 1e-30f + 89e-30f, x90 = as_type<float>(d[t]) * 1e-30f + 90e-30f, x91 = as_type<float>(d[t]) * 1e-30f + 91e-30f, x92 = as_type<float>(d[t]) * 1e-30f + 92e-30f, x93 = as_type<float>(d[t]) * 1e-30f + 93e-30f, x94 = as_type<float>(d[t]) * 1e-30f + 94e-30f, x95 = as_type<float>(d[t]) * 1e-30f + 95e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); x48 = fma(x48, a, b); x49 = fma(x49, a, b); x50 = fma(x50, a, b); x51 = fma(x51, a, b); x52 = fma(x52, a, b); x53 = fma(x53, a, b); x54 = fma(x54, a, b); x55 = fma(x55, a, b); x56 = fma(x56, a, b); x57 = fma(x57, a, b); x58 = fma(x58, a, b); x59 = fma(x59, a, b); x60 = fma(x60, a, b); x61 = fma(x61, a, b); x62 = fma(x62, a, b); x63 = fma(x63, a, b); x64 = fma(x64, a, b); x65 = fma(x65, a, b); x66 = fma(x66, a, b); x67 = fma(x67, a, b); x68 = fma(x68, a, b); x69 = fma(x69, a, b); x70 = fma(x70, a, b); x71 = fma(x71, a, b); x72 = fma(x72, a, b); x73 = fma(x73, a, b); x74 = fma(x74, a, b); x75 = fma(x75, a, b); x76 = fma(x76, a, b); x77 = fma(x77, a, b); x78 = fma(x78, a, b); x79 = fma(x79, a, b); x80 = fma(x80, a, b); x81 = fma(x81, a, b); x82 = fma(x82, a, b); x83 = fma(x83, a, b); x84 = fma(x84, a, b); x85 = fma(x85, a, b); x86 = fma(x86, a, b); x87 = fma(x87, a, b); x88 = fma(x88, a, b); x89 = fma(x89, a, b); x90 = fma(x90, a, b); x91 = fma(x91, a, b); x92 = fma(x92, a, b); x93 = fma(x93, a, b); x94 = fma(x94, a, b); x95 = fma(x95, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50 + x51 + x52 + x53 + x54 + x55 + x56 + x57 + x58 + x59 + x60 + x61 + x62 + x63 + x64 + x65 + x66 + x67 + x68 + x69 + x70 + x71 + x72 + x73 + x74 + x75 + x76 + x77 + x78 + x79 + x80 + x81 + x82 + x83 + x84 + x85 + x86 + x87 + x88 + x89 + x90 + x91 + x92 + x93 + x94 + x95; }

// register-count sweep: K independent FMA chains = K live floats per lane
kernel void pure_f32x32(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31; }
kernel void pure_f32x40(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39; }
kernel void pure_f32x56(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f, x48 = as_type<float>(d[t]) * 1e-30f + 48e-30f, x49 = as_type<float>(d[t]) * 1e-30f + 49e-30f, x50 = as_type<float>(d[t]) * 1e-30f + 50e-30f, x51 = as_type<float>(d[t]) * 1e-30f + 51e-30f, x52 = as_type<float>(d[t]) * 1e-30f + 52e-30f, x53 = as_type<float>(d[t]) * 1e-30f + 53e-30f, x54 = as_type<float>(d[t]) * 1e-30f + 54e-30f, x55 = as_type<float>(d[t]) * 1e-30f + 55e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); x48 = fma(x48, a, b); x49 = fma(x49, a, b); x50 = fma(x50, a, b); x51 = fma(x51, a, b); x52 = fma(x52, a, b); x53 = fma(x53, a, b); x54 = fma(x54, a, b); x55 = fma(x55, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50 + x51 + x52 + x53 + x54 + x55; }
kernel void pure_f32x64(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f, x48 = as_type<float>(d[t]) * 1e-30f + 48e-30f, x49 = as_type<float>(d[t]) * 1e-30f + 49e-30f, x50 = as_type<float>(d[t]) * 1e-30f + 50e-30f, x51 = as_type<float>(d[t]) * 1e-30f + 51e-30f, x52 = as_type<float>(d[t]) * 1e-30f + 52e-30f, x53 = as_type<float>(d[t]) * 1e-30f + 53e-30f, x54 = as_type<float>(d[t]) * 1e-30f + 54e-30f, x55 = as_type<float>(d[t]) * 1e-30f + 55e-30f, x56 = as_type<float>(d[t]) * 1e-30f + 56e-30f, x57 = as_type<float>(d[t]) * 1e-30f + 57e-30f, x58 = as_type<float>(d[t]) * 1e-30f + 58e-30f, x59 = as_type<float>(d[t]) * 1e-30f + 59e-30f, x60 = as_type<float>(d[t]) * 1e-30f + 60e-30f, x61 = as_type<float>(d[t]) * 1e-30f + 61e-30f, x62 = as_type<float>(d[t]) * 1e-30f + 62e-30f, x63 = as_type<float>(d[t]) * 1e-30f + 63e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); x48 = fma(x48, a, b); x49 = fma(x49, a, b); x50 = fma(x50, a, b); x51 = fma(x51, a, b); x52 = fma(x52, a, b); x53 = fma(x53, a, b); x54 = fma(x54, a, b); x55 = fma(x55, a, b); x56 = fma(x56, a, b); x57 = fma(x57, a, b); x58 = fma(x58, a, b); x59 = fma(x59, a, b); x60 = fma(x60, a, b); x61 = fma(x61, a, b); x62 = fma(x62, a, b); x63 = fma(x63, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50 + x51 + x52 + x53 + x54 + x55 + x56 + x57 + x58 + x59 + x60 + x61 + x62 + x63; }
kernel void pure_f32x72(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f, x48 = as_type<float>(d[t]) * 1e-30f + 48e-30f, x49 = as_type<float>(d[t]) * 1e-30f + 49e-30f, x50 = as_type<float>(d[t]) * 1e-30f + 50e-30f, x51 = as_type<float>(d[t]) * 1e-30f + 51e-30f, x52 = as_type<float>(d[t]) * 1e-30f + 52e-30f, x53 = as_type<float>(d[t]) * 1e-30f + 53e-30f, x54 = as_type<float>(d[t]) * 1e-30f + 54e-30f, x55 = as_type<float>(d[t]) * 1e-30f + 55e-30f, x56 = as_type<float>(d[t]) * 1e-30f + 56e-30f, x57 = as_type<float>(d[t]) * 1e-30f + 57e-30f, x58 = as_type<float>(d[t]) * 1e-30f + 58e-30f, x59 = as_type<float>(d[t]) * 1e-30f + 59e-30f, x60 = as_type<float>(d[t]) * 1e-30f + 60e-30f, x61 = as_type<float>(d[t]) * 1e-30f + 61e-30f, x62 = as_type<float>(d[t]) * 1e-30f + 62e-30f, x63 = as_type<float>(d[t]) * 1e-30f + 63e-30f, x64 = as_type<float>(d[t]) * 1e-30f + 64e-30f, x65 = as_type<float>(d[t]) * 1e-30f + 65e-30f, x66 = as_type<float>(d[t]) * 1e-30f + 66e-30f, x67 = as_type<float>(d[t]) * 1e-30f + 67e-30f, x68 = as_type<float>(d[t]) * 1e-30f + 68e-30f, x69 = as_type<float>(d[t]) * 1e-30f + 69e-30f, x70 = as_type<float>(d[t]) * 1e-30f + 70e-30f, x71 = as_type<float>(d[t]) * 1e-30f + 71e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); x48 = fma(x48, a, b); x49 = fma(x49, a, b); x50 = fma(x50, a, b); x51 = fma(x51, a, b); x52 = fma(x52, a, b); x53 = fma(x53, a, b); x54 = fma(x54, a, b); x55 = fma(x55, a, b); x56 = fma(x56, a, b); x57 = fma(x57, a, b); x58 = fma(x58, a, b); x59 = fma(x59, a, b); x60 = fma(x60, a, b); x61 = fma(x61, a, b); x62 = fma(x62, a, b); x63 = fma(x63, a, b); x64 = fma(x64, a, b); x65 = fma(x65, a, b); x66 = fma(x66, a, b); x67 = fma(x67, a, b); x68 = fma(x68, a, b); x69 = fma(x69, a, b); x70 = fma(x70, a, b); x71 = fma(x71, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50 + x51 + x52 + x53 + x54 + x55 + x56 + x57 + x58 + x59 + x60 + x61 + x62 + x63 + x64 + x65 + x66 + x67 + x68 + x69 + x70 + x71; }
kernel void pure_f32x80(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f, x48 = as_type<float>(d[t]) * 1e-30f + 48e-30f, x49 = as_type<float>(d[t]) * 1e-30f + 49e-30f, x50 = as_type<float>(d[t]) * 1e-30f + 50e-30f, x51 = as_type<float>(d[t]) * 1e-30f + 51e-30f, x52 = as_type<float>(d[t]) * 1e-30f + 52e-30f, x53 = as_type<float>(d[t]) * 1e-30f + 53e-30f, x54 = as_type<float>(d[t]) * 1e-30f + 54e-30f, x55 = as_type<float>(d[t]) * 1e-30f + 55e-30f, x56 = as_type<float>(d[t]) * 1e-30f + 56e-30f, x57 = as_type<float>(d[t]) * 1e-30f + 57e-30f, x58 = as_type<float>(d[t]) * 1e-30f + 58e-30f, x59 = as_type<float>(d[t]) * 1e-30f + 59e-30f, x60 = as_type<float>(d[t]) * 1e-30f + 60e-30f, x61 = as_type<float>(d[t]) * 1e-30f + 61e-30f, x62 = as_type<float>(d[t]) * 1e-30f + 62e-30f, x63 = as_type<float>(d[t]) * 1e-30f + 63e-30f, x64 = as_type<float>(d[t]) * 1e-30f + 64e-30f, x65 = as_type<float>(d[t]) * 1e-30f + 65e-30f, x66 = as_type<float>(d[t]) * 1e-30f + 66e-30f, x67 = as_type<float>(d[t]) * 1e-30f + 67e-30f, x68 = as_type<float>(d[t]) * 1e-30f + 68e-30f, x69 = as_type<float>(d[t]) * 1e-30f + 69e-30f, x70 = as_type<float>(d[t]) * 1e-30f + 70e-30f, x71 = as_type<float>(d[t]) * 1e-30f + 71e-30f, x72 = as_type<float>(d[t]) * 1e-30f + 72e-30f, x73 = as_type<float>(d[t]) * 1e-30f + 73e-30f, x74 = as_type<float>(d[t]) * 1e-30f + 74e-30f, x75 = as_type<float>(d[t]) * 1e-30f + 75e-30f, x76 = as_type<float>(d[t]) * 1e-30f + 76e-30f, x77 = as_type<float>(d[t]) * 1e-30f + 77e-30f, x78 = as_type<float>(d[t]) * 1e-30f + 78e-30f, x79 = as_type<float>(d[t]) * 1e-30f + 79e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); x48 = fma(x48, a, b); x49 = fma(x49, a, b); x50 = fma(x50, a, b); x51 = fma(x51, a, b); x52 = fma(x52, a, b); x53 = fma(x53, a, b); x54 = fma(x54, a, b); x55 = fma(x55, a, b); x56 = fma(x56, a, b); x57 = fma(x57, a, b); x58 = fma(x58, a, b); x59 = fma(x59, a, b); x60 = fma(x60, a, b); x61 = fma(x61, a, b); x62 = fma(x62, a, b); x63 = fma(x63, a, b); x64 = fma(x64, a, b); x65 = fma(x65, a, b); x66 = fma(x66, a, b); x67 = fma(x67, a, b); x68 = fma(x68, a, b); x69 = fma(x69, a, b); x70 = fma(x70, a, b); x71 = fma(x71, a, b); x72 = fma(x72, a, b); x73 = fma(x73, a, b); x74 = fma(x74, a, b); x75 = fma(x75, a, b); x76 = fma(x76, a, b); x77 = fma(x77, a, b); x78 = fma(x78, a, b); x79 = fma(x79, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50 + x51 + x52 + x53 + x54 + x55 + x56 + x57 + x58 + x59 + x60 + x61 + x62 + x63 + x64 + x65 + x66 + x67 + x68 + x69 + x70 + x71 + x72 + x73 + x74 + x75 + x76 + x77 + x78 + x79; }
kernel void pure_f32x112(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float x0 = as_type<float>(d[t]) * 1e-30f + 0e-30f, x1 = as_type<float>(d[t]) * 1e-30f + 1e-30f, x2 = as_type<float>(d[t]) * 1e-30f + 2e-30f, x3 = as_type<float>(d[t]) * 1e-30f + 3e-30f, x4 = as_type<float>(d[t]) * 1e-30f + 4e-30f, x5 = as_type<float>(d[t]) * 1e-30f + 5e-30f, x6 = as_type<float>(d[t]) * 1e-30f + 6e-30f, x7 = as_type<float>(d[t]) * 1e-30f + 7e-30f, x8 = as_type<float>(d[t]) * 1e-30f + 8e-30f, x9 = as_type<float>(d[t]) * 1e-30f + 9e-30f, x10 = as_type<float>(d[t]) * 1e-30f + 10e-30f, x11 = as_type<float>(d[t]) * 1e-30f + 11e-30f, x12 = as_type<float>(d[t]) * 1e-30f + 12e-30f, x13 = as_type<float>(d[t]) * 1e-30f + 13e-30f, x14 = as_type<float>(d[t]) * 1e-30f + 14e-30f, x15 = as_type<float>(d[t]) * 1e-30f + 15e-30f, x16 = as_type<float>(d[t]) * 1e-30f + 16e-30f, x17 = as_type<float>(d[t]) * 1e-30f + 17e-30f, x18 = as_type<float>(d[t]) * 1e-30f + 18e-30f, x19 = as_type<float>(d[t]) * 1e-30f + 19e-30f, x20 = as_type<float>(d[t]) * 1e-30f + 20e-30f, x21 = as_type<float>(d[t]) * 1e-30f + 21e-30f, x22 = as_type<float>(d[t]) * 1e-30f + 22e-30f, x23 = as_type<float>(d[t]) * 1e-30f + 23e-30f, x24 = as_type<float>(d[t]) * 1e-30f + 24e-30f, x25 = as_type<float>(d[t]) * 1e-30f + 25e-30f, x26 = as_type<float>(d[t]) * 1e-30f + 26e-30f, x27 = as_type<float>(d[t]) * 1e-30f + 27e-30f, x28 = as_type<float>(d[t]) * 1e-30f + 28e-30f, x29 = as_type<float>(d[t]) * 1e-30f + 29e-30f, x30 = as_type<float>(d[t]) * 1e-30f + 30e-30f, x31 = as_type<float>(d[t]) * 1e-30f + 31e-30f, x32 = as_type<float>(d[t]) * 1e-30f + 32e-30f, x33 = as_type<float>(d[t]) * 1e-30f + 33e-30f, x34 = as_type<float>(d[t]) * 1e-30f + 34e-30f, x35 = as_type<float>(d[t]) * 1e-30f + 35e-30f, x36 = as_type<float>(d[t]) * 1e-30f + 36e-30f, x37 = as_type<float>(d[t]) * 1e-30f + 37e-30f, x38 = as_type<float>(d[t]) * 1e-30f + 38e-30f, x39 = as_type<float>(d[t]) * 1e-30f + 39e-30f, x40 = as_type<float>(d[t]) * 1e-30f + 40e-30f, x41 = as_type<float>(d[t]) * 1e-30f + 41e-30f, x42 = as_type<float>(d[t]) * 1e-30f + 42e-30f, x43 = as_type<float>(d[t]) * 1e-30f + 43e-30f, x44 = as_type<float>(d[t]) * 1e-30f + 44e-30f, x45 = as_type<float>(d[t]) * 1e-30f + 45e-30f, x46 = as_type<float>(d[t]) * 1e-30f + 46e-30f, x47 = as_type<float>(d[t]) * 1e-30f + 47e-30f, x48 = as_type<float>(d[t]) * 1e-30f + 48e-30f, x49 = as_type<float>(d[t]) * 1e-30f + 49e-30f, x50 = as_type<float>(d[t]) * 1e-30f + 50e-30f, x51 = as_type<float>(d[t]) * 1e-30f + 51e-30f, x52 = as_type<float>(d[t]) * 1e-30f + 52e-30f, x53 = as_type<float>(d[t]) * 1e-30f + 53e-30f, x54 = as_type<float>(d[t]) * 1e-30f + 54e-30f, x55 = as_type<float>(d[t]) * 1e-30f + 55e-30f, x56 = as_type<float>(d[t]) * 1e-30f + 56e-30f, x57 = as_type<float>(d[t]) * 1e-30f + 57e-30f, x58 = as_type<float>(d[t]) * 1e-30f + 58e-30f, x59 = as_type<float>(d[t]) * 1e-30f + 59e-30f, x60 = as_type<float>(d[t]) * 1e-30f + 60e-30f, x61 = as_type<float>(d[t]) * 1e-30f + 61e-30f, x62 = as_type<float>(d[t]) * 1e-30f + 62e-30f, x63 = as_type<float>(d[t]) * 1e-30f + 63e-30f, x64 = as_type<float>(d[t]) * 1e-30f + 64e-30f, x65 = as_type<float>(d[t]) * 1e-30f + 65e-30f, x66 = as_type<float>(d[t]) * 1e-30f + 66e-30f, x67 = as_type<float>(d[t]) * 1e-30f + 67e-30f, x68 = as_type<float>(d[t]) * 1e-30f + 68e-30f, x69 = as_type<float>(d[t]) * 1e-30f + 69e-30f, x70 = as_type<float>(d[t]) * 1e-30f + 70e-30f, x71 = as_type<float>(d[t]) * 1e-30f + 71e-30f, x72 = as_type<float>(d[t]) * 1e-30f + 72e-30f, x73 = as_type<float>(d[t]) * 1e-30f + 73e-30f, x74 = as_type<float>(d[t]) * 1e-30f + 74e-30f, x75 = as_type<float>(d[t]) * 1e-30f + 75e-30f, x76 = as_type<float>(d[t]) * 1e-30f + 76e-30f, x77 = as_type<float>(d[t]) * 1e-30f + 77e-30f, x78 = as_type<float>(d[t]) * 1e-30f + 78e-30f, x79 = as_type<float>(d[t]) * 1e-30f + 79e-30f, x80 = as_type<float>(d[t]) * 1e-30f + 80e-30f, x81 = as_type<float>(d[t]) * 1e-30f + 81e-30f, x82 = as_type<float>(d[t]) * 1e-30f + 82e-30f, x83 = as_type<float>(d[t]) * 1e-30f + 83e-30f, x84 = as_type<float>(d[t]) * 1e-30f + 84e-30f, x85 = as_type<float>(d[t]) * 1e-30f + 85e-30f, x86 = as_type<float>(d[t]) * 1e-30f + 86e-30f, x87 = as_type<float>(d[t]) * 1e-30f + 87e-30f, x88 = as_type<float>(d[t]) * 1e-30f + 88e-30f, x89 = as_type<float>(d[t]) * 1e-30f + 89e-30f, x90 = as_type<float>(d[t]) * 1e-30f + 90e-30f, x91 = as_type<float>(d[t]) * 1e-30f + 91e-30f, x92 = as_type<float>(d[t]) * 1e-30f + 92e-30f, x93 = as_type<float>(d[t]) * 1e-30f + 93e-30f, x94 = as_type<float>(d[t]) * 1e-30f + 94e-30f, x95 = as_type<float>(d[t]) * 1e-30f + 95e-30f, x96 = as_type<float>(d[t]) * 1e-30f + 96e-30f, x97 = as_type<float>(d[t]) * 1e-30f + 97e-30f, x98 = as_type<float>(d[t]) * 1e-30f + 98e-30f, x99 = as_type<float>(d[t]) * 1e-30f + 99e-30f, x100 = as_type<float>(d[t]) * 1e-30f + 100e-30f, x101 = as_type<float>(d[t]) * 1e-30f + 101e-30f, x102 = as_type<float>(d[t]) * 1e-30f + 102e-30f, x103 = as_type<float>(d[t]) * 1e-30f + 103e-30f, x104 = as_type<float>(d[t]) * 1e-30f + 104e-30f, x105 = as_type<float>(d[t]) * 1e-30f + 105e-30f, x106 = as_type<float>(d[t]) * 1e-30f + 106e-30f, x107 = as_type<float>(d[t]) * 1e-30f + 107e-30f, x108 = as_type<float>(d[t]) * 1e-30f + 108e-30f, x109 = as_type<float>(d[t]) * 1e-30f + 109e-30f, x110 = as_type<float>(d[t]) * 1e-30f + 110e-30f, x111 = as_type<float>(d[t]) * 1e-30f + 111e-30f; float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b); x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b); x8 = fma(x8, a, b); x9 = fma(x9, a, b); x10 = fma(x10, a, b); x11 = fma(x11, a, b); x12 = fma(x12, a, b); x13 = fma(x13, a, b); x14 = fma(x14, a, b); x15 = fma(x15, a, b); x16 = fma(x16, a, b); x17 = fma(x17, a, b); x18 = fma(x18, a, b); x19 = fma(x19, a, b); x20 = fma(x20, a, b); x21 = fma(x21, a, b); x22 = fma(x22, a, b); x23 = fma(x23, a, b); x24 = fma(x24, a, b); x25 = fma(x25, a, b); x26 = fma(x26, a, b); x27 = fma(x27, a, b); x28 = fma(x28, a, b); x29 = fma(x29, a, b); x30 = fma(x30, a, b); x31 = fma(x31, a, b); x32 = fma(x32, a, b); x33 = fma(x33, a, b); x34 = fma(x34, a, b); x35 = fma(x35, a, b); x36 = fma(x36, a, b); x37 = fma(x37, a, b); x38 = fma(x38, a, b); x39 = fma(x39, a, b); x40 = fma(x40, a, b); x41 = fma(x41, a, b); x42 = fma(x42, a, b); x43 = fma(x43, a, b); x44 = fma(x44, a, b); x45 = fma(x45, a, b); x46 = fma(x46, a, b); x47 = fma(x47, a, b); x48 = fma(x48, a, b); x49 = fma(x49, a, b); x50 = fma(x50, a, b); x51 = fma(x51, a, b); x52 = fma(x52, a, b); x53 = fma(x53, a, b); x54 = fma(x54, a, b); x55 = fma(x55, a, b); x56 = fma(x56, a, b); x57 = fma(x57, a, b); x58 = fma(x58, a, b); x59 = fma(x59, a, b); x60 = fma(x60, a, b); x61 = fma(x61, a, b); x62 = fma(x62, a, b); x63 = fma(x63, a, b); x64 = fma(x64, a, b); x65 = fma(x65, a, b); x66 = fma(x66, a, b); x67 = fma(x67, a, b); x68 = fma(x68, a, b); x69 = fma(x69, a, b); x70 = fma(x70, a, b); x71 = fma(x71, a, b); x72 = fma(x72, a, b); x73 = fma(x73, a, b); x74 = fma(x74, a, b); x75 = fma(x75, a, b); x76 = fma(x76, a, b); x77 = fma(x77, a, b); x78 = fma(x78, a, b); x79 = fma(x79, a, b); x80 = fma(x80, a, b); x81 = fma(x81, a, b); x82 = fma(x82, a, b); x83 = fma(x83, a, b); x84 = fma(x84, a, b); x85 = fma(x85, a, b); x86 = fma(x86, a, b); x87 = fma(x87, a, b); x88 = fma(x88, a, b); x89 = fma(x89, a, b); x90 = fma(x90, a, b); x91 = fma(x91, a, b); x92 = fma(x92, a, b); x93 = fma(x93, a, b); x94 = fma(x94, a, b); x95 = fma(x95, a, b); x96 = fma(x96, a, b); x97 = fma(x97, a, b); x98 = fma(x98, a, b); x99 = fma(x99, a, b); x100 = fma(x100, a, b); x101 = fma(x101, a, b); x102 = fma(x102, a, b); x103 = fma(x103, a, b); x104 = fma(x104, a, b); x105 = fma(x105, a, b); x106 = fma(x106, a, b); x107 = fma(x107, a, b); x108 = fma(x108, a, b); x109 = fma(x109, a, b); x110 = fma(x110, a, b); x111 = fma(x111, a, b); }
    o[t] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16 + x17 + x18 + x19 + x20 + x21 + x22 + x23 + x24 + x25 + x26 + x27 + x28 + x29 + x30 + x31 + x32 + x33 + x34 + x35 + x36 + x37 + x38 + x39 + x40 + x41 + x42 + x43 + x44 + x45 + x46 + x47 + x48 + x49 + x50 + x51 + x52 + x53 + x54 + x55 + x56 + x57 + x58 + x59 + x60 + x61 + x62 + x63 + x64 + x65 + x66 + x67 + x68 + x69 + x70 + x71 + x72 + x73 + x74 + x75 + x76 + x77 + x78 + x79 + x80 + x81 + x82 + x83 + x84 + x85 + x86 + x87 + x88 + x89 + x90 + x91 + x92 + x93 + x94 + x95 + x96 + x97 + x98 + x99 + x100 + x101 + x102 + x103 + x104 + x105 + x106 + x107 + x108 + x109 + x110 + x111; }

// ---- mixed-pipe dependent streams (2026-10-31): does a port issue one instruction per clock when ONE simdgroup's stream alternates
// pipes with back-to-back dependencies (the real tiles), or ~0.7 per clock as the ladders suggest? 8 chains x 4 steps x 4 ops (FP32 fma,
// INT add, INT xor, INT and), each op depending on the previous within the chain; the pipes need 0.67/0.72 ns each
kernel void mixdep_u128(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float v0 = as_type<float>(d[t]) * 1e-30f + 1e-3f, v1 = as_type<float>(d[t]) * 1e-30f + 2e-3f, v2 = as_type<float>(d[t]) * 1e-30f + 3e-3f, v3 = as_type<float>(d[t]) * 1e-30f + 4e-3f, v4 = as_type<float>(d[t]) * 1e-30f + 5e-3f, v5 = as_type<float>(d[t]) * 1e-30f + 6e-3f, v6 = as_type<float>(d[t]) * 1e-30f + 7e-3f, v7 = as_type<float>(d[t]) * 1e-30f + 8e-3f; uint y0 = d[t+1] + 0, y1 = d[t+1] + 1, y2 = d[t+1] + 2, y3 = d[t+1] + 3, y4 = d[t+1] + 4, y5 = d[t+1] + 5, y6 = d[t+1] + 6, y7 = d[t+1] + 7; uint z0 = d[t+2] ^ 0, z1 = d[t+2] ^ 7, z2 = d[t+2] ^ 14, z3 = d[t+2] ^ 21, z4 = d[t+2] ^ 28, z5 = d[t+2] ^ 35, z6 = d[t+2] ^ 42, z7 = d[t+2] ^ 49;
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { v0 = fma(v0, a, b); y0 = y0 + as_type<uint>(v0); z0 = z0 ^ y0; v0 = as_type<float>(z0 & 0x3F7FFFFFu); v1 = fma(v1, a, b); y1 = y1 + as_type<uint>(v1); z1 = z1 ^ y1; v1 = as_type<float>(z1 & 0x3F7FFFFFu); v2 = fma(v2, a, b); y2 = y2 + as_type<uint>(v2); z2 = z2 ^ y2; v2 = as_type<float>(z2 & 0x3F7FFFFFu); v3 = fma(v3, a, b); y3 = y3 + as_type<uint>(v3); z3 = z3 ^ y3; v3 = as_type<float>(z3 & 0x3F7FFFFFu); v4 = fma(v4, a, b); y4 = y4 + as_type<uint>(v4); z4 = z4 ^ y4; v4 = as_type<float>(z4 & 0x3F7FFFFFu); v5 = fma(v5, a, b); y5 = y5 + as_type<uint>(v5); z5 = z5 ^ y5; v5 = as_type<float>(z5 & 0x3F7FFFFFu); v6 = fma(v6, a, b); y6 = y6 + as_type<uint>(v6); z6 = z6 ^ y6; v6 = as_type<float>(z6 & 0x3F7FFFFFu); v7 = fma(v7, a, b); y7 = y7 + as_type<uint>(v7); z7 = z7 ^ y7; v7 = as_type<float>(z7 & 0x3F7FFFFFu); v0 = fma(v0, a, b); y0 = y0 + as_type<uint>(v0); z0 = z0 ^ y0; v0 = as_type<float>(z0 & 0x3F7FFFFFu); v1 = fma(v1, a, b); y1 = y1 + as_type<uint>(v1); z1 = z1 ^ y1; v1 = as_type<float>(z1 & 0x3F7FFFFFu); v2 = fma(v2, a, b); y2 = y2 + as_type<uint>(v2); z2 = z2 ^ y2; v2 = as_type<float>(z2 & 0x3F7FFFFFu); v3 = fma(v3, a, b); y3 = y3 + as_type<uint>(v3); z3 = z3 ^ y3; v3 = as_type<float>(z3 & 0x3F7FFFFFu); v4 = fma(v4, a, b); y4 = y4 + as_type<uint>(v4); z4 = z4 ^ y4; v4 = as_type<float>(z4 & 0x3F7FFFFFu); v5 = fma(v5, a, b); y5 = y5 + as_type<uint>(v5); z5 = z5 ^ y5; v5 = as_type<float>(z5 & 0x3F7FFFFFu); v6 = fma(v6, a, b); y6 = y6 + as_type<uint>(v6); z6 = z6 ^ y6; v6 = as_type<float>(z6 & 0x3F7FFFFFu); v7 = fma(v7, a, b); y7 = y7 + as_type<uint>(v7); z7 = z7 ^ y7; v7 = as_type<float>(z7 & 0x3F7FFFFFu); v0 = fma(v0, a, b); y0 = y0 + as_type<uint>(v0); z0 = z0 ^ y0; v0 = as_type<float>(z0 & 0x3F7FFFFFu); v1 = fma(v1, a, b); y1 = y1 + as_type<uint>(v1); z1 = z1 ^ y1; v1 = as_type<float>(z1 & 0x3F7FFFFFu); v2 = fma(v2, a, b); y2 = y2 + as_type<uint>(v2); z2 = z2 ^ y2; v2 = as_type<float>(z2 & 0x3F7FFFFFu); v3 = fma(v3, a, b); y3 = y3 + as_type<uint>(v3); z3 = z3 ^ y3; v3 = as_type<float>(z3 & 0x3F7FFFFFu); v4 = fma(v4, a, b); y4 = y4 + as_type<uint>(v4); z4 = z4 ^ y4; v4 = as_type<float>(z4 & 0x3F7FFFFFu); v5 = fma(v5, a, b); y5 = y5 + as_type<uint>(v5); z5 = z5 ^ y5; v5 = as_type<float>(z5 & 0x3F7FFFFFu); v6 = fma(v6, a, b); y6 = y6 + as_type<uint>(v6); z6 = z6 ^ y6; v6 = as_type<float>(z6 & 0x3F7FFFFFu); v7 = fma(v7, a, b); y7 = y7 + as_type<uint>(v7); z7 = z7 ^ y7; v7 = as_type<float>(z7 & 0x3F7FFFFFu); v0 = fma(v0, a, b); y0 = y0 + as_type<uint>(v0); z0 = z0 ^ y0; v0 = as_type<float>(z0 & 0x3F7FFFFFu); v1 = fma(v1, a, b); y1 = y1 + as_type<uint>(v1); z1 = z1 ^ y1; v1 = as_type<float>(z1 & 0x3F7FFFFFu); v2 = fma(v2, a, b); y2 = y2 + as_type<uint>(v2); z2 = z2 ^ y2; v2 = as_type<float>(z2 & 0x3F7FFFFFu); v3 = fma(v3, a, b); y3 = y3 + as_type<uint>(v3); z3 = z3 ^ y3; v3 = as_type<float>(z3 & 0x3F7FFFFFu); v4 = fma(v4, a, b); y4 = y4 + as_type<uint>(v4); z4 = z4 ^ y4; v4 = as_type<float>(z4 & 0x3F7FFFFFu); v5 = fma(v5, a, b); y5 = y5 + as_type<uint>(v5); z5 = z5 ^ y5; v5 = as_type<float>(z5 & 0x3F7FFFFFu); v6 = fma(v6, a, b); y6 = y6 + as_type<uint>(v6); z6 = z6 ^ y6; v6 = as_type<float>(z6 & 0x3F7FFFFFu); v7 = fma(v7, a, b); y7 = y7 + as_type<uint>(v7); z7 = z7 ^ y7; v7 = as_type<float>(z7 & 0x3F7FFFFFu); }
    o[t] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + float((y0 ^ z0 ^ y1 ^ z1 ^ y2 ^ z2 ^ y3 ^ z3 ^ y4 ^ z4 ^ y5 ^ z5 ^ y6 ^ z6 ^ y7 ^ z7) & 1); }
kernel void mixind_u128(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float v0 = as_type<float>(d[t]) * 1e-30f + 1e-3f, v1 = as_type<float>(d[t]) * 1e-30f + 2e-3f, v2 = as_type<float>(d[t]) * 1e-30f + 3e-3f, v3 = as_type<float>(d[t]) * 1e-30f + 4e-3f, v4 = as_type<float>(d[t]) * 1e-30f + 5e-3f, v5 = as_type<float>(d[t]) * 1e-30f + 6e-3f, v6 = as_type<float>(d[t]) * 1e-30f + 7e-3f, v7 = as_type<float>(d[t]) * 1e-30f + 8e-3f; uint y0 = d[t+1] + 0, y1 = d[t+1] + 1, y2 = d[t+1] + 2, y3 = d[t+1] + 3, y4 = d[t+1] + 4, y5 = d[t+1] + 5, y6 = d[t+1] + 6, y7 = d[t+1] + 7, y8 = d[t+1] + 8, y9 = d[t+1] + 9, y10 = d[t+1] + 10, y11 = d[t+1] + 11; uint z0 = d[t+2] ^ 0, z1 = d[t+2] ^ 7, z2 = d[t+2] ^ 14, z3 = d[t+2] ^ 21, z4 = d[t+2] ^ 28, z5 = d[t+2] ^ 35, z6 = d[t+2] ^ 42, z7 = d[t+2] ^ 49; uint w0 = d[t+3] + 0, w1 = d[t+3] + 13, w2 = d[t+3] + 26, w3 = d[t+3] + 39, w4 = d[t+3] + 52, w5 = d[t+3] + 65, w6 = d[t+3] + 78, w7 = d[t+3] + 91; uint c0 = d[t+4] | 1, c1 = d[t+4] | 2, c2 = d[t+4] | 3, c3 = d[t+4] | 4, c4 = d[t+4] | 5, c5 = d[t+4] | 6, c6 = d[t+4] | 7, c7 = d[t+4] | 8;
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f;
    for (uint i = 0; i < n; ++i) { v0 = fma(v0, a, b); y0 = y0 + c0; z0 = z0 ^ y8; w0 = (w0 & 0x3F7FFFFFu) + c0; v1 = fma(v1, a, b); y1 = y1 + c1; z1 = z1 ^ y9; w1 = (w1 & 0x3F7FFFFFu) + c1; v2 = fma(v2, a, b); y2 = y2 + c2; z2 = z2 ^ y10; w2 = (w2 & 0x3F7FFFFFu) + c2; v3 = fma(v3, a, b); y3 = y3 + c3; z3 = z3 ^ y11; w3 = (w3 & 0x3F7FFFFFu) + c3; v4 = fma(v4, a, b); y4 = y4 + c4; z4 = z4 ^ y0; w4 = (w4 & 0x3F7FFFFFu) + c4; v5 = fma(v5, a, b); y5 = y5 + c5; z5 = z5 ^ y1; w5 = (w5 & 0x3F7FFFFFu) + c5; v6 = fma(v6, a, b); y6 = y6 + c6; z6 = z6 ^ y2; w6 = (w6 & 0x3F7FFFFFu) + c6; v7 = fma(v7, a, b); y7 = y7 + c7; z7 = z7 ^ y3; w7 = (w7 & 0x3F7FFFFFu) + c7; v0 = fma(v0, a, b); y0 = y0 + c0; z0 = z0 ^ y8; w0 = (w0 & 0x3F7FFFFFu) + c0; v1 = fma(v1, a, b); y1 = y1 + c1; z1 = z1 ^ y9; w1 = (w1 & 0x3F7FFFFFu) + c1; v2 = fma(v2, a, b); y2 = y2 + c2; z2 = z2 ^ y10; w2 = (w2 & 0x3F7FFFFFu) + c2; v3 = fma(v3, a, b); y3 = y3 + c3; z3 = z3 ^ y11; w3 = (w3 & 0x3F7FFFFFu) + c3; v4 = fma(v4, a, b); y4 = y4 + c4; z4 = z4 ^ y0; w4 = (w4 & 0x3F7FFFFFu) + c4; v5 = fma(v5, a, b); y5 = y5 + c5; z5 = z5 ^ y1; w5 = (w5 & 0x3F7FFFFFu) + c5; v6 = fma(v6, a, b); y6 = y6 + c6; z6 = z6 ^ y2; w6 = (w6 & 0x3F7FFFFFu) + c6; v7 = fma(v7, a, b); y7 = y7 + c7; z7 = z7 ^ y3; w7 = (w7 & 0x3F7FFFFFu) + c7; v0 = fma(v0, a, b); y0 = y0 + c0; z0 = z0 ^ y8; w0 = (w0 & 0x3F7FFFFFu) + c0; v1 = fma(v1, a, b); y1 = y1 + c1; z1 = z1 ^ y9; w1 = (w1 & 0x3F7FFFFFu) + c1; v2 = fma(v2, a, b); y2 = y2 + c2; z2 = z2 ^ y10; w2 = (w2 & 0x3F7FFFFFu) + c2; v3 = fma(v3, a, b); y3 = y3 + c3; z3 = z3 ^ y11; w3 = (w3 & 0x3F7FFFFFu) + c3; v4 = fma(v4, a, b); y4 = y4 + c4; z4 = z4 ^ y0; w4 = (w4 & 0x3F7FFFFFu) + c4; v5 = fma(v5, a, b); y5 = y5 + c5; z5 = z5 ^ y1; w5 = (w5 & 0x3F7FFFFFu) + c5; v6 = fma(v6, a, b); y6 = y6 + c6; z6 = z6 ^ y2; w6 = (w6 & 0x3F7FFFFFu) + c6; v7 = fma(v7, a, b); y7 = y7 + c7; z7 = z7 ^ y3; w7 = (w7 & 0x3F7FFFFFu) + c7; v0 = fma(v0, a, b); y0 = y0 + c0; z0 = z0 ^ y8; w0 = (w0 & 0x3F7FFFFFu) + c0; v1 = fma(v1, a, b); y1 = y1 + c1; z1 = z1 ^ y9; w1 = (w1 & 0x3F7FFFFFu) + c1; v2 = fma(v2, a, b); y2 = y2 + c2; z2 = z2 ^ y10; w2 = (w2 & 0x3F7FFFFFu) + c2; v3 = fma(v3, a, b); y3 = y3 + c3; z3 = z3 ^ y11; w3 = (w3 & 0x3F7FFFFFu) + c3; v4 = fma(v4, a, b); y4 = y4 + c4; z4 = z4 ^ y0; w4 = (w4 & 0x3F7FFFFFu) + c4; v5 = fma(v5, a, b); y5 = y5 + c5; z5 = z5 ^ y1; w5 = (w5 & 0x3F7FFFFFu) + c5; v6 = fma(v6, a, b); y6 = y6 + c6; z6 = z6 ^ y2; w6 = (w6 & 0x3F7FFFFFu) + c6; v7 = fma(v7, a, b); y7 = y7 + c7; z7 = z7 ^ y3; w7 = (w7 & 0x3F7FFFFFu) + c7; }
    o[t] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + float((y0 ^ z0 ^ w0 ^ y1 ^ z1 ^ w1 ^ y2 ^ z2 ^ w2 ^ y3 ^ z3 ^ w3 ^ y4 ^ z4 ^ w4 ^ y5 ^ z5 ^ w5 ^ y6 ^ z6 ^ w6 ^ y7 ^ z7 ^ w7 ^ y8 ^ y9 ^ y10 ^ y11) & 1); }

// ---- the skinny tile's threadgroup-memory traffic (2026-10-31): its A tiles sit row-major with a 64-half (128-byte) row stride, so an 8x8
// simdgroup_load touches 8 rows 128 bytes apart (one bank group), unlike the mul_mm tile's contiguous 64-half tiles; its staging stores
// are 8 half4 per lane at a 64-B lane stride. Per iteration per simdgroup: 16 strided A loads + 8 contiguous B loads (tldS), the same
// 24 loads all contiguous (tldC), the 8 half4 A stores (tstA), the 8 scalar B stores (tstB)
kernel void tldS_u24(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
    for (uint i = 0; i < n; ++i) { threadgroup const half * la = sm + (sg & 3) * 1024 + (i & 1) * 4096; threadgroup const half * lb = sm + 2048 + (i & 1) * 4096;
        simdgroup_load(m0, la + 8 * 0 + 0, 64, 0, false); y ^= W(m0);
        simdgroup_load(m1, la + 8 * 0 + 512, 64, 0, false); y ^= W(m1);
        simdgroup_load(m2, la + 8 * 1 + 0, 64, 0, false); y ^= W(m2);
        simdgroup_load(m3, la + 8 * 1 + 512, 64, 0, false); y ^= W(m3);
        simdgroup_load(m4, la + 8 * 2 + 0, 64, 0, false); y ^= W(m4);
        simdgroup_load(m5, la + 8 * 2 + 512, 64, 0, false); y ^= W(m5);
        simdgroup_load(m6, la + 8 * 3 + 0, 64, 0, false); y ^= W(m6);
        simdgroup_load(m7, la + 8 * 3 + 512, 64, 0, false); y ^= W(m7);
        simdgroup_load(m0, la + 8 * 4 + 0, 64, 0, false); y ^= W(m0);
        simdgroup_load(m1, la + 8 * 4 + 512, 64, 0, false); y ^= W(m1);
        simdgroup_load(m2, la + 8 * 5 + 0, 64, 0, false); y ^= W(m2);
        simdgroup_load(m3, la + 8 * 5 + 512, 64, 0, false); y ^= W(m3);
        simdgroup_load(m4, la + 8 * 6 + 0, 64, 0, false); y ^= W(m4);
        simdgroup_load(m5, la + 8 * 6 + 512, 64, 0, false); y ^= W(m5);
        simdgroup_load(m6, la + 8 * 7 + 0, 64, 0, false); y ^= W(m6);
        simdgroup_load(m7, la + 8 * 7 + 512, 64, 0, false); y ^= W(m7);
        simdgroup_load(m0, lb + 64 * 0, 8, 0, false); y ^= W(m0);
        simdgroup_load(m1, lb + 64 * 1, 8, 0, false); y ^= W(m1);
        simdgroup_load(m2, lb + 64 * 2, 8, 0, false); y ^= W(m2);
        simdgroup_load(m3, lb + 64 * 3, 8, 0, false); y ^= W(m3);
        simdgroup_load(m4, lb + 64 * 4, 8, 0, false); y ^= W(m4);
        simdgroup_load(m5, lb + 64 * 5, 8, 0, false); y ^= W(m5);
        simdgroup_load(m6, lb + 64 * 6, 8, 0, false); y ^= W(m6);
        simdgroup_load(m7, lb + 64 * 7, 8, 0, false); y ^= W(m7);
    }
    o[t] = float(y & 1); }
kernel void tldC_u24(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; uint y = d[t];
    for (uint i = 0; i < n; ++i) { threadgroup const half * la = sm + (sg & 3) * 1024 + (i & 1) * 4096; threadgroup const half * lb = sm + 2048 + (i & 1) * 4096;
        simdgroup_load(m0, la + 64 * 0, 8, 0, false); y ^= W(m0);
        simdgroup_load(m1, la + 64 * 1, 8, 0, false); y ^= W(m1);
        simdgroup_load(m2, la + 64 * 2, 8, 0, false); y ^= W(m2);
        simdgroup_load(m3, la + 64 * 3, 8, 0, false); y ^= W(m3);
        simdgroup_load(m4, la + 64 * 4, 8, 0, false); y ^= W(m4);
        simdgroup_load(m5, la + 64 * 5, 8, 0, false); y ^= W(m5);
        simdgroup_load(m6, la + 64 * 6, 8, 0, false); y ^= W(m6);
        simdgroup_load(m7, la + 64 * 7, 8, 0, false); y ^= W(m7);
        simdgroup_load(m0, la + 64 * 8, 8, 0, false); y ^= W(m0);
        simdgroup_load(m1, la + 64 * 9, 8, 0, false); y ^= W(m1);
        simdgroup_load(m2, la + 64 * 10, 8, 0, false); y ^= W(m2);
        simdgroup_load(m3, la + 64 * 11, 8, 0, false); y ^= W(m3);
        simdgroup_load(m4, la + 64 * 12, 8, 0, false); y ^= W(m4);
        simdgroup_load(m5, la + 64 * 13, 8, 0, false); y ^= W(m5);
        simdgroup_load(m6, la + 64 * 14, 8, 0, false); y ^= W(m6);
        simdgroup_load(m7, la + 64 * 15, 8, 0, false); y ^= W(m7);
        simdgroup_load(m0, lb + 64 * 0, 8, 0, false); y ^= W(m0);
        simdgroup_load(m1, lb + 64 * 1, 8, 0, false); y ^= W(m1);
        simdgroup_load(m2, lb + 64 * 2, 8, 0, false); y ^= W(m2);
        simdgroup_load(m3, lb + 64 * 3, 8, 0, false); y ^= W(m3);
        simdgroup_load(m4, lb + 64 * 4, 8, 0, false); y ^= W(m4);
        simdgroup_load(m5, lb + 64 * 5, 8, 0, false); y ^= W(m5);
        simdgroup_load(m6, lb + 64 * 6, 8, 0, false); y ^= W(m6);
        simdgroup_load(m7, lb + 64 * 7, 8, 0, false); y ^= W(m7);
    }
    o[t] = float(y & 1); }
kernel void tstA_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    const short ar = (tid / 2) % 16, il0 = tid % 2; half v = half(d[t] & 7) * half(1e-3f);
    for (uint i = 0; i < n; ++i) { threadgroup half4 * pa = (threadgroup half4 *)(sm + (sg & 3) * 1024 + (i & 1) * 4096 + ar * 64 + 32 * il0); v += half(1e-4f); pa[0] = half4(v, v, v, v) + half4(0e-4h); pa[1] = half4(v, v, v, v) + half4(1e-4h); pa[2] = half4(v, v, v, v) + half4(2e-4h); pa[3] = half4(v, v, v, v) + half4(3e-4h); pa[4] = half4(v, v, v, v) + half4(4e-4h); pa[5] = half4(v, v, v, v) + half4(5e-4h); pa[6] = half4(v, v, v, v) + half4(6e-4h); pa[7] = half4(v, v, v, v) + half4(7e-4h); }
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[tid]); }
kernel void tstB_u8(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    const short bsx = tid % 8, col = (tid / 8) % 8; half v = half(d[t] & 7) * half(1e-3f);
    for (uint i = 0; i < n; ++i) { threadgroup half * sb = sm + 2048 + (sg & 3) * 512 + (i & 1) * 4096; v += half(1e-4f); sb[(8 * bsx + 0) * 8 + col] = v + half(0e-4f); sb[(8 * bsx + 1) * 8 + col] = v + half(1e-4f); sb[(8 * bsx + 2) * 8 + col] = v + half(2e-4f); sb[(8 * bsx + 3) * 8 + col] = v + half(3e-4f); sb[(8 * bsx + 4) * 8 + col] = v + half(4e-4f); sb[(8 * bsx + 5) * 8 + col] = v + half(5e-4f); sb[(8 * bsx + 6) * 8 + col] = v + half(6e-4f); sb[(8 * bsx + 7) * 8 + col] = v + half(7e-4f); }
    threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = float(sm[tid]); }

// bsel: the q3_K dequant's bit-test select '(hi >> i) & 1 ? 0 : 4' (opcode 12288 with a uniform operand in the skinny tile, 32 per k-step) + an add; hi words rotate
kernel void op_bsel(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint h0 = d[t+2], h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3, h4 = h0 + 4, h5 = h0 + 5, h6 = h0 + 6, h7 = h0 + 7; uint l0 = d[t+3], l1 = l0 + 11, l2 = l0 + 22, l3 = l0 + 33, l4 = l0 + 44, l5 = l0 + 55, l6 = l0 + 66, l7 = l0 + 77;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; y0 += (((h0 >> 0) & 1u) ? 0u : 4u); y1 += (((h1 >> 0) & 1u) ? 0u : 4u); y2 += (((h2 >> 0) & 1u) ? 0u : 4u); y3 += (((h3 >> 0) & 1u) ? 0u : 4u); y4 += (((h4 >> 0) & 1u) ? 0u : 4u); y5 += (((h5 >> 0) & 1u) ? 0u : 4u); y6 += (((h6 >> 0) & 1u) ? 0u : 4u); y7 += (((h7 >> 0) & 1u) ? 0u : 4u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; y0 += (((h0 >> 1) & 1u) ? 0u : 4u); y1 += (((h1 >> 1) & 1u) ? 0u : 4u); y2 += (((h2 >> 1) & 1u) ? 0u : 4u); y3 += (((h3 >> 1) & 1u) ? 0u : 4u); y4 += (((h4 >> 1) & 1u) ? 0u : 4u); y5 += (((h5 >> 1) & 1u) ? 0u : 4u); y6 += (((h6 >> 1) & 1u) ? 0u : 4u); y7 += (((h7 >> 1) & 1u) ? 0u : 4u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; y0 += (((h0 >> 2) & 1u) ? 0u : 4u); y1 += (((h1 >> 2) & 1u) ? 0u : 4u); y2 += (((h2 >> 2) & 1u) ? 0u : 4u); y3 += (((h3 >> 2) & 1u) ? 0u : 4u); y4 += (((h4 >> 2) & 1u) ? 0u : 4u); y5 += (((h5 >> 2) & 1u) ? 0u : 4u); y6 += (((h6 >> 2) & 1u) ? 0u : 4u); y7 += (((h7 >> 2) & 1u) ? 0u : 4u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; y0 += (((h0 >> 3) & 1u) ? 0u : 4u); y1 += (((h1 >> 3) & 1u) ? 0u : 4u); y2 += (((h2 >> 3) & 1u) ? 0u : 4u); y3 += (((h3 >> 3) & 1u) ? 0u : 4u); y4 += (((h4 >> 3) & 1u) ? 0u : 4u); y5 += (((h5 >> 3) & 1u) ? 0u : 4u); y6 += (((h6 >> 3) & 1u) ? 0u : 4u); y7 += (((h7 >> 3) & 1u) ? 0u : 4u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// bsel_ctl: the same body with the select replaced by one and (register & immediate)
kernel void op_bsel_ctl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint h0 = d[t+2], h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3, h4 = h0 + 4, h5 = h0 + 5, h6 = h0 + 6, h7 = h0 + 7; uint l0 = d[t+3], l1 = l0 + 11, l2 = l0 + 22, l3 = l0 + 33, l4 = l0 + 44, l5 = l0 + 55, l6 = l0 + 66, l7 = l0 + 77;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; y0 += (h0 & 4u); y1 += (h1 & 4u); y2 += (h2 & 4u); y3 += (h3 & 4u); y4 += (h4 & 4u); y5 += (h5 & 4u); y6 += (h6 & 4u); y7 += (h7 & 4u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; y0 += (h0 & 8u); y1 += (h1 & 8u); y2 += (h2 & 8u); y3 += (h3 & 8u); y4 += (h4 & 8u); y5 += (h5 & 8u); y6 += (h6 & 8u); y7 += (h7 & 8u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; y0 += (h0 & 16u); y1 += (h1 & 16u); y2 += (h2 & 16u); y3 += (h3 & 16u); y4 += (h4 & 16u); y5 += (h5 & 16u); y6 += (h6 & 16u); y7 += (h7 & 16u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; y0 += (h0 & 32u); y1 += (h1 & 32u); y2 += (h2 & 32u); y3 += (h3 & 32u); y4 += (h4 & 32u); y5 += (h5 & 32u); y6 += (h6 & 32u); y7 += (h7 & 32u); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// q3chain: the q3_K skinny tile's per-element dequant 'd*(int((lo >> (2*i)) & 3) - ((hi >> i) & 1 ? 0 : 4))' to half (shift, bit-select, sub, i2f, f32 mul-to-half), consumed by one f16 add; 32 elements per iteration, hi/lo words rotate
kernel void op_q3chain(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint h0 = d[t+2], h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3, h4 = h0 + 4, h5 = h0 + 5, h6 = h0 + 6, h7 = h0 + 7; uint l0 = d[t+3], l1 = l0 + 11, l2 = l0 + 22, l3 = l0 + 33, l4 = l0 + 44, l5 = l0 + 55, l6 = l0 + 66, l7 = l0 + 77;
    float d0 = as_type<float>(d[t+4] & 0x3F7FFFFFu), d1 = d0 * 1.5f, d2 = d0 * 2.5f, d3 = d0 * 3.5f, d4 = d0 * 4.5f, d5 = d0 * 5.5f, d6 = d0 * 6.5f, d7 = d0 * 7.5f; half a0 = half(d[t+5] & 0xFFu), a1 = a0 + 1.0h, a2 = a0 + 2.0h, a3 = a0 + 3.0h, a4 = a0 + 4.0h, a5 = a0 + 5.0h, a6 = a0 + 6.0h, a7 = a0 + 7.0h;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; a0 += half(d0 * float(int((l0 >> 0) & 3u) - (((h0 >> 0) & 1u) ? 0 : 4))); a1 += half(d1 * float(int((l1 >> 0) & 3u) - (((h1 >> 0) & 1u) ? 0 : 4))); a2 += half(d2 * float(int((l2 >> 0) & 3u) - (((h2 >> 0) & 1u) ? 0 : 4))); a3 += half(d3 * float(int((l3 >> 0) & 3u) - (((h3 >> 0) & 1u) ? 0 : 4))); a4 += half(d4 * float(int((l4 >> 0) & 3u) - (((h4 >> 0) & 1u) ? 0 : 4))); a5 += half(d5 * float(int((l5 >> 0) & 3u) - (((h5 >> 0) & 1u) ? 0 : 4))); a6 += half(d6 * float(int((l6 >> 0) & 3u) - (((h6 >> 0) & 1u) ? 0 : 4))); a7 += half(d7 * float(int((l7 >> 0) & 3u) - (((h7 >> 0) & 1u) ? 0 : 4))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; a0 += half(d0 * float(int((l0 >> 2) & 3u) - (((h0 >> 1) & 1u) ? 0 : 4))); a1 += half(d1 * float(int((l1 >> 2) & 3u) - (((h1 >> 1) & 1u) ? 0 : 4))); a2 += half(d2 * float(int((l2 >> 2) & 3u) - (((h2 >> 1) & 1u) ? 0 : 4))); a3 += half(d3 * float(int((l3 >> 2) & 3u) - (((h3 >> 1) & 1u) ? 0 : 4))); a4 += half(d4 * float(int((l4 >> 2) & 3u) - (((h4 >> 1) & 1u) ? 0 : 4))); a5 += half(d5 * float(int((l5 >> 2) & 3u) - (((h5 >> 1) & 1u) ? 0 : 4))); a6 += half(d6 * float(int((l6 >> 2) & 3u) - (((h6 >> 1) & 1u) ? 0 : 4))); a7 += half(d7 * float(int((l7 >> 2) & 3u) - (((h7 >> 1) & 1u) ? 0 : 4))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; a0 += half(d0 * float(int((l0 >> 4) & 3u) - (((h0 >> 2) & 1u) ? 0 : 4))); a1 += half(d1 * float(int((l1 >> 4) & 3u) - (((h1 >> 2) & 1u) ? 0 : 4))); a2 += half(d2 * float(int((l2 >> 4) & 3u) - (((h2 >> 2) & 1u) ? 0 : 4))); a3 += half(d3 * float(int((l3 >> 4) & 3u) - (((h3 >> 2) & 1u) ? 0 : 4))); a4 += half(d4 * float(int((l4 >> 4) & 3u) - (((h4 >> 2) & 1u) ? 0 : 4))); a5 += half(d5 * float(int((l5 >> 4) & 3u) - (((h5 >> 2) & 1u) ? 0 : 4))); a6 += half(d6 * float(int((l6 >> 4) & 3u) - (((h6 >> 2) & 1u) ? 0 : 4))); a7 += half(d7 * float(int((l7 >> 4) & 3u) - (((h7 >> 2) & 1u) ? 0 : 4))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; a0 += half(d0 * float(int((l0 >> 6) & 3u) - (((h0 >> 3) & 1u) ? 0 : 4))); a1 += half(d1 * float(int((l1 >> 6) & 3u) - (((h1 >> 3) & 1u) ? 0 : 4))); a2 += half(d2 * float(int((l2 >> 6) & 3u) - (((h2 >> 3) & 1u) ? 0 : 4))); a3 += half(d3 * float(int((l3 >> 6) & 3u) - (((h3 >> 3) & 1u) ? 0 : 4))); a4 += half(d4 * float(int((l4 >> 6) & 3u) - (((h4 >> 3) & 1u) ? 0 : 4))); a5 += half(d5 * float(int((l5 >> 6) & 3u) - (((h5 >> 3) & 1u) ? 0 : 4))); a6 += half(d6 * float(int((l6 >> 6) & 3u) - (((h6 >> 3) & 1u) ? 0 : 4))); a7 += half(d7 * float(int((l7 >> 6) & 3u) - (((h7 >> 3) & 1u) ? 0 : 4))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; }
    o[t] = float(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7) + float(y0); }
// q3chain_ctl: the same chain with the bit-select replaced by an and-with-immediate
kernel void op_q3chain_ctl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint y0 = d[t] | 0x12345u, y1 = y0 + 0x1111u, y2 = y0 + 0x2222u, y3 = y0 + 0x3333u, y4 = y0 + 0x4444u, y5 = y0 + 0x5555u, y6 = y0 + 0x6666u, y7 = y0 + 0x7777u, c = d[t+1];
    uint h0 = d[t+2], h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3, h4 = h0 + 4, h5 = h0 + 5, h6 = h0 + 6, h7 = h0 + 7; uint l0 = d[t+3], l1 = l0 + 11, l2 = l0 + 22, l3 = l0 + 33, l4 = l0 + 44, l5 = l0 + 55, l6 = l0 + 66, l7 = l0 + 77;
    float d0 = as_type<float>(d[t+4] & 0x3F7FFFFFu), d1 = d0 * 1.5f, d2 = d0 * 2.5f, d3 = d0 * 3.5f, d4 = d0 * 4.5f, d5 = d0 * 5.5f, d6 = d0 * 6.5f, d7 = d0 * 7.5f; half a0 = half(d[t+5] & 0xFFu), a1 = a0 + 1.0h, a2 = a0 + 2.0h, a3 = a0 + 3.0h, a4 = a0 + 4.0h, a5 = a0 + 5.0h, a6 = a0 + 6.0h, a7 = a0 + 7.0h;
    for (uint i = 0; i < n; ++i) { uint tt = c + i; a0 += half(d0 * float(int((l0 >> 0) & 3u) - int(h0 & 4u))); a1 += half(d1 * float(int((l1 >> 0) & 3u) - int(h1 & 4u))); a2 += half(d2 * float(int((l2 >> 0) & 3u) - int(h2 & 4u))); a3 += half(d3 * float(int((l3 >> 0) & 3u) - int(h3 & 4u))); a4 += half(d4 * float(int((l4 >> 0) & 3u) - int(h4 & 4u))); a5 += half(d5 * float(int((l5 >> 0) & 3u) - int(h5 & 4u))); a6 += half(d6 * float(int((l6 >> 0) & 3u) - int(h6 & 4u))); a7 += half(d7 * float(int((l7 >> 0) & 3u) - int(h7 & 4u))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; a0 += half(d0 * float(int((l0 >> 2) & 3u) - int(h0 & 8u))); a1 += half(d1 * float(int((l1 >> 2) & 3u) - int(h1 & 8u))); a2 += half(d2 * float(int((l2 >> 2) & 3u) - int(h2 & 8u))); a3 += half(d3 * float(int((l3 >> 2) & 3u) - int(h3 & 8u))); a4 += half(d4 * float(int((l4 >> 2) & 3u) - int(h4 & 8u))); a5 += half(d5 * float(int((l5 >> 2) & 3u) - int(h5 & 8u))); a6 += half(d6 * float(int((l6 >> 2) & 3u) - int(h6 & 8u))); a7 += half(d7 * float(int((l7 >> 2) & 3u) - int(h7 & 8u))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; a0 += half(d0 * float(int((l0 >> 4) & 3u) - int(h0 & 16u))); a1 += half(d1 * float(int((l1 >> 4) & 3u) - int(h1 & 16u))); a2 += half(d2 * float(int((l2 >> 4) & 3u) - int(h2 & 16u))); a3 += half(d3 * float(int((l3 >> 4) & 3u) - int(h3 & 16u))); a4 += half(d4 * float(int((l4 >> 4) & 3u) - int(h4 & 16u))); a5 += half(d5 * float(int((l5 >> 4) & 3u) - int(h5 & 16u))); a6 += half(d6 * float(int((l6 >> 4) & 3u) - int(h6 & 16u))); a7 += half(d7 * float(int((l7 >> 4) & 3u) - int(h7 & 16u))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; a0 += half(d0 * float(int((l0 >> 6) & 3u) - int(h0 & 32u))); a1 += half(d1 * float(int((l1 >> 6) & 3u) - int(h1 & 32u))); a2 += half(d2 * float(int((l2 >> 6) & 3u) - int(h2 & 32u))); a3 += half(d3 * float(int((l3 >> 6) & 3u) - int(h3 & 32u))); a4 += half(d4 * float(int((l4 >> 6) & 3u) - int(h4 & 32u))); a5 += half(d5 * float(int((l5 >> 6) & 3u) - int(h5 & 32u))); a6 += half(d6 * float(int((l6 >> 6) & 3u) - int(h6 & 32u))); a7 += half(d7 * float(int((l7 >> 6) & 3u) - int(h7 & 32u))); h0 ^= tt; h1 ^= tt; h2 ^= tt; h3 ^= tt; h4 ^= tt; h5 ^= tt; h6 ^= tt; h7 ^= tt; l0 ^= tt; l1 ^= tt; l2 ^= tt; l3 ^= tt; l4 ^= tt; l5 ^= tt; l6 ^= tt; l7 ^= tt; }
    o[t] = float(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7) + float(y0); }

// ---- the skinny tile's skeleton (perf/kernel-perf-model.md, 2026-10-31 evening): the generic tile's k-step with the dequant replaced by
// raw bytes (= GGML_MM_SKINNY_PROBE=6), 64 threads = 2 simdgroups per threadgroup, run with the real grid (--tg 544 --threads 64) and the
// real threadgroup memory (--smem 5184 + pad) so the residency ladder is the same as the real kernel's. Per iteration: barrier, 8 half4 A
// stores per lane (64-B lane stride), B staging (2 float4 device loads, 8 f32->half rounds, 8 scalar stores at stride 8), barrier, one
// 16-B weight load (prefetch of the next slice, streamed through the data ring), 8 x (3 tile loads + 2 MMAs). Flags (0/1 literals)
// delete one part each: MMA (tiles consumed by f16 adds instead), BAR, TLD (tiles loaded once), AST (A stores -> adds), BST, STREAM
// (the raw bytes from registers instead of a load).
#define SKEL(NAME, MMA, BAR, TLD, AST, BST, STREAM) SKELR(NAME, MMA, BAR, TLD, AST, BST, STREAM, 0)
// REG > 0: the real kernel's register ladder (GGML_MM_SKINNY_REGPAD): REG floats live across the loop, touched once per 1024 iterations
#define SKELR(NAME, MMA, BAR, TLD, AST, BST, STREAM, REG) \
kernel void NAME (device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) { \
    threadgroup half * sa = sm; threadgroup half * sb = sm + 32*64; \
    const uint tg = t / 64; const short ar = tid/2, il0 = tid%2; const short bcol = tid/8, bsx = tid%8; \
    device const float4 * y4 = (device const float4 *)((device const char *) d + (bcol * 5120 * 4 + bsx * 32));   /* the real tile: every threadgroup reads the same 8 columns (160 KB) */ \
    device const char * xrow = (device const char *) d + 262144 + (tg * 81920) % (nbytes - 524288) + tid * 16;   /* the real stream: 1 KB contiguous per threadgroup k-step, 80 KB per threadgroup row block */ \
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8>(0.f), mc1 = make_filled_simdgroup_matrix<float, 8>(0.f); \
    simdgroup_half8x8 ma0, ma1, mb; half acc = 0.0h; \
    uint4 raw = *(device const uint4 *) xrow; \
    float rp[64]; for (short j = 0; j < REG; ++j) { rp[j] = float(d[(t + 7 * j) & 1023]); } \
    for (uint i = 0; i < n; ++i) { \
        if (REG && (i & 1023) == 0) { for (short j = 0; j < REG; ++j) { rp[j] += float(raw.x); } } \
        if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (AST) { threadgroup half4 * pa = (threadgroup half4 *)(sa + ar*64 + 32*il0); \
            pa[0] = as_type<half4>(raw.xy); pa[1] = as_type<half4>(raw.zw); pa[2] = as_type<half4>(raw.xy); pa[3] = as_type<half4>(raw.zw); \
            pa[4] = as_type<half4>(raw.xy); pa[5] = as_type<half4>(raw.zw); pa[6] = as_type<half4>(raw.xy); pa[7] = as_type<half4>(raw.zw); } \
        else { const half4 s_ = as_type<half4>(raw.xy) + as_type<half4>(raw.zw); acc += s_[0] + s_[1] + s_[2] + s_[3]; } \
        if (BST) { const float4 v0 = y4[0]; const float4 v1 = y4[1]; threadgroup half * sbp = sb + (8*bsx)*8 + tid/8; \
            sbp[0*8] = (half) v0.x; sbp[1*8] = (half) v0.y; sbp[2*8] = (half) v0.z; sbp[3*8] = (half) v0.w; \
            sbp[4*8] = (half) v1.x; sbp[5*8] = (half) v1.y; sbp[6*8] = (half) v1.z; sbp[7*8] = (half) v1.w; y4 += 16; } \
        if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (STREAM) { raw = *(device const uint4 *)(xrow + ((i + 1) % 80) * 1024); } else { raw.x += i; } \
        threadgroup const half * lsma = sa + 16*sg*64; \
        for (short ik = 0; ik < 8; ik++) { \
            simdgroup_barrier(mem_flags::mem_none); \
            if (TLD || i == 0) { simdgroup_load(ma0, lsma + 8*ik, 64, 0, false); simdgroup_load(ma1, lsma + 8*64 + 8*ik, 64, 0, false); simdgroup_load(mb, sb + 8*ik*8, 8, 0, false); } \
            simdgroup_barrier(mem_flags::mem_none); \
            if (MMA) { simdgroup_multiply_accumulate(mc0, ma0, mb, mc0); simdgroup_multiply_accumulate(mc1, ma1, mb, mc1); } \
            else { acc += ma0.thread_elements()[0] + ma0.thread_elements()[1] + ma1.thread_elements()[0] + ma1.thread_elements()[1] + mb.thread_elements()[0] + mb.thread_elements()[1]; } \
        } \
    } \
    float rs = 0.f; for (short j = 0; j < REG; ++j) { rs += rp[j]; } \
    o[t] = mc0.thread_elements()[0] + mc0.thread_elements()[1] + mc1.thread_elements()[0] + mc1.thread_elements()[1] + float(acc) + rs; }
SKEL(skel_full,     1, 1, 1, 1, 1, 1)
SKEL(skel_nostream, 1, 1, 1, 1, 1, 0)
SKEL(skel_nomma,    0, 1, 1, 1, 1, 1)
SKEL(skel_nobar,    1, 0, 1, 1, 1, 1)
SKEL(skel_notld,    1, 1, 0, 1, 1, 1)
SKEL(skel_noast,    1, 1, 1, 0, 1, 1)
SKEL(skel_nobst,    1, 1, 1, 1, 0, 1)
SKEL(skel_mmaonly,  1, 0, 1, 0, 0, 0)
SKEL(skel_nomma_nobar, 0, 0, 1, 1, 1, 1)
SKELR(skel_r16, 1, 1, 1, 1, 1, 1, 16)
SKELR(skel_r32, 1, 1, 1, 1, 1, 1, 32)
SKELR(skel_r48, 1, 1, 1, 1, 1, 1, 48)
SKELR(skel_r64, 1, 1, 1, 1, 1, 1, 64)

// ---- the skeleton plus the q3_K dequant (32 elements per lane per k-step from the 16 raw bytes: shift, bit-select, sub, int->float,
// f32 mul to half; the next slice dequantized after the second barrier and stored at the top of the next iteration, as the real tile does)
#define Q3DEQ(W, LO, HI, D) { W[0] = (D) * float(int(((LO) >> 0) & 3) - (((HI) >> 0) & 1 ? 0 : 4)); W[1] = (D) * float(int(((LO) >> 2) & 3) - (((HI) >> 1) & 1 ? 0 : 4)); \
    W[2] = (D) * float(int(((LO) >> 4) & 3) - (((HI) >> 2) & 1 ? 0 : 4)); W[3] = (D) * float(int(((LO) >> 6) & 3) - (((HI) >> 3) & 1 ? 0 : 4)); \
    W[4] = (D) * float(int(((LO) >> 8) & 3) - (((HI) >> 4) & 1 ? 0 : 4)); W[5] = (D) * float(int(((LO) >> 10) & 3) - (((HI) >> 5) & 1 ? 0 : 4)); \
    W[6] = (D) * float(int(((LO) >> 12) & 3) - (((HI) >> 6) & 1 ? 0 : 4)); W[7] = (D) * float(int(((LO) >> 14) & 3) - (((HI) >> 7) & 1 ? 0 : 4)); }
#define SKELD(NAME, MMA, BAR, STREAM) \
kernel void NAME (device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) { \
    threadgroup half * sa = sm; threadgroup half * sb = sm + 32*64; \
    const uint tg = t / 64; const short ar = tid/2, il0 = tid%2; const short bcol = tid/8, bsx = tid%8; \
    device const float4 * y4 = (device const float4 *)((device const char *) d + (bcol * 5120 * 4 + bsx * 32)); \
    device const char * xrow = (device const char *) d + 262144 + (tg * 81920) % (nbytes - 524288) + tid * 16; \
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8>(0.f), mc1 = make_filled_simdgroup_matrix<float, 8>(0.f); \
    simdgroup_half8x8 ma0, ma1, mb; half acc = 0.0h; \
    uint4 raw = *(device const uint4 *) xrow; half4 ta[8]; \
    { float w[8]; const float dd = as_type<float>((raw.z & 0x007FFFFFu) | 0x3C000000u); \
      Q3DEQ(w, raw.x & 0xFFFFu, raw.w, dd); ta[0] = half4(w[0], w[1], w[2], w[3]); ta[1] = half4(w[4], w[5], w[6], w[7]); \
      Q3DEQ(w, raw.x >> 16, raw.w >> 8, dd); ta[2] = half4(w[0], w[1], w[2], w[3]); ta[3] = half4(w[4], w[5], w[6], w[7]); \
      Q3DEQ(w, raw.y & 0xFFFFu, raw.w >> 16, dd); ta[4] = half4(w[0], w[1], w[2], w[3]); ta[5] = half4(w[4], w[5], w[6], w[7]); \
      Q3DEQ(w, raw.y >> 16, raw.w >> 24, dd); ta[6] = half4(w[0], w[1], w[2], w[3]); ta[7] = half4(w[4], w[5], w[6], w[7]); } \
    for (uint i = 0; i < n; ++i) { \
        if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup); \
        { threadgroup half4 * pa = (threadgroup half4 *)(sa + ar*64 + 32*il0); \
          pa[0] = ta[0]; pa[1] = ta[1]; pa[2] = ta[2]; pa[3] = ta[3]; pa[4] = ta[4]; pa[5] = ta[5]; pa[6] = ta[6]; pa[7] = ta[7]; } \
        { const float4 v0 = y4[0]; const float4 v1 = y4[1]; threadgroup half * sbp = sb + (8*bsx)*8 + tid/8; \
          sbp[0*8] = (half) v0.x; sbp[1*8] = (half) v0.y; sbp[2*8] = (half) v0.z; sbp[3*8] = (half) v0.w; \
          sbp[4*8] = (half) v1.x; sbp[5*8] = (half) v1.y; sbp[6*8] = (half) v1.z; sbp[7*8] = (half) v1.w; y4 += 16; } \
        if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (STREAM) { raw = *(device const uint4 *)(xrow + ((i + 1) % 80) * 1024); } else { raw.x += i; raw.w ^= i; } \
        { float w[8]; const float dd = as_type<float>((raw.z & 0x007FFFFFu) | 0x3C000000u); \
          Q3DEQ(w, raw.x & 0xFFFFu, raw.w, dd); ta[0] = half4(w[0], w[1], w[2], w[3]); ta[1] = half4(w[4], w[5], w[6], w[7]); \
          Q3DEQ(w, raw.x >> 16, raw.w >> 8, dd); ta[2] = half4(w[0], w[1], w[2], w[3]); ta[3] = half4(w[4], w[5], w[6], w[7]); \
          Q3DEQ(w, raw.y & 0xFFFFu, raw.w >> 16, dd); ta[4] = half4(w[0], w[1], w[2], w[3]); ta[5] = half4(w[4], w[5], w[6], w[7]); \
          Q3DEQ(w, raw.y >> 16, raw.w >> 24, dd); ta[6] = half4(w[0], w[1], w[2], w[3]); ta[7] = half4(w[4], w[5], w[6], w[7]); } \
        threadgroup const half * lsma = sa + 16*sg*64; \
        for (short ik = 0; ik < 8; ik++) { \
            simdgroup_barrier(mem_flags::mem_none); \
            simdgroup_load(ma0, lsma + 8*ik, 64, 0, false); simdgroup_load(ma1, lsma + 8*64 + 8*ik, 64, 0, false); simdgroup_load(mb, sb + 8*ik*8, 8, 0, false); \
            simdgroup_barrier(mem_flags::mem_none); \
            if (MMA) { simdgroup_multiply_accumulate(mc0, ma0, mb, mc0); simdgroup_multiply_accumulate(mc1, ma1, mb, mc1); } \
            else { acc += ma0.thread_elements()[0] + ma0.thread_elements()[1] + ma1.thread_elements()[0] + ma1.thread_elements()[1] + mb.thread_elements()[0] + mb.thread_elements()[1]; } \
        } \
    } \
    o[t] = mc0.thread_elements()[0] + mc0.thread_elements()[1] + mc1.thread_elements()[0] + mc1.thread_elements()[1] + float(acc); }
SKELD(skel_deq,          1, 1, 1)
SKELD(skel_deq_nostream, 1, 1, 0)
SKELD(skel_deq_nomma,    0, 1, 1)
SKELD(skel_deq_nobar,    1, 0, 1)

// int->half without the convert unit: 1024 + q is exact in half, so (0x6400 | (q & 7)) - 1028 = q - 4; then one f16 mul by the scale
#define Q3H(LO, HI, I, D) ((as_type<half>(ushort(0x6400u | ((((LO) >> (2*(I))) & 3u) | ((((HI) >> (I)) & 1u) << 2)))) - 1028.0h) * (D))
#define Q3DEQH(TA, TB, LO, HI, D) { TA = half4(Q3H(LO, HI, 0, D), Q3H(LO, HI, 1, D), Q3H(LO, HI, 2, D), Q3H(LO, HI, 3, D)); TB = half4(Q3H(LO, HI, 4, D), Q3H(LO, HI, 5, D), Q3H(LO, HI, 6, D), Q3H(LO, HI, 7, D)); }
#define SKELD2(NAME, MMA, BAR, STREAM, ACC_T, NOCVT) \
kernel void NAME (device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) { \
    threadgroup half * sa = sm; threadgroup half * sb = sm + 32*64; \
    const uint tg = t / 64; const short ar = tid/2, il0 = tid%2; const short bcol = tid/8, bsx = tid%8; \
    device const float4 * y4 = (device const float4 *)((device const char *) d + (bcol * 5120 * 4 + bsx * 32)); \
    device const char * xrow = (device const char *) d + 262144 + (tg * 81920) % (nbytes - 524288) + tid * 16; \
    simdgroup_matrix<ACC_T, 8, 8> mc0 = make_filled_simdgroup_matrix<ACC_T, 8>((ACC_T) 0), mc1 = make_filled_simdgroup_matrix<ACC_T, 8>((ACC_T) 0); \
    simdgroup_half8x8 ma0, ma1, mb; half acc = 0.0h; \
    uint4 raw = *(device const uint4 *) xrow; half4 ta[8]; \
    { float w[8]; const float dd = as_type<float>((raw.z & 0x007FFFFFu) | 0x3C000000u); \
      Q3DEQ(w, raw.x & 0xFFFFu, raw.w, dd); ta[0] = half4(w[0], w[1], w[2], w[3]); ta[1] = half4(w[4], w[5], w[6], w[7]); \
      Q3DEQ(w, raw.x >> 16, raw.w >> 8, dd); ta[2] = half4(w[0], w[1], w[2], w[3]); ta[3] = half4(w[4], w[5], w[6], w[7]); \
      Q3DEQ(w, raw.y & 0xFFFFu, raw.w >> 16, dd); ta[4] = half4(w[0], w[1], w[2], w[3]); ta[5] = half4(w[4], w[5], w[6], w[7]); \
      Q3DEQ(w, raw.y >> 16, raw.w >> 24, dd); ta[6] = half4(w[0], w[1], w[2], w[3]); ta[7] = half4(w[4], w[5], w[6], w[7]); } \
    for (uint i = 0; i < n; ++i) { \
        if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup); \
        { threadgroup half4 * pa = (threadgroup half4 *)(sa + ar*64 + 32*il0); \
          pa[0] = ta[0]; pa[1] = ta[1]; pa[2] = ta[2]; pa[3] = ta[3]; pa[4] = ta[4]; pa[5] = ta[5]; pa[6] = ta[6]; pa[7] = ta[7]; } \
        { const float4 v0 = y4[0]; const float4 v1 = y4[1]; threadgroup half * sbp = sb + (8*bsx)*8 + tid/8; \
          sbp[0*8] = (half) v0.x; sbp[1*8] = (half) v0.y; sbp[2*8] = (half) v0.z; sbp[3*8] = (half) v0.w; \
          sbp[4*8] = (half) v1.x; sbp[5*8] = (half) v1.y; sbp[6*8] = (half) v1.z; sbp[7*8] = (half) v1.w; y4 += 16; } \
        if (BAR) threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (STREAM) { raw = *(device const uint4 *)(xrow + ((i + 1) % 80) * 1024); } else { raw.x += i; raw.w ^= i; } \
        if (NOCVT) { const half dh = as_type<half>(ushort((raw.z & 0x03FFu) | 0x3C00u)); \
          Q3DEQH(ta[0], ta[1], raw.x & 0xFFFFu, raw.w, dh); Q3DEQH(ta[2], ta[3], raw.x >> 16, raw.w >> 8, dh); \
          Q3DEQH(ta[4], ta[5], raw.y & 0xFFFFu, raw.w >> 16, dh); Q3DEQH(ta[6], ta[7], raw.y >> 16, raw.w >> 24, dh); } \
        else { float w[8]; const float dd = as_type<float>((raw.z & 0x007FFFFFu) | 0x3C000000u); \
          Q3DEQ(w, raw.x & 0xFFFFu, raw.w, dd); ta[0] = half4(w[0], w[1], w[2], w[3]); ta[1] = half4(w[4], w[5], w[6], w[7]); \
          Q3DEQ(w, raw.x >> 16, raw.w >> 8, dd); ta[2] = half4(w[0], w[1], w[2], w[3]); ta[3] = half4(w[4], w[5], w[6], w[7]); \
          Q3DEQ(w, raw.y & 0xFFFFu, raw.w >> 16, dd); ta[4] = half4(w[0], w[1], w[2], w[3]); ta[5] = half4(w[4], w[5], w[6], w[7]); \
          Q3DEQ(w, raw.y >> 16, raw.w >> 24, dd); ta[6] = half4(w[0], w[1], w[2], w[3]); ta[7] = half4(w[4], w[5], w[6], w[7]); } \
        threadgroup const half * lsma = sa + 16*sg*64; \
        for (short ik = 0; ik < 8; ik++) { \
            simdgroup_barrier(mem_flags::mem_none); \
            simdgroup_load(ma0, lsma + 8*ik, 64, 0, false); simdgroup_load(ma1, lsma + 8*64 + 8*ik, 64, 0, false); simdgroup_load(mb, sb + 8*ik*8, 8, 0, false); \
            simdgroup_barrier(mem_flags::mem_none); \
            if (MMA) { simdgroup_multiply_accumulate(mc0, ma0, mb, mc0); simdgroup_multiply_accumulate(mc1, ma1, mb, mc1); } \
            else { acc += ma0.thread_elements()[0] + ma0.thread_elements()[1] + ma1.thread_elements()[0] + ma1.thread_elements()[1] + mb.thread_elements()[0] + mb.thread_elements()[1]; } \
        } \
    } \
    o[t] = float(mc0.thread_elements()[0]) + float(mc0.thread_elements()[1]) + float(mc1.thread_elements()[0]) + float(mc1.thread_elements()[1]) + float(acc); }
SKELD2(skel_deq_hacc,   1, 1, 1, half, 0)
SKELD2(skel_deq_nocvt,  1, 1, 1, float, 1)
SKELD2(skel_deq_nocvt_nomma, 0, 1, 1, float, 1)

// fmul2h: f32 multiply written to half (opcode 3328 in the q3_K tile, 32 per k-step): h += half(f * s); 32 per iteration, operands rotate
kernel void op_fmul2h(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float f0 = as_type<float>(d[t] & 0x3F7FFFFFu), f1 = f0 * 1.1f, f2 = f0 * 1.2f, f3 = f0 * 1.3f, f4 = f0 * 1.4f, f5 = f0 * 1.5f, f6 = f0 * 1.6f, f7 = f0 * 1.7f; const float s = as_type<float>(d[t+1] & 0x3F7FFFFFu); float c = as_type<float>(d[t+2] & 0x3F7FFFFFu);
    half h0 = 0.0h, h1 = 0.0h, h2 = 0.0h, h3 = 0.0h, h4 = 0.0h, h5 = 0.0h, h6 = 0.0h, h7 = 0.0h;
    for (uint i = 0; i < n; ++i) { c = as_type<float>(as_type<uint>(c) + i); h0 += half(f0 * s); h1 += half(f1 * s); h2 += half(f2 * s); h3 += half(f3 * s); h4 += half(f4 * s); h5 += half(f5 * s); h6 += half(f6 * s); h7 += half(f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); h0 += half(f0 * s); h1 += half(f1 * s); h2 += half(f2 * s); h3 += half(f3 * s); h4 += half(f4 * s); h5 += half(f5 * s); h6 += half(f6 * s); h7 += half(f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); h0 += half(f0 * s); h1 += half(f1 * s); h2 += half(f2 * s); h3 += half(f3 * s); h4 += half(f4 * s); h5 += half(f5 * s); h6 += half(f6 * s); h7 += half(f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); h0 += half(f0 * s); h1 += half(f1 * s); h2 += half(f2 * s); h3 += half(f3 * s); h4 += half(f4 * s); h5 += half(f5 * s); h6 += half(f6 * s); h7 += half(f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); }
    o[t] = float(h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7); }
// fmul2h_ctl: the same body with float accumulators (f32 mul, no half destination)
kernel void op_fmul2h_ctl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    float f0 = as_type<float>(d[t] & 0x3F7FFFFFu), f1 = f0 * 1.1f, f2 = f0 * 1.2f, f3 = f0 * 1.3f, f4 = f0 * 1.4f, f5 = f0 * 1.5f, f6 = f0 * 1.6f, f7 = f0 * 1.7f; const float s = as_type<float>(d[t+1] & 0x3F7FFFFFu); float c = as_type<float>(d[t+2] & 0x3F7FFFFFu);
    float h0 = 0.f, h1 = 0.f, h2 = 0.f, h3 = 0.f, h4 = 0.f, h5 = 0.f, h6 = 0.f, h7 = 0.f;
    for (uint i = 0; i < n; ++i) { c = as_type<float>(as_type<uint>(c) + i); h0 += (f0 * s); h1 += (f1 * s); h2 += (f2 * s); h3 += (f3 * s); h4 += (f4 * s); h5 += (f5 * s); h6 += (f6 * s); h7 += (f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); h0 += (f0 * s); h1 += (f1 * s); h2 += (f2 * s); h3 += (f3 * s); h4 += (f4 * s); h5 += (f5 * s); h6 += (f6 * s); h7 += (f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); h0 += (f0 * s); h1 += (f1 * s); h2 += (f2 * s); h3 += (f3 * s); h4 += (f4 * s); h5 += (f5 * s); h6 += (f6 * s); h7 += (f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); h0 += (f0 * s); h1 += (f1 * s); h2 += (f2 * s); h3 += (f3 * s); h4 += (f4 * s); h5 += (f5 * s); h6 += (f6 * s); h7 += (f7 * s); f0 = as_type<float>(as_type<uint>(f0) ^ as_type<uint>(c)); f1 = as_type<float>(as_type<uint>(f1) ^ as_type<uint>(c)); f2 = as_type<float>(as_type<uint>(f2) ^ as_type<uint>(c)); f3 = as_type<float>(as_type<uint>(f3) ^ as_type<uint>(c)); f4 = as_type<float>(as_type<uint>(f4) ^ as_type<uint>(c)); f5 = as_type<float>(as_type<uint>(f5) ^ as_type<uint>(c)); f6 = as_type<float>(as_type<uint>(f6) ^ as_type<uint>(c)); f7 = as_type<float>(as_type<uint>(f7) ^ as_type<uint>(c)); }
    o[t] = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7; }
// bfe16: 2-bit field extract from a ushort at an immediate offset (opcode 17168 in the q3_K tile, 33 per k-step); 32 per iteration, sources rotate
kernel void op_bfe16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    ushort l0 = ushort(d[t]), l1 = l0 + 11, l2 = l0 + 22, l3 = l0 + 33, l4 = l0 + 44, l5 = l0 + 55, l6 = l0 + 66, l7 = l0 + 77; uint y0 = d[t+1], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7; const uint c = d[t+2];
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; y0 += uint((l0 >> 0) & 3); y1 += uint((l1 >> 0) & 3); y2 += uint((l2 >> 0) & 3); y3 += uint((l3 >> 0) & 3); y4 += uint((l4 >> 0) & 3); y5 += uint((l5 >> 0) & 3); y6 += uint((l6 >> 0) & 3); y7 += uint((l7 >> 0) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += uint((l0 >> 2) & 3); y1 += uint((l1 >> 2) & 3); y2 += uint((l2 >> 2) & 3); y3 += uint((l3 >> 2) & 3); y4 += uint((l4 >> 2) & 3); y5 += uint((l5 >> 2) & 3); y6 += uint((l6 >> 2) & 3); y7 += uint((l7 >> 2) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += uint((l0 >> 4) & 3); y1 += uint((l1 >> 4) & 3); y2 += uint((l2 >> 4) & 3); y3 += uint((l3 >> 4) & 3); y4 += uint((l4 >> 4) & 3); y5 += uint((l5 >> 4) & 3); y6 += uint((l6 >> 4) & 3); y7 += uint((l7 >> 4) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += uint((l0 >> 6) & 3); y1 += uint((l1 >> 6) & 3); y2 += uint((l2 >> 6) & 3); y3 += uint((l3 >> 6) & 3); y4 += uint((l4 >> 6) & 3); y5 += uint((l5 >> 6) & 3); y6 += uint((l6 >> 6) & 3); y7 += uint((l7 >> 6) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// bfe16_ctl: the same body without the extract (y += l)
kernel void op_bfe16_ctl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    ushort l0 = ushort(d[t]), l1 = l0 + 11, l2 = l0 + 22, l3 = l0 + 33, l4 = l0 + 44, l5 = l0 + 55, l6 = l0 + 66, l7 = l0 + 77; uint y0 = d[t+1], y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7; const uint c = d[t+2];
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; y0 += uint(l0); y1 += uint(l1); y2 += uint(l2); y3 += uint(l3); y4 += uint(l4); y5 += uint(l5); y6 += uint(l6); y7 += uint(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += uint(l0); y1 += uint(l1); y2 += uint(l2); y3 += uint(l3); y4 += uint(l4); y5 += uint(l5); y6 += uint(l6); y7 += uint(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += uint(l0); y1 += uint(l1); y2 += uint(l2); y3 += uint(l3); y4 += uint(l4); y5 += uint(l5); y6 += uint(l6); y7 += uint(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += uint(l0); y1 += uint(l1); y2 += uint(l2); y3 += uint(l3); y4 += uint(l4); y5 += uint(l5); y6 += uint(l6); y7 += uint(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// ---- two opcodes the real tiles carry that no probe had priced (2026-10-31 night): the constant-table float gather of the iq4_xs tile
// (13555, 32 per k-step, an invariant load from address space 2 at a uniform 64-bit base) and the q3_K tile's 16-bit immediate extract (17168)
constexpr constant static float probe_lut16[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};
kernel void op_cgather(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint q0 = d[t], q1 = q0 * 3u + 1u, q2 = q0 * 5u + 2u, q3 = q0 * 7u + 3u, q4 = q0 * 11u + 4u, q5 = q0 * 13u + 5u, q6 = q0 * 17u + 6u, q7 = q0 * 19u + 7u; const uint c = d[t+1];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; a0 += probe_lut16[(q0 >> 0) & 15]; a1 += probe_lut16[(q1 >> 0) & 15]; a2 += probe_lut16[(q2 >> 0) & 15]; a3 += probe_lut16[(q3 >> 0) & 15]; a4 += probe_lut16[(q4 >> 0) & 15]; a5 += probe_lut16[(q5 >> 0) & 15]; a6 += probe_lut16[(q6 >> 0) & 15]; a7 += probe_lut16[(q7 >> 0) & 15]; q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; a0 += probe_lut16[(q0 >> 4) & 15]; a1 += probe_lut16[(q1 >> 4) & 15]; a2 += probe_lut16[(q2 >> 4) & 15]; a3 += probe_lut16[(q3 >> 4) & 15]; a4 += probe_lut16[(q4 >> 4) & 15]; a5 += probe_lut16[(q5 >> 4) & 15]; a6 += probe_lut16[(q6 >> 4) & 15]; a7 += probe_lut16[(q7 >> 4) & 15]; q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; a0 += probe_lut16[(q0 >> 8) & 15]; a1 += probe_lut16[(q1 >> 8) & 15]; a2 += probe_lut16[(q2 >> 8) & 15]; a3 += probe_lut16[(q3 >> 8) & 15]; a4 += probe_lut16[(q4 >> 8) & 15]; a5 += probe_lut16[(q5 >> 8) & 15]; a6 += probe_lut16[(q6 >> 8) & 15]; a7 += probe_lut16[(q7 >> 8) & 15]; q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; a0 += probe_lut16[(q0 >> 12) & 15]; a1 += probe_lut16[(q1 >> 12) & 15]; a2 += probe_lut16[(q2 >> 12) & 15]; a3 += probe_lut16[(q3 >> 12) & 15]; a4 += probe_lut16[(q4 >> 12) & 15]; a5 += probe_lut16[(q5 >> 12) & 15]; a6 += probe_lut16[(q6 >> 12) & 15]; a7 += probe_lut16[(q7 >> 12) & 15]; q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; }
    o[t] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7; }
// cgather_ctl: the same with the nibble converted to float (bfe + i2f) instead of looked up
kernel void op_cgather_ctl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    uint q0 = d[t], q1 = q0 * 3u + 1u, q2 = q0 * 5u + 2u, q3 = q0 * 7u + 3u, q4 = q0 * 11u + 4u, q5 = q0 * 13u + 5u, q6 = q0 * 17u + 6u, q7 = q0 * 19u + 7u; const uint c = d[t+1];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; a0 += float((q0 >> 0) & 15); a1 += float((q1 >> 0) & 15); a2 += float((q2 >> 0) & 15); a3 += float((q3 >> 0) & 15); a4 += float((q4 >> 0) & 15); a5 += float((q5 >> 0) & 15); a6 += float((q6 >> 0) & 15); a7 += float((q7 >> 0) & 15); q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; a0 += float((q0 >> 4) & 15); a1 += float((q1 >> 4) & 15); a2 += float((q2 >> 4) & 15); a3 += float((q3 >> 4) & 15); a4 += float((q4 >> 4) & 15); a5 += float((q5 >> 4) & 15); a6 += float((q6 >> 4) & 15); a7 += float((q7 >> 4) & 15); q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; a0 += float((q0 >> 8) & 15); a1 += float((q1 >> 8) & 15); a2 += float((q2 >> 8) & 15); a3 += float((q3 >> 8) & 15); a4 += float((q4 >> 8) & 15); a5 += float((q5 >> 8) & 15); a6 += float((q6 >> 8) & 15); a7 += float((q7 >> 8) & 15); q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; a0 += float((q0 >> 12) & 15); a1 += float((q1 >> 12) & 15); a2 += float((q2 >> 12) & 15); a3 += float((q3 >> 12) & 15); a4 += float((q4 >> 12) & 15); a5 += float((q5 >> 12) & 15); a6 += float((q6 >> 12) & 15); a7 += float((q7 >> 12) & 15); q0 ^= tt; q1 ^= tt; q2 ^= tt; q3 ^= tt; q4 ^= tt; q5 ^= tt; q6 ^= tt; q7 ^= tt; }
    o[t] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7; }
kernel void op_x16a(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    device const ushort * ds = (device const ushort *) d; ushort l0 = ds[2*t], l1 = ds[2*t+1], l2 = ds[2*t+2], l3 = ds[2*t+3], l4 = ds[2*t+4], l5 = ds[2*t+5], l6 = ds[2*t+6], l7 = ds[2*t+7]; int y0 = int(d[t+8]), y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7; const uint c = d[t+9];
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; y0 += int((l0 >> 0) & 3); y1 += int((l1 >> 0) & 3); y2 += int((l2 >> 0) & 3); y3 += int((l3 >> 0) & 3); y4 += int((l4 >> 0) & 3); y5 += int((l5 >> 0) & 3); y6 += int((l6 >> 0) & 3); y7 += int((l7 >> 0) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int((l0 >> 2) & 3); y1 += int((l1 >> 2) & 3); y2 += int((l2 >> 2) & 3); y3 += int((l3 >> 2) & 3); y4 += int((l4 >> 2) & 3); y5 += int((l5 >> 2) & 3); y6 += int((l6 >> 2) & 3); y7 += int((l7 >> 2) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int((l0 >> 4) & 3); y1 += int((l1 >> 4) & 3); y2 += int((l2 >> 4) & 3); y3 += int((l3 >> 4) & 3); y4 += int((l4 >> 4) & 3); y5 += int((l5 >> 4) & 3); y6 += int((l6 >> 4) & 3); y7 += int((l7 >> 4) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int((l0 >> 6) & 3); y1 += int((l1 >> 6) & 3); y2 += int((l2 >> 6) & 3); y3 += int((l3 >> 6) & 3); y4 += int((l4 >> 6) & 3); y5 += int((l5 >> 6) & 3); y6 += int((l6 >> 6) & 3); y7 += int((l7 >> 6) & 3); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
kernel void op_x16b(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    device const ushort * ds = (device const ushort *) d; ushort l0 = ds[2*t], l1 = ds[2*t+1], l2 = ds[2*t+2], l3 = ds[2*t+3], l4 = ds[2*t+4], l5 = ds[2*t+5], l6 = ds[2*t+6], l7 = ds[2*t+7]; int y0 = int(d[t+8]), y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7; const uint c = d[t+9];
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; y0 = y0 * 3 + (int((l0 >> 0) & 3) - 4); y1 = y1 * 3 + (int((l1 >> 0) & 3) - 4); y2 = y2 * 3 + (int((l2 >> 0) & 3) - 4); y3 = y3 * 3 + (int((l3 >> 0) & 3) - 4); y4 = y4 * 3 + (int((l4 >> 0) & 3) - 4); y5 = y5 * 3 + (int((l5 >> 0) & 3) - 4); y6 = y6 * 3 + (int((l6 >> 0) & 3) - 4); y7 = y7 * 3 + (int((l7 >> 0) & 3) - 4); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 = y0 * 3 + (int((l0 >> 2) & 3) - 4); y1 = y1 * 3 + (int((l1 >> 2) & 3) - 4); y2 = y2 * 3 + (int((l2 >> 2) & 3) - 4); y3 = y3 * 3 + (int((l3 >> 2) & 3) - 4); y4 = y4 * 3 + (int((l4 >> 2) & 3) - 4); y5 = y5 * 3 + (int((l5 >> 2) & 3) - 4); y6 = y6 * 3 + (int((l6 >> 2) & 3) - 4); y7 = y7 * 3 + (int((l7 >> 2) & 3) - 4); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 = y0 * 3 + (int((l0 >> 4) & 3) - 4); y1 = y1 * 3 + (int((l1 >> 4) & 3) - 4); y2 = y2 * 3 + (int((l2 >> 4) & 3) - 4); y3 = y3 * 3 + (int((l3 >> 4) & 3) - 4); y4 = y4 * 3 + (int((l4 >> 4) & 3) - 4); y5 = y5 * 3 + (int((l5 >> 4) & 3) - 4); y6 = y6 * 3 + (int((l6 >> 4) & 3) - 4); y7 = y7 * 3 + (int((l7 >> 4) & 3) - 4); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 = y0 * 3 + (int((l0 >> 6) & 3) - 4); y1 = y1 * 3 + (int((l1 >> 6) & 3) - 4); y2 = y2 * 3 + (int((l2 >> 6) & 3) - 4); y3 = y3 * 3 + (int((l3 >> 6) & 3) - 4); y4 = y4 * 3 + (int((l4 >> 6) & 3) - 4); y5 = y5 * 3 + (int((l5 >> 6) & 3) - 4); y6 = y6 * 3 + (int((l6 >> 6) & 3) - 4); y7 = y7 * 3 + (int((l7 >> 6) & 3) - 4); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
kernel void op_x16c(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    device const ushort * ds = (device const ushort *) d; ushort l0 = ds[2*t], l1 = ds[2*t+1], l2 = ds[2*t+2], l3 = ds[2*t+3], l4 = ds[2*t+4], l5 = ds[2*t+5], l6 = ds[2*t+6], l7 = ds[2*t+7]; int y0 = int(d[t+8]), y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7; const uint c = d[t+9];
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; y0 += int(ushort((l0 >> 0) & 3)); y1 += int(ushort((l1 >> 0) & 3)); y2 += int(ushort((l2 >> 0) & 3)); y3 += int(ushort((l3 >> 0) & 3)); y4 += int(ushort((l4 >> 0) & 3)); y5 += int(ushort((l5 >> 0) & 3)); y6 += int(ushort((l6 >> 0) & 3)); y7 += int(ushort((l7 >> 0) & 3)); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int(ushort((l0 >> 2) & 3)); y1 += int(ushort((l1 >> 2) & 3)); y2 += int(ushort((l2 >> 2) & 3)); y3 += int(ushort((l3 >> 2) & 3)); y4 += int(ushort((l4 >> 2) & 3)); y5 += int(ushort((l5 >> 2) & 3)); y6 += int(ushort((l6 >> 2) & 3)); y7 += int(ushort((l7 >> 2) & 3)); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int(ushort((l0 >> 4) & 3)); y1 += int(ushort((l1 >> 4) & 3)); y2 += int(ushort((l2 >> 4) & 3)); y3 += int(ushort((l3 >> 4) & 3)); y4 += int(ushort((l4 >> 4) & 3)); y5 += int(ushort((l5 >> 4) & 3)); y6 += int(ushort((l6 >> 4) & 3)); y7 += int(ushort((l7 >> 4) & 3)); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int(ushort((l0 >> 6) & 3)); y1 += int(ushort((l1 >> 6) & 3)); y2 += int(ushort((l2 >> 6) & 3)); y3 += int(ushort((l3 >> 6) & 3)); y4 += int(ushort((l4 >> 6) & 3)); y5 += int(ushort((l5 >> 6) & 3)); y6 += int(ushort((l6 >> 6) & 3)); y7 += int(ushort((l7 >> 6) & 3)); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }
// x16_ctl: the adds and xors without the extract
kernel void op_x16_ctl(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) {
    device const ushort * ds = (device const ushort *) d; ushort l0 = ds[2*t], l1 = ds[2*t+1], l2 = ds[2*t+2], l3 = ds[2*t+3], l4 = ds[2*t+4], l5 = ds[2*t+5], l6 = ds[2*t+6], l7 = ds[2*t+7]; int y0 = int(d[t+8]), y1 = y0 + 1, y2 = y0 + 2, y3 = y0 + 3, y4 = y0 + 4, y5 = y0 + 5, y6 = y0 + 6, y7 = y0 + 7; const uint c = d[t+9];
    for (uint i = 0; i < n; ++i) { const uint tt = c + i; y0 += int(l0); y1 += int(l1); y2 += int(l2); y3 += int(l3); y4 += int(l4); y5 += int(l5); y6 += int(l6); y7 += int(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int(l0); y1 += int(l1); y2 += int(l2); y3 += int(l3); y4 += int(l4); y5 += int(l5); y6 += int(l6); y7 += int(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int(l0); y1 += int(l1); y2 += int(l2); y3 += int(l3); y4 += int(l4); y5 += int(l5); y6 += int(l6); y7 += int(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); y0 += int(l0); y1 += int(l1); y2 += int(l2); y3 += int(l3); y4 += int(l4); y5 += int(l5); y6 += int(l6); y7 += int(l7); l0 ^= ushort(tt); l1 ^= ushort(tt); l2 ^= ushort(tt); l3 ^= ushort(tt); l4 ^= ushort(tt); l5 ^= ushort(tt); l6 ^= ushort(tt); l7 ^= ushort(tt); }
    o[t] = float(y0 ^ y1 ^ y2 ^ y3 ^ y4 ^ y5 ^ y6 ^ y7); }

// ---- the FA decode tile's PV-form MMA (opcode 2868, fa decode 2026-10-31): A = a score tile loaded from threadgroup memory
// (float 8x8 in the decode tile: 8 B per lane, stride 128), B = a register half 8x8 (the dequantized V pair per lane),
// float accumulate. Throughput form: 4 distinct tiles x 4 accumulators per iteration (16 MMAs); latency form: one chain.
#define PVLD4(M, P) simdgroup_load(M##0, P, 128, 0, false); simdgroup_load(M##1, P + 8, 128, 0, false); simdgroup_load(M##2, P + 16, 128, 0, false); simdgroup_load(M##3, P + 24, 128, 0, false);
#define PVMMA4(A, C) simdgroup_multiply_accumulate(C##0, A, b0, C##0); simdgroup_multiply_accumulate(C##1, A, b1, C##1); simdgroup_multiply_accumulate(C##2, A, b2, C##2); simdgroup_multiply_accumulate(C##3, A, b3, C##3);
kernel void mma_pvf32_regs_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    threadgroup const float * sfc = (threadgroup const float *) sm;
    simdgroup_float8x8 a0, a1, a2, a3; PVLD4(a, (sfc + 32 * (sg & 7)))
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)), b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)), b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)), b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f));
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8>(0.f), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    for (uint i = 0; i < n; ++i) { PVMMA4(a0, c0) PVMMA4(a1, c1) PVMMA4(a2, c2) PVMMA4(a3, c3) }
    threadgroup float * sf = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f;
    STF4(c0) STF4(c1) STF4(c2) STF4(c3) o[t] = acc; }
// the same with the tile RELOADED from threadgroup memory every iteration (the decode tile's pattern: 3 P tile loads per 12 MMAs)
kernel void mma_pvf32_ld_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    threadgroup const float * sfc = (threadgroup const float *) sm;
    simdgroup_float8x8 a0, a1, a2, a3;
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)), b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)), b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)), b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f));
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8>(0.f), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00, c20 = c00, c21 = c00, c22 = c00, c23 = c00, c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    for (uint i = 0; i < n; ++i) { PVLD4(a, (sfc + 32 * (i & 7))) PVMMA4(a0, c0) PVMMA4(a1, c1) PVMMA4(a2, c2) PVMMA4(a3, c3) }
    threadgroup float * sf = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); float acc = 0.f;
    STF4(c0) STF4(c1) STF4(c2) STF4(c3) o[t] = acc; }
// latency: one dependent chain of the PV-form MMA (A a float tile in registers, B a register half tile)
kernel void mma_pvf32_chain_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    threadgroup const float * sfc = (threadgroup const float *) sm;
    simdgroup_float8x8 a0; simdgroup_load(a0, sfc + 32 * (sg & 7), 128, 0, false);
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint i = 0; i < n; ++i) { R16(simdgroup_multiply_accumulate(c0, a0, b0, c0);) }
    threadgroup float * sw = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sw + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); o[t] = sw[64 * sg + (tid & 63)]; }
// the QK-form pair (opcode 2884) as a dependent chain with the same 16-per-iteration shape, for the side-by-side
kernel void mma_qk_chain_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0; simdgroup_load(a0, sm + 256 * (sg & 7), 8, 0, false);
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint i = 0; i < n; ++i) { R16(simdgroup_multiply_accumulate(c0, a0, b0, c0);) }
    threadgroup float * sw = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sw + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); o[t] = sw[64 * sg + (tid & 63)]; }
// two interleaved dependent chains (the QK loop's A A B B order vs A B A B): does the second accumulator fill the first's latency?
kernel void mma_qk_chain2_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], threadgroup half * sm [[threadgroup(0)]]) {
    FILL_TG(sm)
    simdgroup_half8x8 a0, a1; simdgroup_load(a0, sm + 256 * (sg & 7), 8, 0, false); simdgroup_load(a1, sm + 64 + 256 * (sg & 7), 8, 0, false);
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f));
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = make_filled_simdgroup_matrix<float, 8>(1.f);
    for (uint i = 0; i < n; ++i) { R8(simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a1, b0, c1);) }
    threadgroup float * sw = (threadgroup float *) sm; threadgroup_barrier(mem_flags::mem_threadgroup); simdgroup_store(c0, sw + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); float acc = sw[64 * sg + (tid & 63)];
    simdgroup_store(c1, sw + 64 * sg, 8); simdgroup_barrier(mem_flags::mem_threadgroup); o[t] = acc + sw[64 * sg + (tid & 63)]; }

// ---- register-spill pricing (fa decode 2026-10-31, owner: "60% is a lot"): the nsg 4 FA tile's chunk carries 148 stack fills,
// priced by assumption as 37 ns L1 loads. A thread-private array indexed at runtime lives on the stack (MIR: loads/stores
// `from %stack`), so these chains price a fill directly: dependent fill latency, store->fill round trip, fill throughput, and
// a real spill (160 live accumulators against a 64-accumulator control).
#define STK_FILL float arr[64]; for (uint k = 0; k < 64; ++k) arr[k] = as_type<float>(d[(t + k) & 1023]) * 1e-30f;
kernel void stack_ld_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // dependent stack loads: the next index comes from the loaded value (fma + and + load per step)
    STK_FILL float x = as_type<float>(d[t]) * 1e-30f, a = 1.0f + as_type<float>(d[t+2]) * 1e-30f;
    LOOP(R16(x = fma(x, a, arr[as_type<uint>(x) & 63]);)) o[t] = x; }
kernel void tgf_ld_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], threadgroup float * sm [[threadgroup(0)]]) {
    // the same chain through threadgroup memory (the control: tg load latency measured 37 ns)
    for (uint k = 0; k < 64; ++k) sm[t * 64 + k] = as_type<float>(d[(t + k) & 1023]) * 1e-30f;
    float x = as_type<float>(d[t]) * 1e-30f, a = 1.0f + as_type<float>(d[t+2]) * 1e-30f;
    LOOP(R16(x = fma(x, a, sm[t * 64 + (as_type<uint>(x) & 63)]);)) o[t] = x; }
kernel void stack_rt_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // stack store -> dependent stack load round trip (a spill followed by its fill)
    STK_FILL float x = as_type<float>(d[t]) * 1e-30f, a = 1.0f + as_type<float>(d[t+2]) * 1e-30f; uint j = t & 63;
    LOOP(R16(arr[j] = x; j = (j + (as_type<uint>(x) >> 31) + 1) & 63; x = fma(arr[(j + 63) & 63], a, 1e-30f);)) o[t] = x; }
kernel void stack_ld_indep4_u16(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    // four independent stack-load chains: the fill throughput of one simdgroup
    STK_FILL float x0 = as_type<float>(d[t]) * 1e-30f, x1 = x0 + 1e-30f, x2 = x0 + 2e-30f, x3 = x0 + 3e-30f, a = 1.0f + as_type<float>(d[t+2]) * 1e-30f;
    LOOP(x0 = fma(x0, a, arr[as_type<uint>(x0) & 63]); x1 = fma(x1, a, arr[as_type<uint>(x1) & 63]); x2 = fma(x2, a, arr[as_type<uint>(x2) & 63]); x3 = fma(x3, a, arr[as_type<uint>(x3) & 63]);
         x0 = fma(x0, a, arr[as_type<uint>(x0) & 63]); x1 = fma(x1, a, arr[as_type<uint>(x1) & 63]); x2 = fma(x2, a, arr[as_type<uint>(x2) & 63]); x3 = fma(x3, a, arr[as_type<uint>(x3) & 63]);
         x0 = fma(x0, a, arr[as_type<uint>(x0) & 63]); x1 = fma(x1, a, arr[as_type<uint>(x1) & 63]); x2 = fma(x2, a, arr[as_type<uint>(x2) & 63]); x3 = fma(x3, a, arr[as_type<uint>(x3) & 63]);
         x0 = fma(x0, a, arr[as_type<uint>(x0) & 63]); x1 = fma(x1, a, arr[as_type<uint>(x1) & 63]); x2 = fma(x2, a, arr[as_type<uint>(x2) & 63]); x3 = fma(x3, a, arr[as_type<uint>(x3) & 63]);)
    o[t] = x0 + x1 + x2 + x3; }
// a real spill: N live accumulators, every one updated per iteration (independent chains); 160 must spill, 64 fits
#define ACC_DECL(N) float acc[N]; for (uint k = 0; k < N; ++k) acc[k] = as_type<float>(d[(t + k) & 1023]) * 1e-30f;
#define ACC_STEP(N) _Pragma("clang loop unroll(full)") for (uint k = 0; k < N; ++k) acc[k] = fma(acc[k], a, b);
#define ACC_OUT(N) float s = 0.f; for (uint k = 0; k < N; ++k) s += acc[k]; o[t] = s;
kernel void spill160_u1(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f; ACC_DECL(160) LOOP(ACC_STEP(160)) ACC_OUT(160) }
kernel void spill64_u1(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f; ACC_DECL(64) LOOP(ACC_STEP(64)) ACC_OUT(64) }
kernel void spill112_u1(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    float a = 1.0f + as_type<float>(d[t+2]) * 1e-30f, b = as_type<float>(d[t+1]) * 1e-30f; ACC_DECL(112) LOOP(ACC_STEP(112)) ACC_OUT(112) }

// ---- the barrier probe (perf/kernel-perf-model.md, 2026-11-01: the FA ladder's arm 3 prices a chunk barrier at ~150 ns at one AND two
// simdgroups per port, the lockstep store->barrier->load probe above at +25..30). One threadgroup per core (--smem 26208 = the FA tile's
// footprint, --tg 20), --threads 32 / 128 / 256 = 1 / 4 / 8 simdgroups (= 0 / 1 / 2 per port). Per iteration four segments of work with
// B = 0 / 1 / 2 / 4 threadgroup barriers placed evenly (B=1: after segment 4; B=2: after 2 and 4; B=4: after each) so the slope over B
// is the price of one barrier with the work between barriers shrinking. Forms (PRE before the barrier, POST after):
//   mma  : 8 MMAs on 8 independent accumulators per segment (pipe-bound, 94 ns at one per port) - the balanced sync + drain
//   fma  : 64 FP32 FMAs on 8 chains per segment (short-latency pipe) - does the drain depend on the in-flight latency?
//   stld : tile store -> barrier -> tile load of the neighbour's slot -> 8 MMAs on it (the real producer/consumer pattern)
//   skew : mma, plus simdgroup 0 alone does 32 extra MMAs before the last barrier (arrival skew of one simdgroup per threadgroup)
//   dld  : a DRAM pointer-chase load issued at the top of each segment, consumed one iteration later (hidden at B=0 if nothing drains
//          outstanding device loads at a barrier) - does threadgroup_barrier(mem_threadgroup) wait for device loads?
#define BMMA8(A) simdgroup_multiply_accumulate(c0, A, b0, c0); simdgroup_multiply_accumulate(c1, A, b1, c1); simdgroup_multiply_accumulate(c2, A, b2, c2); simdgroup_multiply_accumulate(c3, A, b3, c3); \
    simdgroup_multiply_accumulate(c4, A, b0, c4); simdgroup_multiply_accumulate(c5, A, b1, c5); simdgroup_multiply_accumulate(c6, A, b2, c6); simdgroup_multiply_accumulate(c7, A, b3, c7);
#define BFMA8 f0 = fma(f0, fa, fb); f1 = fma(f1, fa, fb); f2 = fma(f2, fa, fb); f3 = fma(f3, fa, fb); f4 = fma(f4, fa, fb); f5 = fma(f5, fa, fb); f6 = fma(f6, fa, fb); f7 = fma(f7, fa, fb);
#define BFMA64 R8(BFMA8)
#define BBAR(F) if (F) threadgroup_barrier(mem_flags::mem_threadgroup);
#define BNONE
#define BSTORE simdgroup_store(c0, sw + 64 * sg, 8);
#define BLOADMMA simdgroup_load(a1, sw + 64 * nxt, 8, 0, false); BMMA8(a1)
#define BSKEW if (sg == 0) { BMMA8(a0) BMMA8(a0) BMMA8(a0) BMMA8(a0) }
#define BDLD(X) X = d[X];
#define BARK(NAME, B, PRE0, PRE1, PRE2, PRE3, POST) \
kernel void NAME (device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) { \
    FILL_TG(sm) \
    threadgroup float * sw = (threadgroup float *) (sm + 4096); const uint nsg = tpg / 32; const uint nxt = (sg + 1) % nsg; \
    simdgroup_half8x8 a0; simdgroup_load(a0, sm + 256 * (sg & 7), 8, 0, false); simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8>(0.f); \
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)), b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)), b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)), b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f)); \
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0; \
    float f0 = as_type<float>(d[t+8]) * 1e-30f, f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f, f4 = f0 + 4.f, f5 = f0 + 5.f, f6 = f0 + 6.f, f7 = f0 + 7.f; \
    const float fa = as_type<float>(d[t+16] & 0x3F7FFFFFu), fb = as_type<float>(d[t+17] & 0x3F7FFFFFu); \
    uint x0 = d[t], x1 = d[t + 1024], x2 = d[t + 2048], x3 = d[t + 3072]; \
    for (uint i = 0; i < n; ++i) { \
        PRE0 BBAR(B >= 4) POST   PRE1 BBAR(B >= 2) POST   PRE2 BBAR(B >= 4) POST   PRE3 BBAR(B >= 1) POST } \
    o[t] = c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1] + c4.thread_elements()[0] + c5.thread_elements()[1] + c6.thread_elements()[0] + c7.thread_elements()[1] \
         + f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + float(x0 ^ x1 ^ x2 ^ x3) + a1.thread_elements()[0]; }
#define BTST(S) sw[640 + 32 * (S) + tid] = float(i);   /* one scalar store per segment: without a threadgroup-memory op between them the compiler merges the barriers into one (mir-check) */
#define BARK_SET(B) \
BARK(bar_mma_b##B,  B, BTST(0), BTST(1), BTST(2), BTST(3), BMMA8(a0)) \
BARK(bar_fma_b##B,  B, BTST(0), BTST(1), BTST(2), BTST(3), BFMA64) \
BARK(bar_stld_b##B, B, BSTORE, BSTORE, BSTORE, BSTORE, BLOADMMA) \
BARK(bar_skew_b##B, B, BTST(0), BTST(1), BTST(2), BTST(3) BSKEW, BMMA8(a0)) \
BARK(bar_dld_b##B,  B, BTST(0) BDLD(x0), BTST(1) BDLD(x1), BTST(2) BDLD(x2), BTST(3) BDLD(x3), BMMA8(a0))
BARK_SET(0)
BARK_SET(1)
BARK_SET(2)
BARK_SET(4)

// ---- the stream probe (perf/kernel-perf-model.md, 2026-11-01): what does a device load cost the core? The FA decode simulator fits
// both residencies and the ladder with ONE rule - each 8-byte-per-lane device load (256 B per simdgroup) holds a core-wide memory unit
// for ~4 ns, no DRAM-miss term at all (the consumers sit 27-110 instructions behind). The probe reproduces the tile's load SHAPE
// (turbo4_chunk_bytes_w): a load instruction reads 8 rows (lane row = lane/4) at the 132-B Turbo4 row stride, the four lanes of a row
// the same 8-byte slice (4-way duplication), so one instruction touches 8 x 8 B over ~9 lines; four slices k=0..3 walk 32 B of the
// row, four row groups cover 32 rows: 16 loads per iteration per simdgroup, simdgroups on distinct rows, rows advancing by
// nsg x 32 per iteration inside a per-threadgroup ring of --bytes/18 bytes (262144 = 14.5 KB per core: L1-ish; 1048576 = 58 KB: L2;
// 67108864 = 3.7 MB: streaming). Forms: loads only (strm_ld), + 32 MMAs on 8 accumulators (strm_ldmma, the FA mix), + 8 tile loads
// (strm_ldtld: do device loads and tile loads share the unit?). One threadgroup per core (--tg 18 --smem 26208), --threads 32 / 128 /
// 256 / 512 = 1 sg / 1 / 2 / 4 per port. The first shape tried (every lane its own row, 33 lines per instruction) is kept in
// stream-probe.txt as the 'lane-per-row' rows: 8.5 ns per load core-wide at 1/port and a same-line pile-up beyond.
#define SLDK(X, G, K) X[4 * (G) + (K)] = ushort4(*(device const packed_ushort4 *)(base + ((off + (sg * 32 + 8 * (G) + lr) * 132) & mask) + 8 * (K)));
#define SLDG(X, G) SLDK(X, G, 0) SLDK(X, G, 1) SLDK(X, G, 2) SLDK(X, G, 3)
#define SLD16(X) SLDG(X, 0) SLDG(X, 1) SLDG(X, 2) SLDG(X, 3)
#define SCONSUME(X) xs ^= X[0] ^ X[1] ^ X[2] ^ X[3] ^ X[4] ^ X[5] ^ X[6] ^ X[7] ^ X[8] ^ X[9] ^ X[10] ^ X[11] ^ X[12] ^ X[13] ^ X[14] ^ X[15];
#define STLD16 simdgroup_load(a0, sm + 64 * ((i + 0) & 15), 8, 0, false); simdgroup_load(a1, sm + 64 * ((i + 1) & 15), 8, 0, false); simdgroup_load(a2, sm + 64 * ((i + 2) & 15), 8, 0, false); simdgroup_load(a3, sm + 64 * ((i + 3) & 15), 8, 0, false); \
    simdgroup_load(a4, sm + 64 * ((i + 4) & 15), 8, 0, false); simdgroup_load(a5, sm + 64 * ((i + 5) & 15), 8, 0, false); simdgroup_load(a6, sm + 64 * ((i + 6) & 15), 8, 0, false); simdgroup_load(a7, sm + 64 * ((i + 7) & 15), 8, 0, false); \
    hs += a0.thread_elements()[0] + a1.thread_elements()[1] + a2.thread_elements()[0] + a3.thread_elements()[1] + a4.thread_elements()[0] + a5.thread_elements()[1] + a6.thread_elements()[0] + a7.thread_elements()[1];
#define STRM(NAME, MMA, TLD) \
kernel void NAME (device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) { \
    FILL_TG(sm) \
    const uint lane = tid & 31; const uint lr = lane / 4; const uint tg = t / tpg; const uint nsg = tpg / 32; \
    const uint span = 1u << (31 - clz((nbytes / 18) - 8192)); const uint mask = span - 1; const uint stride = nsg * 32 * 132;   /* power-of-two ring per threadgroup: a runtime modulo costs ~130 ALU ops per iteration */ \
    device const char * base = (device const char *) d + tg * (nbytes / 18); \
    uint off = 0; \
    simdgroup_half8x8 a0, a1, a2, a3, a4, a5, a6, a7; simdgroup_load(a0, sm, 8, 0, false); a1 = a0; a2 = a0; a3 = a0; a4 = a0; a5 = a0; a6 = a0; a7 = a0; \
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)), b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)), b2 = make_filled_simdgroup_matrix<half, 8>(half(d[t+6] & 1) * half(1e-3f)), b3 = make_filled_simdgroup_matrix<half, 8>(half(d[t+7] & 1) * half(1e-3f)); \
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0; \
    ushort4 xs = ushort4(0); half hs = 0.0h; ushort4 x[16]; \
    for (uint i = 0; i < n; ++i) { \
        SLD16(x) \
        if (MMA) { BMMA8(a0) BMMA8(a0) BMMA8(a0) BMMA8(a0) } \
        if (TLD) { STLD16 } \
        SCONSUME(x) \
        off += stride; if (off >= span) off -= span; } \
    o[t] = float(xs.x ^ xs.y ^ xs.z ^ xs.w) + float(hs) + c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1] + c4.thread_elements()[0] + c5.thread_elements()[1] + c6.thread_elements()[0] + c7.thread_elements()[1]; }
STRM(strm_ld, 0, 0)
STRM(strm_ldmma, 1, 0)
STRM(strm_ldtld, 0, 1)

// the stream's full path as the tile has it (turbo4_chunk_bytes_w + TR_PAIR_B): load -> pack the four ushorts into two words -> lane-variable
// shift (sh = 8*(lane%4)) and mask to two bytes -> half2 pair (byte*norm, byte) as an MMA operand -> 2 MMAs per load. strm_ldxmma = the real
// path; strm_xmma = the same with the words from registers (what deletion arm 6 does: bytes from the lane id); strm_ldmma above = loads +
// MMAs with no extraction. (ldxmma - xmma) = what the stream costs in the tile's structure; (ldxmma - ldmma) = the extraction chain.
#define SXTR(K) { const uint lo = (uint) x[K].x | ((uint) x[K].y << 16); const uint hi = (uint) x[K].z | ((uint) x[K].w << 16); \
    ((thread half2 &) a0.thread_elements()) = half2((half) ((lo >> sh) & 0xFF) * nrm, (half) ((hi >> sh) & 0xFF)); \
    simdgroup_multiply_accumulate(c##K, a0, b0, c##K); simdgroup_multiply_accumulate(c##K, a0, b1, c##K); }
#define SX16 SXTR(0) SXTR(1) SXTR(2) SXTR(3) SXTR(4) SXTR(5) SXTR(6) SXTR(7) SXTR(8) SXTR(9) SXTR(10) SXTR(11) SXTR(12) SXTR(13) SXTR(14) SXTR(15)
#define SREGWORDS(X) { _Pragma("clang loop unroll(full)") for (short k = 0; k < 16; ++k) { X[k] = ushort4((ushort)(lane + 5 * k + (i & 7)), (ushort)(lane * 3 + k), (ushort)(k * 7 + (i & 3)), (ushort)(lane ^ k)); } }
#define STRMX(NAME, LD) \
kernel void NAME (device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]]) { \
    FILL_TG(sm) \
    const uint lane = tid & 31; const uint lr = lane / 4; const uint tg = t / tpg; const uint nsg = tpg / 32; const uint sh = 8 * (lane % 4); \
    const uint span = 1u << (31 - clz((nbytes / 18) - 8192)); const uint mask = span - 1; const uint stride = nsg * 32 * 132; \
    device const char * base = (device const char *) d + tg * (nbytes / 18); \
    uint off = 0; const half nrm = half(d[t + 9] & 7) * half(1e-2f); \
    simdgroup_half8x8 a0; simdgroup_load(a0, sm, 8, 0, false); \
    simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+4] & 1) * half(1e-3f)), b1 = make_filled_simdgroup_matrix<half, 8>(half(d[t+5] & 1) * half(1e-3f)); \
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0, c8 = c0, c9 = c0, c10 = c0, c11 = c0, c12 = c0, c13 = c0, c14 = c0, c15 = c0; \
    ushort4 x[16]; \
    for (uint i = 0; i < n; ++i) { \
        if (LD) { SLD16(x) } else { SREGWORDS(x) } \
        SX16 \
        off += stride; if (off >= span) off -= span; } \
    o[t] = c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1] + c4.thread_elements()[0] + c5.thread_elements()[1] + c6.thread_elements()[0] + c7.thread_elements()[1] \
         + c8.thread_elements()[0] + c9.thread_elements()[1] + c10.thread_elements()[0] + c11.thread_elements()[1] + c12.thread_elements()[0] + c13.thread_elements()[1] + c14.thread_elements()[0] + c15.thread_elements()[1]; }
STRMX(strm_ldxmma, 1)
STRMX(strm_xmma, 0)

// ---- tile-load latency vs distance (2026-11-01 evening, the one-per-port residual of the FA decode model): one 8x8 half tile load per
// iteration (op 13201, the FA tile's Q^T / K operand loads) from a per-simdgroup ring of 8 tiles, N independent FP32 fmas on four chains
// between the load and its consumer (tll_alu: a half add through thread_elements; tll_mma: an MMA with the tile as A), or after the
// consumer (tll_mmaq: load, MMA, fillers - does an MMA whose A operand is still in flight block issue?; tll_alu2: load, add, fillers =
// the in-order control). Under the simulator's rules (issue blocks at a consumer whose operand is not ready) alu/mma read
// max(L, ~0.8 N) + c and mmaq/alu2 read L + 0.8 N + c; a queued MMA would make mmaq read like mma. The FA body's tile loads sit 4-12
// instructions ahead of their consumers, 0-5 other tile loads in between (nsg4-chunk.join), so N = 0..16 is the tile's range and
// N = 32..96 finds the knee (L / 0.8).
#define TLLF4 f0 = fma(f0, fa, fb); f1 = fma(f1, fa, fb); f2 = fma(f2, fa, fb); f3 = fma(f3, fa, fb);
#define TLLF16 TLLF4 TLLF4 TLLF4 TLLF4
#define TLLF0
#define TLLF32 TLLF16 TLLF16
#define TLLF64 TLLF32 TLLF32
#define TLLF96 TLLF64 TLLF32
#define TLL_SIG(NAME) kernel void NAME(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]])
#define TLL_HEAD FILL_TG(sm) simdgroup_half8x8 m0; simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f)); simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f); \
    half h = half(d[t] & 7); float fa = float(d[t+2] & 1) * 0.5f + 0.5f, fb = float(d[t+3] & 1) * 1e-3f, f0 = float(d[t+4] & 1), f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f; threadgroup const half * ring = sm + (sg & 7) * 512;
#define TLL_TAIL o[t] = float(h) + f0 + f1 + f2 + f3 + c0.thread_elements()[0] + c0.thread_elements()[1];
#define TLL_ALU h += m0.thread_elements()[0];
#define TLL_MMA simdgroup_multiply_accumulate(c0, m0, b0, c0);
#define TLL(NAME, A, B, C) TLL_SIG(NAME) { TLL_HEAD for (uint i = 0; i < n; ++i) { simdgroup_load(m0, ring + (i & 7) * 64, 8, 0, false); A B C } TLL_TAIL }
#define TLL_SET(N) TLL(tll_alu_f##N, TLLF##N, TLL_ALU, ) TLL(tll_mma_f##N, TLLF##N, TLL_MMA, ) TLL(tll_mmaq_f##N, TLL_MMA, TLLF##N, ) TLL(tll_alu2_f##N, TLL_ALU, TLLF##N, )
TLL_SET(0)
TLL_SET(16)
TLL_SET(32)
TLL_SET(64)
TLL_SET(96)

// ---- k tile loads then k x m MMAs (2026-11-01 evening, the one-per-port residual): the FA chunk's pattern - a group of independent tile
// loads from a per-simdgroup ring (16 tiles; the iteration's base advances, each load at a fixed offset from it), each feeding m MMAs into
// m accumulators (B fixed), the next group right after. At one simdgroup the in-order model with a queue-free MMA says
// T = L + k x m x 11.7 + ...; a group's latency hidden under the previous group's MMAs says T = max(L, k x m x 11.7). Forecast frozen from
// each probe's own MIR (mir2join + nstream-sim). Ledger: a tail that reads a tile the form never loads is UB and the compiler deletes the loop.
#define TLM_SIG(NAME) kernel void NAME(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]])
#define TLM_HEAD FILL_TG(sm) simdgroup_half8x8 m0, m1, m2, m3, m4, m5, m6, m7; simdgroup_half8x8 b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f)); \
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0; threadgroup const half * ring = sm + (sg & 7) * 1024;
#define TLM_TAIL o[t] = c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1];
#define TLM_LD(M, J) simdgroup_load(M, base + (J) * 64, 8, 0, false);
#define TLM_M1(M) simdgroup_multiply_accumulate(c0, M, b0, c0);
#define TLM_M2(M) simdgroup_multiply_accumulate(c0, M, b0, c0); simdgroup_multiply_accumulate(c1, M, b0, c1);
#define TLM_M4(M) simdgroup_multiply_accumulate(c0, M, b0, c0); simdgroup_multiply_accumulate(c1, M, b0, c1); simdgroup_multiply_accumulate(c2, M, b0, c2); simdgroup_multiply_accumulate(c3, M, b0, c3);
#define TLM_K1(MM) TLM_LD(m0, 0) MM(m0)
#define TLM_K2(MM) TLM_LD(m0, 0) TLM_LD(m1, 1) MM(m0) MM(m1)
#define TLM_K4(MM) TLM_LD(m0, 0) TLM_LD(m1, 1) TLM_LD(m2, 2) TLM_LD(m3, 3) MM(m0) MM(m1) MM(m2) MM(m3)
#define TLM_K8(MM) TLM_LD(m0, 0) TLM_LD(m1, 1) TLM_LD(m2, 2) TLM_LD(m3, 3) TLM_LD(m4, 4) TLM_LD(m5, 5) TLM_LD(m6, 6) TLM_LD(m7, 7) MM(m0) MM(m1) MM(m2) MM(m3) MM(m4) MM(m5) MM(m6) MM(m7)
#define TLM(K, M) TLM_SIG(tlm_k##K##_m##M) { TLM_HEAD for (uint i = 0; i < n; ++i) { threadgroup const half * base = ring + (i & 7) * 64; TLM_K##K(TLM_M##M) } TLM_TAIL }
TLM(1, 1) TLM(1, 2) TLM(1, 4)
TLM(2, 1) TLM(2, 2) TLM(2, 4)
TLM(4, 1) TLM(4, 2) TLM(4, 4)
TLM(8, 1) TLM(8, 2) TLM(8, 4)

// ---- does an MMA hold its simdgroup's issue? (2026-11-01 evening): four independent register-operand MMAs (four accumulators, A/B fixed)
// per iteration plus N independent fillers on four chains - FP32 fma (mmx_fN), INT shift/xor (mmx_iN), FP16 fma (mmx_hN). If the stream
// issues nothing during an MMA's 16 clocks, T = 4 x 11.7 + N x (filler issue) + c; if fillers dual-issue under the MMAs, T = max(46.8, N x issue) + c,
// per pipe. The FA chunk interleaves 365 MMAs with 607 INT and 382 FP32 ops per simdgroup; tll_mma's FP32 fillers after a load-waiting MMA cost 0.52-0.65 each.
#define MMX_SIG(NAME) kernel void NAME(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]])
#define MMX_HEAD simdgroup_half8x8 a0 = make_filled_simdgroup_matrix<half, 8>(half(d[t] & 1) * half(1e-3f)), b0 = make_filled_simdgroup_matrix<half, 8>(half(d[t+1] & 1) * half(1e-3f)); \
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8>(0.f), c1 = c0, c2 = c0, c3 = c0; \
    float fa = float(d[t+2] & 1) * 0.5f + 0.5f, fb = float(d[t+3] & 1) * 1e-3f, f0 = float(d[t+4] & 1), f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f; \
    uint u0 = d[t+5], u1 = d[t+6], u2 = d[t+7], u3 = d[t+8], uk = d[t+9] | 1u; half h0 = half(d[t+10] & 7), h1 = h0 + 1.0h, h2 = h0 + 2.0h, h3 = h0 + 3.0h, ha = half(d[t+11] & 1) * 0.5h + 0.5h, hb = half(d[t+12] & 1) * 1e-3h;
#define MMX_TAIL o[t] = c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1] + f0 + f1 + f2 + f3 + float(u0 ^ u1 ^ u2 ^ u3) + float(h0 + h1 + h2 + h3);
#define MMX_MMA4 simdgroup_multiply_accumulate(c0, a0, b0, c0); simdgroup_multiply_accumulate(c1, a0, b0, c1); simdgroup_multiply_accumulate(c2, a0, b0, c2); simdgroup_multiply_accumulate(c3, a0, b0, c3);
#define MMX_F4 f0 = fma(f0, fa, fb); f1 = fma(f1, fa, fb); f2 = fma(f2, fa, fb); f3 = fma(f3, fa, fb);
#define MMX_I4 u0 = (u0 >> 3) ^ uk; u1 = (u1 >> 3) ^ uk; u2 = (u2 >> 3) ^ uk; u3 = (u3 >> 3) ^ uk;
#define MMX_H4 h0 = fma(h0, ha, hb); h1 = fma(h1, ha, hb); h2 = fma(h2, ha, hb); h3 = fma(h3, ha, hb);
#define MMX_R16(X) X X X X
#define MMX_R32(X) MMX_R16(X) MMX_R16(X)
#define MMX_R64(X) MMX_R32(X) MMX_R32(X)
#define MMX(NAME, FILL) MMX_SIG(NAME) { MMX_HEAD for (uint i = 0; i < n; ++i) { MMX_MMA4 FILL } MMX_TAIL }
MMX(mmx_f0, )
MMX(mmx_f16, MMX_R16(MMX_F4)) MMX(mmx_f32, MMX_R32(MMX_F4)) MMX(mmx_f64, MMX_R64(MMX_F4))
MMX(mmx_i16, MMX_R16(MMX_I4)) MMX(mmx_i32, MMX_R32(MMX_I4)) MMX(mmx_i64, MMX_R64(MMX_I4))
MMX(mmx_h16, MMX_R16(MMX_H4)) MMX(mmx_h32, MMX_R32(MMX_H4)) MMX(mmx_h64, MMX_R64(MMX_H4))
// mmx2: the same with NON-FOLDABLE filler chains (the affine fma(h, ha, hb) and (u >> 3) ^ k chains above were composed by the compiler into
// a handful of ops; ledger): FP32 f = fma(f, f, fb), INT u = (u ^ uk) + (u >> 5) (3 ops), FP16 h = fma(h, h, hb).
#define MMX2_F4 f0 = fma(f0, f0, fb); f1 = fma(f1, f1, fb); f2 = fma(f2, f2, fb); f3 = fma(f3, f3, fb);
#define MMX2_I4 u0 = (u0 ^ uk) + (u0 >> 5); u1 = (u1 ^ uk) + (u1 >> 5); u2 = (u2 ^ uk) + (u2 >> 5); u3 = (u3 ^ uk) + (u3 >> 5);
#define MMX2_H4 h0 = fma(h0, h0, hb); h1 = fma(h1, h1, hb); h2 = fma(h2, h2, hb); h3 = fma(h3, h3, hb);
MMX(mmx2_f16, MMX_R16(MMX2_F4)) MMX(mmx2_f32, MMX_R32(MMX2_F4)) MMX(mmx2_f64, MMX_R64(MMX2_F4))
MMX(mmx2_i16, MMX_R16(MMX2_I4)) MMX(mmx2_i32, MMX_R32(MMX2_I4)) MMX(mmx2_i64, MMX_R64(MMX2_I4))
MMX(mmx2_h16, MMX_R16(MMX2_H4)) MMX(mmx2_h32, MMX_R32(MMX2_H4)) MMX(mmx2_h64, MMX_R64(MMX2_H4))

// ---- two more consumer forms for the one-per-port residual (2026-11-01 evening). (a) the FA softmax's read: a FLOAT 8x8 tile (op 13249, <2 x s32>
// per lane) loaded from a uniform threadgroup address (ulf_*: fixed per iteration modulo a 4-tile ring on the uniform path) or a register address
// (rlf_*), N fp32 fillers, then an FP32 consumer of thread_elements - the latency the sim prices at 37 on 143 of the nsg 4 body's 263 tile loads.
// (b) store forwarding: a half tile loaded then STORED to another threadgroup location in the next instruction (stf_*), N fillers after; if the store
// waits for its data at issue, T = L + N x 0.65 + c (the sim's rule); if the store is queued and completes when the load returns (--store-fwd),
// T = max(L, N x 0.65) + c. stfc_* = the control: load, N fillers, store.
#define ULF_HEAD FILL_TG(sm) simdgroup_float8x8 g0; float fa = float(d[t+2] & 1) * 0.5f + 0.5f, fb = float(d[t+3] & 1) * 1e-3f, f0 = float(d[t+4] & 1), f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f, acc = 0.f; \
    threadgroup const float * fr = (threadgroup const float *) sm + (sg & 7) * 256;
#define ULF_TAIL o[t] = acc + f0 + f1 + f2 + f3;
#define ULF(NAME, ADDR, FILL) TLL_SIG(NAME) { ULF_HEAD for (uint i = 0; i < n; ++i) { simdgroup_load(g0, ADDR, 8, 0, false); FILL acc += g0.thread_elements()[0]; } ULF_TAIL }
#define ULF_SET(N) ULF(ulf_f##N, fr + (i & 3) * 64, TLLF##N) ULF(rlf_f##N, fr + ((i * 5 + (uint) acc) & 3) * 64, TLLF##N)
ULF_SET(0) ULF_SET(16) ULF_SET(32) ULF_SET(64)
#define STF_HEAD FILL_TG(sm) simdgroup_half8x8 m0; float fa = float(d[t+2] & 1) * 0.5f + 0.5f, fb = float(d[t+3] & 1) * 1e-3f, f0 = float(d[t+4] & 1), f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f; \
    threadgroup const half * ring = sm + (sg & 7) * 1024; threadgroup half * dst = sm + (sg & 7) * 1024 + 512;
#define STF_TAIL threadgroup_barrier(mem_flags::mem_threadgroup); o[t] = f0 + f1 + f2 + f3 + float(dst[tid & 31]);
#define STF(NAME, A, B, C) TLL_SIG(NAME) { STF_HEAD for (uint i = 0; i < n; ++i) { simdgroup_load(m0, ring + (i & 7) * 64, 8, 0, false); A B C } STF_TAIL }
#define STF_ST simdgroup_store(m0, dst + (i & 7) * 64, 8, 0, false);
#define STF_SET(N) STF(stf_f##N, STF_ST, TLLF##N, ) STF(stfc_f##N, TLLF##N, STF_ST, )
STF_SET(0) STF_SET(16) STF_SET(32) STF_SET(64)

// ---- store-to-load forwarding in threadgroup memory (2026-11-01 night): the FA softmax reloads the score tile its own simdgroup just stored
// (13249 <2 x s32> loads consumed at distance 1) and the profiler charges those consumers ~0 ns, where the plain float-tile load (ulf) is 47 ns.
// stlf_same: store a float 8x8 tile, load the same address back, consume at distance 1; stlf_other: load an address nobody stored in the loop;
// stlf_same_bar / stlf_other_bar: a threadgroup barrier between the store and the load (the tile's softmax has one); stlf_same_f16: 16 fp32 fillers
// between store and load. If the load is served from the simdgroup's store queue, same ~ store + a few ns and other ~ store + 47.
#define STLF_HEAD FILL_TG(sm) simdgroup_float8x8 g0, c0 = make_filled_simdgroup_matrix<float, 8>(float(d[t] & 3) * 0.25f); float acc = 0.f, fa = float(d[t+2] & 1) * 0.5f + 0.5f, fb = float(d[t+3] & 1) * 1e-3f, f0 = float(d[t+4] & 1), f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f; \
    threadgroup float * p = (threadgroup float *) sm + (sg & 7) * 512; threadgroup const float * q = p + 256;
#define STLF_TAIL o[t] = acc + f0 + f1 + f2 + f3;
#define STLF(NAME, MID, LDADDR) TLL_SIG(NAME) { STLF_HEAD for (uint i = 0; i < n; ++i) { simdgroup_store(c0, p + (i & 3) * 64, 8, 0, false); MID simdgroup_load(g0, LDADDR, 8, 0, false); acc += g0.thread_elements()[0]; ((thread float2 &) c0.thread_elements()).x += 1.0f; } STLF_TAIL }
STLF(stlf_same, , p + (i & 3) * 64)
STLF(stlf_other, , q + (i & 3) * 64)
STLF(stlf_same_bar, threadgroup_barrier(mem_flags::mem_threadgroup);, p + (i & 3) * 64)
STLF(stlf_other_bar, threadgroup_barrier(mem_flags::mem_threadgroup);, q + (i & 3) * 64)
STLF(stlf_same_f16, TLLF16, p + (i & 3) * 64)
STLF(stlf_other_f16, TLLF16, q + (i & 3) * 64)

// ---- step 2 of the MMA port-hold attack (2026-11-01 night, perf/kernel-perf-model.md): do MEMORY-class instructions issue during an MMA's
// 16 clocks? mmx2 (ALU fillers at 1-4 per port) said: FP32 fillers never hide (the float accumulate holds the FP32 pipe), FP16 and sparse INT
// from partner streams half-hide, the stream itself issues nothing. The skinny tiles carry 24 tile loads + 12 2-byte stores + 4-14 device loads
// per k-step. mmx3_*: four register MMAs per iteration (as mmx2) plus N memory ops at FIXED per-slot addresses (no address arithmetic, no CSE:
// a first version with ((i + k) & 7) rings was merged to 9 loads by the compiler - ledger) with FP32-add consumers at the end of the iteration
// (an FP32 add costs 0.6 ns at every residency and never hides under an MMA, mmx2 f-series).  T(mmx3) - T(mmx_f0) - N x 0.6 = the memory ops' cost.
//   mmx3_tN  : N float 8x8 tile loads, 16-tile ring per (sg % 6) region (TLD 13237)     consumer facc += g.thread_elements()[0]
//   mmx3_sN  : N 2-byte threadgroup stores of register halves, 64 B per store (TST2 14161)
//   mmx3_SN  : N simdgroup_store of the a0 half tile to 16 fixed slots (TST16 14173)
//   mmx3_dN  : N 4-byte per-lane device loads from a 4 KB L1-resident window (DLD 13555, one INT add each for the address) consumer facc += as_type<float>(v)
// bench with --bytes 65536 (MMX_HEAD seeds from d[t+12], t up to 18 x 512).
#define MX3_HEAD MMX_HEAD float facc = 0.f; threadgroup float * fr = (threadgroup float *) sm + (sg % 6) * 1024; threadgroup half * hr = sm + (sg & 7) * 1024; uint lane = tid & 31;
#define MX3_TAIL o[t] = c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1] + f0 + f1 + f2 + f3 + facc + float(hr[lane]);
MMX_SIG(mmx3_t4) { FILL_TG(sm) MX3_HEAD simdgroup_float8x8 g0; simdgroup_float8x8 g1; simdgroup_float8x8 g2; simdgroup_float8x8 g3; for (uint i = 0; i < n; ++i) { MMX_MMA4 simdgroup_load(g0, fr + 0 * 64, 8, 0, false); simdgroup_load(g1, fr + 1 * 64, 8, 0, false); simdgroup_load(g2, fr + 2 * 64, 8, 0, false); simdgroup_load(g3, fr + 3 * 64, 8, 0, false); facc += g0.thread_elements()[0]; facc += g1.thread_elements()[0]; facc += g2.thread_elements()[0]; facc += g3.thread_elements()[0]; } MX3_TAIL }
MMX_SIG(mmx3_S4) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 simdgroup_store(a0, hr + 0 * 64, 8, 0, false); simdgroup_store(a0, hr + 1 * 64, 8, 0, false); simdgroup_store(a0, hr + 2 * 64, 8, 0, false); simdgroup_store(a0, hr + 3 * 64, 8, 0, false);  } MX3_TAIL }
MMX_SIG(mmx3_t8) { FILL_TG(sm) MX3_HEAD simdgroup_float8x8 g0; simdgroup_float8x8 g1; simdgroup_float8x8 g2; simdgroup_float8x8 g3; simdgroup_float8x8 g4; simdgroup_float8x8 g5; simdgroup_float8x8 g6; simdgroup_float8x8 g7; for (uint i = 0; i < n; ++i) { MMX_MMA4 simdgroup_load(g0, fr + 0 * 64, 8, 0, false); simdgroup_load(g1, fr + 1 * 64, 8, 0, false); simdgroup_load(g2, fr + 2 * 64, 8, 0, false); simdgroup_load(g3, fr + 3 * 64, 8, 0, false); simdgroup_load(g4, fr + 4 * 64, 8, 0, false); simdgroup_load(g5, fr + 5 * 64, 8, 0, false); simdgroup_load(g6, fr + 6 * 64, 8, 0, false); simdgroup_load(g7, fr + 7 * 64, 8, 0, false); facc += g0.thread_elements()[0]; facc += g1.thread_elements()[0]; facc += g2.thread_elements()[0]; facc += g3.thread_elements()[0]; facc += g4.thread_elements()[0]; facc += g5.thread_elements()[0]; facc += g6.thread_elements()[0]; facc += g7.thread_elements()[0]; } MX3_TAIL }
MMX_SIG(mmx3_S8) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 simdgroup_store(a0, hr + 0 * 64, 8, 0, false); simdgroup_store(a0, hr + 1 * 64, 8, 0, false); simdgroup_store(a0, hr + 2 * 64, 8, 0, false); simdgroup_store(a0, hr + 3 * 64, 8, 0, false); simdgroup_store(a0, hr + 4 * 64, 8, 0, false); simdgroup_store(a0, hr + 5 * 64, 8, 0, false); simdgroup_store(a0, hr + 6 * 64, 8, 0, false); simdgroup_store(a0, hr + 7 * 64, 8, 0, false);  } MX3_TAIL }
MMX_SIG(mmx3_t16) { FILL_TG(sm) MX3_HEAD simdgroup_float8x8 g0; simdgroup_float8x8 g1; simdgroup_float8x8 g2; simdgroup_float8x8 g3; simdgroup_float8x8 g4; simdgroup_float8x8 g5; simdgroup_float8x8 g6; simdgroup_float8x8 g7; simdgroup_float8x8 g8; simdgroup_float8x8 g9; simdgroup_float8x8 g10; simdgroup_float8x8 g11; simdgroup_float8x8 g12; simdgroup_float8x8 g13; simdgroup_float8x8 g14; simdgroup_float8x8 g15; for (uint i = 0; i < n; ++i) { MMX_MMA4 simdgroup_load(g0, fr + 0 * 64, 8, 0, false); simdgroup_load(g1, fr + 1 * 64, 8, 0, false); simdgroup_load(g2, fr + 2 * 64, 8, 0, false); simdgroup_load(g3, fr + 3 * 64, 8, 0, false); simdgroup_load(g4, fr + 4 * 64, 8, 0, false); simdgroup_load(g5, fr + 5 * 64, 8, 0, false); simdgroup_load(g6, fr + 6 * 64, 8, 0, false); simdgroup_load(g7, fr + 7 * 64, 8, 0, false); simdgroup_load(g8, fr + 8 * 64, 8, 0, false); simdgroup_load(g9, fr + 9 * 64, 8, 0, false); simdgroup_load(g10, fr + 10 * 64, 8, 0, false); simdgroup_load(g11, fr + 11 * 64, 8, 0, false); simdgroup_load(g12, fr + 12 * 64, 8, 0, false); simdgroup_load(g13, fr + 13 * 64, 8, 0, false); simdgroup_load(g14, fr + 14 * 64, 8, 0, false); simdgroup_load(g15, fr + 15 * 64, 8, 0, false); facc += g0.thread_elements()[0]; facc += g1.thread_elements()[0]; facc += g2.thread_elements()[0]; facc += g3.thread_elements()[0]; facc += g4.thread_elements()[0]; facc += g5.thread_elements()[0]; facc += g6.thread_elements()[0]; facc += g7.thread_elements()[0]; facc += g8.thread_elements()[0]; facc += g9.thread_elements()[0]; facc += g10.thread_elements()[0]; facc += g11.thread_elements()[0]; facc += g12.thread_elements()[0]; facc += g13.thread_elements()[0]; facc += g14.thread_elements()[0]; facc += g15.thread_elements()[0]; } MX3_TAIL }
MMX_SIG(mmx3_S16) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 simdgroup_store(a0, hr + 0 * 64, 8, 0, false); simdgroup_store(a0, hr + 1 * 64, 8, 0, false); simdgroup_store(a0, hr + 2 * 64, 8, 0, false); simdgroup_store(a0, hr + 3 * 64, 8, 0, false); simdgroup_store(a0, hr + 4 * 64, 8, 0, false); simdgroup_store(a0, hr + 5 * 64, 8, 0, false); simdgroup_store(a0, hr + 6 * 64, 8, 0, false); simdgroup_store(a0, hr + 7 * 64, 8, 0, false); simdgroup_store(a0, hr + 8 * 64, 8, 0, false); simdgroup_store(a0, hr + 9 * 64, 8, 0, false); simdgroup_store(a0, hr + 10 * 64, 8, 0, false); simdgroup_store(a0, hr + 11 * 64, 8, 0, false); simdgroup_store(a0, hr + 12 * 64, 8, 0, false); simdgroup_store(a0, hr + 13 * 64, 8, 0, false); simdgroup_store(a0, hr + 14 * 64, 8, 0, false); simdgroup_store(a0, hr + 15 * 64, 8, 0, false);  } MX3_TAIL }
MMX_SIG(mmx3_s8) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 hr[0 * 32 + lane] = h0; hr[1 * 32 + lane] = h1; hr[2 * 32 + lane] = h2; hr[3 * 32 + lane] = h3; hr[4 * 32 + lane] = h0; hr[5 * 32 + lane] = h1; hr[6 * 32 + lane] = h2; hr[7 * 32 + lane] = h3;  } MX3_TAIL }
MMX_SIG(mmx3_d8) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 { uint v = d[((0 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((1 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((2 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((3 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((4 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((5 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((6 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((7 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); }  } MX3_TAIL }
MMX_SIG(mmx3_s16) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 hr[0 * 32 + lane] = h0; hr[1 * 32 + lane] = h1; hr[2 * 32 + lane] = h2; hr[3 * 32 + lane] = h3; hr[4 * 32 + lane] = h0; hr[5 * 32 + lane] = h1; hr[6 * 32 + lane] = h2; hr[7 * 32 + lane] = h3; hr[8 * 32 + lane] = h0; hr[9 * 32 + lane] = h1; hr[10 * 32 + lane] = h2; hr[11 * 32 + lane] = h3; hr[12 * 32 + lane] = h0; hr[13 * 32 + lane] = h1; hr[14 * 32 + lane] = h2; hr[15 * 32 + lane] = h3;  } MX3_TAIL }
MMX_SIG(mmx3_d16) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 { uint v = d[((0 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((1 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((2 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((3 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((4 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((5 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((6 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((7 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((8 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((9 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((10 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((11 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((12 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((13 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((14 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((15 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); }  } MX3_TAIL }
MMX_SIG(mmx3_s32) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 hr[0 * 32 + lane] = h0; hr[1 * 32 + lane] = h1; hr[2 * 32 + lane] = h2; hr[3 * 32 + lane] = h3; hr[4 * 32 + lane] = h0; hr[5 * 32 + lane] = h1; hr[6 * 32 + lane] = h2; hr[7 * 32 + lane] = h3; hr[8 * 32 + lane] = h0; hr[9 * 32 + lane] = h1; hr[10 * 32 + lane] = h2; hr[11 * 32 + lane] = h3; hr[12 * 32 + lane] = h0; hr[13 * 32 + lane] = h1; hr[14 * 32 + lane] = h2; hr[15 * 32 + lane] = h3; hr[16 * 32 + lane] = h0; hr[17 * 32 + lane] = h1; hr[18 * 32 + lane] = h2; hr[19 * 32 + lane] = h3; hr[20 * 32 + lane] = h0; hr[21 * 32 + lane] = h1; hr[22 * 32 + lane] = h2; hr[23 * 32 + lane] = h3; hr[24 * 32 + lane] = h0; hr[25 * 32 + lane] = h1; hr[26 * 32 + lane] = h2; hr[27 * 32 + lane] = h3; hr[28 * 32 + lane] = h0; hr[29 * 32 + lane] = h1; hr[30 * 32 + lane] = h2; hr[31 * 32 + lane] = h3;  } MX3_TAIL }
MMX_SIG(mmx3_d32) { FILL_TG(sm) MX3_HEAD  for (uint i = 0; i < n; ++i) { MMX_MMA4 { uint v = d[((0 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((1 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((2 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((3 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((4 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((5 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((6 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((7 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((8 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((9 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((10 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((11 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((12 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((13 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((14 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((15 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((16 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((17 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((18 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((19 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((20 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((21 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((22 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((23 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((24 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((25 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((26 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((27 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((28 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((29 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((30 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); } { uint v = d[((31 * 32 + lane) + (i & 15) * 1024) & 1023]; facc += as_type<float>(v); }  } MX3_TAIL }

// ---- step 3 of the MMA port-hold attack (2026-11-01 night): HETEROGENEOUS streams on one port. The port is picked by simdgroup index with
// sgs k and k+4 sharing a port (the (sg & 4) split of the mix matrix). mmxh_X: simdgroups with (sg & 4) == 0 run the four-MMA loop (as mmx_f0),
// the others run a filler-only loop: X = i (16 x MMX2_I4 = 48 INT ops, ~35 ns alone), f (64 x MMX2_F4 = 64 fp32 fma, ~38 ns alone),
// h (64 x MMX2_H4 = 64 FP16 fma, ~38 ns alone), t (16 float tile loads + 16 fp32 add consumers). The kernel's time is the slower stream's:
// at 2/port (--threads 256) each port carries one MMA stream and one filler stream; if the filler class issues during the partner's MMAs the
// time is ~T(mmx_f0 at 1/port) = 58, if not ~58 + the filler loop's own time. mmxo_X: every simdgroup runs the filler loop (its own time, --threads 128).
#define MMXH_FILL_I MMX_R16(MMX2_I4)
#define MMXH_FILL_F MMX_R64(MMX2_F4)
#define MMXH_FILL_H MMX_R64(MMX2_H4)
#define MMXH_DECL_T simdgroup_float8x8 g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15; threadgroup float * fr = (threadgroup float *) sm + (sg % 6) * 1024; float facc = 0.f;
#define MMXH_FILL_T simdgroup_load(g0, fr + 0 * 64, 8, 0, false); simdgroup_load(g1, fr + 1 * 64, 8, 0, false); simdgroup_load(g2, fr + 2 * 64, 8, 0, false); simdgroup_load(g3, fr + 3 * 64, 8, 0, false); simdgroup_load(g4, fr + 4 * 64, 8, 0, false); simdgroup_load(g5, fr + 5 * 64, 8, 0, false); simdgroup_load(g6, fr + 6 * 64, 8, 0, false); simdgroup_load(g7, fr + 7 * 64, 8, 0, false); simdgroup_load(g8, fr + 8 * 64, 8, 0, false); simdgroup_load(g9, fr + 9 * 64, 8, 0, false); simdgroup_load(g10, fr + 10 * 64, 8, 0, false); simdgroup_load(g11, fr + 11 * 64, 8, 0, false); simdgroup_load(g12, fr + 12 * 64, 8, 0, false); simdgroup_load(g13, fr + 13 * 64, 8, 0, false); simdgroup_load(g14, fr + 14 * 64, 8, 0, false); simdgroup_load(g15, fr + 15 * 64, 8, 0, false); facc += g0.thread_elements()[0]; facc += g1.thread_elements()[0]; facc += g2.thread_elements()[0]; facc += g3.thread_elements()[0]; facc += g4.thread_elements()[0]; facc += g5.thread_elements()[0]; facc += g6.thread_elements()[0]; facc += g7.thread_elements()[0]; facc += g8.thread_elements()[0]; facc += g9.thread_elements()[0]; facc += g10.thread_elements()[0]; facc += g11.thread_elements()[0]; facc += g12.thread_elements()[0]; facc += g13.thread_elements()[0]; facc += g14.thread_elements()[0]; facc += g15.thread_elements()[0];
#define MMXH(X, DECL, TAILX) MMX_SIG(mmxh_##X) { FILL_TG(sm) MMX_HEAD DECL if (sg & 4) { for (uint i = 0; i < n; ++i) { MMXH_FILL_##X } } else { for (uint i = 0; i < n; ++i) { MMX_MMA4 } } MMX_TAIL TAILX } \
    MMX_SIG(mmxo_##X) { FILL_TG(sm) MMX_HEAD DECL for (uint i = 0; i < n; ++i) { MMXH_FILL_##X } MMX_TAIL TAILX }
MMXH(I, , ) MMXH(F, , ) MMXH(H, , ) MMXH(T, MMXH_DECL_T, o[t] += facc;)

// ---- step 3b: is the simdgroup -> port mapping fixed? mmxh_X split the classes by (sg & 4) (k and k+4 share a port if port = k % 4). mmxhM_X_m1 /
// _m2 split by (sg & 1) / (sg & 2): under port = k % 4 those put both MMA streams on ports 0,2 and both filler streams on 1,3, so the time is
// mmx_f0 at two per port (97) whatever the hold rule; if the kernel time is bimodal across dispatches for every mask, the mapping is dynamic.
#define MMXHM(X, M) MMX_SIG(mmxh_##X##_m##M) { FILL_TG(sm) MMX_HEAD if (sg & M) { for (uint i = 0; i < n; ++i) { MMXH_FILL_##X } } else { for (uint i = 0; i < n; ++i) { MMX_MMA4 } } MMX_TAIL }
MMXHM(I, 1) MMXHM(I, 2) MMXHM(H, 1) MMXHM(H, 2)

// ---- is INT slower than float? (2026-11-01 night, owner). Independent single-op streams: a ring of 8 accumulators where each step does
// a_k = a_k OP a_{k+1} (one op per chain per step, the only dependency is the previous step), 16 steps per iteration = 128 ops; no MMAs.
// rng_ia: uint add, rng_ix: uint xor, rng_is: uint (a >> 1) ^ b (two ops: 256 per iteration), rng_fa: float add, rng_fm: float fma, rng_ha: half add.
#define RNG_SIG(NAME) kernel void NAME(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]])
#define RNG_U8 uint a0 = d[t], a1 = d[t+1], a2 = d[t+2], a3 = d[t+3], a4 = d[t+4], a5 = d[t+5], a6 = d[t+6], a7 = d[t+7];
#define RNG_F8 float a0 = float(d[t] & 7), a1 = float(d[t+1] & 7), a2 = float(d[t+2] & 7), a3 = float(d[t+3] & 7), a4 = float(d[t+4] & 7), a5 = float(d[t+5] & 7), a6 = float(d[t+6] & 7), a7 = float(d[t+7] & 7), fb = float(d[t+8] & 1) * 1e-3f;
#define RNG_H8 half a0 = half(d[t] & 7), a1 = half(d[t+1] & 7), a2 = half(d[t+2] & 7), a3 = half(d[t+3] & 7), a4 = half(d[t+4] & 7), a5 = half(d[t+5] & 7), a6 = half(d[t+6] & 7), a7 = half(d[t+7] & 7);
#define RNG_STEP(OP) a0 = OP(a0, a1); a1 = OP(a1, a2); a2 = OP(a2, a3); a3 = OP(a3, a4); a4 = OP(a4, a5); a5 = OP(a5, a6); a6 = OP(a6, a7); a7 = OP(a7, a0);
#define RNG_16(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP) RNG_STEP(OP)
#define OP_IA(x, y) ((x) + (y))
#define OP_IX(x, y) ((x) ^ (y))
#define OP_IS(x, y) (((x) >> 1) ^ (y))
#define OP_FA(x, y) ((x) + (y))
#define OP_FM(x, y) fma((x), (y), fb)
#define OP_HA(x, y) ((x) + (y))
#define RNG(NAME, DECL, OP, TAIL) RNG_SIG(NAME) { DECL for (uint i = 0; i < n; ++i) { RNG_16(OP) } TAIL }
RNG(rng_ia, RNG_U8, OP_IA, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_ix, RNG_U8, OP_IX, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_is, RNG_U8, OP_IS, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_fa, RNG_F8, OP_FA, o[t] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;)
RNG(rng_fm, RNG_F8, OP_FM, o[t] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;)
RNG(rng_ha, RNG_H8, OP_HA, o[t] = float(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);)

// ---- which INT-class ops are CORE-WIDE? (2026-11-01 night). rng_is showed the immediate bfe/shift 17165 at one per clock for the whole core
// (1 sg 211 ns, one per port 358, two per port 688: 4x and 8x the per-stream work). Rings as above with other ops: rng_sl = (a << 3) ^ b,
// rng_sr = (a >> (b & 7)) ^ b (register shift), rng_cv = a + uint(float(b) * 0.5f) (int->float, fmul, float->int, add), rng_bf = extract_bits(a, 4, 8) ^ b.
#define OP_SL(x, y) (((x) << 3) ^ (y))
#define OP_SR(x, y) (((x) >> ((y) & 7u)) ^ (y))
#define OP_CV(x, y) ((x) + uint(float(y) * 0.5f))
#define OP_BF(x, y) (extract_bits((x), 4, 8) ^ (y))
RNG(rng_sl, RNG_U8, OP_SL, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_sr, RNG_U8, OP_SR, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_cv, RNG_U8, OP_CV, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_bf, RNG_U8, OP_BF, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)

// ---- the skinny tiles' FP32-class ops under an MMA (2026-11-01 night, owner: "probe the skinny"). q4_K dequant per element:
// half(dl * float(q & mask) - ml) (the k-step's 32 x op 2276 + converts); q3_K: half(d * (float(q & 7) - 4)) (32 x op 3328). Fillers: 4 chains,
// u_k += uk (per-port INT add), the expression, results accumulated in a half4 (one packed FP16 add per rep). mmxo_Q*: filler loop alone;
// mmxh_Q*: MMA stream + filler stream per port (sample single dispatches, the fast mode is the measurement); mmx2_q*: 4 MMAs + fillers in-stream.
// Forecast (frozen): if these ops are blocked by the MMA like FP32 fma (mmxh_F: 89.5 = 58 + 31), mmxh_Q fast mode = 58 + (mmxo_Q at 1/port - 11);
// if not blocked, max(58, mmxo_Q) + a few ns.
#define MMXQ_HEAD float dl = float(d[t+2] & 1) * 0.5f + 0.25f, ml = float(d[t+3] & 1) * 0.125f; half4 hs = half4(0.0h); uint uq = d[t+9] | 1u;
#define MMXQ_TAIL o[t] += float(hs.x + hs.y + hs.z + hs.w);
#define MMXQ_STEP u0 += uq; u1 += uq; u2 += uq; u3 += uq; hs += half4(half(dl * float(u0 & 15u) - ml), half(dl * float(u1 & 15u) - ml), half(dl * float(u2 & 15u) - ml), half(dl * float(u3 & 15u) - ml));
#define MMXQ3_STEP u0 += uq; u1 += uq; u2 += uq; u3 += uq; hs += half4(half(dl * (float(u0 & 7u) - 4.0f)), half(dl * (float(u1 & 7u) - 4.0f)), half(dl * (float(u2 & 7u) - 4.0f)), half(dl * (float(u3 & 7u) - 4.0f)));
#define MMXH_FILL_Q MMX_R16(MMXQ_STEP)
#define MMXH_FILL_Q3 MMX_R16(MMXQ3_STEP)
MMXH(Q, MMXQ_HEAD, MMXQ_TAIL) MMXH(Q3, MMXQ_HEAD, MMXQ_TAIL)
MMX_SIG(mmx2_q16) { MMX_HEAD MMXQ_HEAD for (uint i = 0; i < n; ++i) { MMX_MMA4 MMX_R16(MMXQ_STEP) } MMX_TAIL MMXQ_TAIL }
MMX_SIG(mmx2_q3_16) { MMX_HEAD MMXQ_HEAD for (uint i = 0; i < n; ++i) { MMX_MMA4 MMX_R16(MMXQ3_STEP) } MMX_TAIL MMXQ_TAIL }

// lighter heterogeneous form (the 16-step Q filler alone is as slow as two MMA streams, so the placement modes coincide): 8 steps.
#define MMX_R8(X) X X
#define MMXH_FILL_Q8 MMX_R8(MMXQ_STEP)
#define MMXH_FILL_Q38 MMX_R8(MMXQ3_STEP)
MMXH(Q8, MMXQ_HEAD, MMXQ_TAIL) MMXH(Q38, MMXQ_HEAD, MMXQ_TAIL)

// ---- the memory data path as a unit (2026-11-02 small hours, owner: "we can't have unknown units"). Single-class memory rings, 16 ops per
// iteration, no MMAs: dldw1/2/4 = 16 per-lane device loads of uint / uint2 / uint4 (128 / 256 / 512 B per instruction) from a 16 KB L1-resident
// window, consumer facc += as_type<float>(v.x); tldo16 = 16 float 8x8 tile loads (256 B each) with fadd consumers; tsto16 = 16 2-byte threadgroup
// stores (64 B each); tstw16 = 16 16-byte-per-lane threadgroup stores (512 B each); mixo = 8 tile loads + 8 uint4 device loads (a shared unit sums,
// separate units overlap). 1 sg vs one per port tells core-wide from per-port; the slope over 2-4 per port gives the unit's rate.
#define MEM_SIG(NAME) kernel void NAME(device const uint * d [[buffer(0)]], device float * o [[buffer(1)]], constant uint & n [[buffer(2)]], uint t [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], constant uint & nbytes [[buffer(3)]], threadgroup half * sm [[threadgroup(0)]])
#define MEM_HEAD FILL_TG(sm) float facc = 0.f; uint lane = tid & 31; threadgroup float * fr = (threadgroup float *) sm + (sg % 6) * 1024; threadgroup half * hr = sm + (sg & 7) * 1024; half h0 = half(d[t] & 7), h1 = h0 + 1.0h, h2 = h0 + 2.0h, h3 = h0 + 3.0h; float4 fv = float4(h0, h1, h2, h3);
#define MEM_TAIL o[t] = facc + float(hr[lane]) + fr[lane];

MEM_SIG(dldw1) { MEM_HEAD  for (uint i = 0; i < n; ++i) { { uint v = ((device const uint *) d)[((0 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((1 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((2 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((3 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((4 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((5 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((6 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((7 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((8 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((9 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((10 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((11 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((12 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((13 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((14 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); } { uint v = ((device const uint *) d)[((15 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v); }  } MEM_TAIL }
MEM_SIG(dldw2) { MEM_HEAD  for (uint i = 0; i < n; ++i) { { uint2 v = ((device const uint2 *) d)[((0 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((1 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((2 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((3 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((4 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((5 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((6 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((7 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((8 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((9 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((10 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((11 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((12 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((13 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((14 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint2 v = ((device const uint2 *) d)[((15 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); }  } MEM_TAIL }
MEM_SIG(dldw4) { MEM_HEAD  for (uint i = 0; i < n; ++i) { { uint4 v = ((device const uint4 *) d)[((0 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((1 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((2 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((3 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((4 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((5 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((6 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((7 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((8 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((9 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((10 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((11 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((12 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((13 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((14 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((15 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); }  } MEM_TAIL }
MEM_SIG(tldo16) { MEM_HEAD simdgroup_float8x8 g0; simdgroup_float8x8 g1; simdgroup_float8x8 g2; simdgroup_float8x8 g3; simdgroup_float8x8 g4; simdgroup_float8x8 g5; simdgroup_float8x8 g6; simdgroup_float8x8 g7; simdgroup_float8x8 g8; simdgroup_float8x8 g9; simdgroup_float8x8 g10; simdgroup_float8x8 g11; simdgroup_float8x8 g12; simdgroup_float8x8 g13; simdgroup_float8x8 g14; simdgroup_float8x8 g15; for (uint i = 0; i < n; ++i) { simdgroup_load(g0, fr + 0 * 64, 8, 0, false); simdgroup_load(g1, fr + 1 * 64, 8, 0, false); simdgroup_load(g2, fr + 2 * 64, 8, 0, false); simdgroup_load(g3, fr + 3 * 64, 8, 0, false); simdgroup_load(g4, fr + 4 * 64, 8, 0, false); simdgroup_load(g5, fr + 5 * 64, 8, 0, false); simdgroup_load(g6, fr + 6 * 64, 8, 0, false); simdgroup_load(g7, fr + 7 * 64, 8, 0, false); simdgroup_load(g8, fr + 8 * 64, 8, 0, false); simdgroup_load(g9, fr + 9 * 64, 8, 0, false); simdgroup_load(g10, fr + 10 * 64, 8, 0, false); simdgroup_load(g11, fr + 11 * 64, 8, 0, false); simdgroup_load(g12, fr + 12 * 64, 8, 0, false); simdgroup_load(g13, fr + 13 * 64, 8, 0, false); simdgroup_load(g14, fr + 14 * 64, 8, 0, false); simdgroup_load(g15, fr + 15 * 64, 8, 0, false); facc += g0.thread_elements()[0]; facc += g1.thread_elements()[0]; facc += g2.thread_elements()[0]; facc += g3.thread_elements()[0]; facc += g4.thread_elements()[0]; facc += g5.thread_elements()[0]; facc += g6.thread_elements()[0]; facc += g7.thread_elements()[0]; facc += g8.thread_elements()[0]; facc += g9.thread_elements()[0]; facc += g10.thread_elements()[0]; facc += g11.thread_elements()[0]; facc += g12.thread_elements()[0]; facc += g13.thread_elements()[0]; facc += g14.thread_elements()[0]; facc += g15.thread_elements()[0]; } MEM_TAIL }
MEM_SIG(tsto16) { MEM_HEAD  for (uint i = 0; i < n; ++i) { facc += fv.x; h0 += 1.0h; hr[0 * 32 + lane] = h0; hr[1 * 32 + lane] = h1; hr[2 * 32 + lane] = h2; hr[3 * 32 + lane] = h3; hr[4 * 32 + lane] = h0; hr[5 * 32 + lane] = h1; hr[6 * 32 + lane] = h2; hr[7 * 32 + lane] = h3; hr[8 * 32 + lane] = h0; hr[9 * 32 + lane] = h1; hr[10 * 32 + lane] = h2; hr[11 * 32 + lane] = h3; hr[12 * 32 + lane] = h0; hr[13 * 32 + lane] = h1; hr[14 * 32 + lane] = h2; hr[15 * 32 + lane] = h3;  } MEM_TAIL }
MEM_SIG(tstw16) { MEM_HEAD  for (uint i = 0; i < n; ++i) { facc += fv.x; fv.x += 1.0f; ((threadgroup float4 *) fr)[(0 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(1 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(2 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(3 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(4 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(5 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(6 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(7 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(8 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(9 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(10 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(11 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(12 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(13 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(14 * 32 + lane) & 255] = fv; ((threadgroup float4 *) fr)[(15 * 32 + lane) & 255] = fv;  } MEM_TAIL }
MEM_SIG(mixo) { MEM_HEAD simdgroup_float8x8 g0; simdgroup_float8x8 g1; simdgroup_float8x8 g2; simdgroup_float8x8 g3; simdgroup_float8x8 g4; simdgroup_float8x8 g5; simdgroup_float8x8 g6; simdgroup_float8x8 g7; for (uint i = 0; i < n; ++i) { simdgroup_load(g0, fr + 0 * 64, 8, 0, false); simdgroup_load(g1, fr + 1 * 64, 8, 0, false); simdgroup_load(g2, fr + 2 * 64, 8, 0, false); simdgroup_load(g3, fr + 3 * 64, 8, 0, false); simdgroup_load(g4, fr + 4 * 64, 8, 0, false); simdgroup_load(g5, fr + 5 * 64, 8, 0, false); simdgroup_load(g6, fr + 6 * 64, 8, 0, false); simdgroup_load(g7, fr + 7 * 64, 8, 0, false); { uint4 v = ((device const uint4 *) d)[((0 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((1 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((2 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((3 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((4 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((5 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((6 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } { uint4 v = ((device const uint4 *) d)[((7 * 32 + lane) + (i & 7) * 512) & 1023]; facc += as_type<float>(v.x); } facc += g0.thread_elements()[0]; facc += g1.thread_elements()[0]; facc += g2.thread_elements()[0]; facc += g3.thread_elements()[0]; facc += g4.thread_elements()[0]; facc += g5.thread_elements()[0]; facc += g6.thread_elements()[0]; facc += g7.thread_elements()[0]; } MEM_TAIL }

// opcode 17168 (the q3_K chain's '16-bit immediate extract', 33 per k-step, no price yet): ushort rings.
#define RNG_S8 ushort a0 = ushort(d[t]), a1 = ushort(d[t+1]), a2 = ushort(d[t+2]), a3 = ushort(d[t+3]), a4 = ushort(d[t+4]), a5 = ushort(d[t+5]), a6 = ushort(d[t+6]), a7 = ushort(d[t+7]);
#define OP_BF16(x, y) (ushort(extract_bits((x), 2, 6)) ^ (y))
#define OP_SH16(x, y) (ushort((x) >> 3) ^ (y))
RNG(rng_bf16, RNG_S8, OP_BF16, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_sh16, RNG_S8, OP_SH16, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)

// ---- store cost by lane stride (2026-11-02 small hours, second form: the first wrote 16 CONSECUTIVE halves per lane, lanes overlapped and the compiler
// vectorized them - ledger). 16 stores per iteration, store k to its own ROW (32 lanes x stride), slots rotate per iteration, loop-carried value.
//   tsts2  : 2-byte stores, lane stride 2 B   (64-B rows: 1 line per instruction)      rows 16 x 64 B, 8 slots, region (sg & 1)
//   tsts16 : 2-byte stores, lane stride 16 B  (512-B rows: 4 lines; the skinny B staging's scalar stores)   rows 16 x 512 B, 2 slots
//   tsts64 : 2-byte stores, lane stride 64 B  (2-KB rows: 16 lines)                    rows 8 x 2 KB (k & 7), 1 slot
//   tstv16 : 16-byte stores (float4), lane stride 16 B (512-B rows, contiguous: 4 lines)   rows 16 x 512 B, 2 slots
//   tstv64 : 16-byte stores, lane stride 64 B (2-KB rows: 16 lines; the skinny A staging)   rows 8 x 2 KB, 1 slot
#define TSS_HEAD float facc = 0.f; uint lane = tid & 31; half hv = half(d[t] & 7); float4 fv = float4(hv, hv + 1.0h, hv + 2.0h, hv + 3.0h);
#define TSS(NAME, BODY) MEM_SIG(NAME) { FILL_TG(sm) TSS_HEAD for (uint i = 0; i < n; ++i) { facc += float(hv); hv += 1.0h; fv.x += 1.0f; BODY } o[t] = facc + float(sm[lane]); }
TSS(tsts2, { threadgroup half * p = sm + (sg & 1) * 4096 + (i & 7) * 512 + lane; p[0 * 32] = hv; p[1 * 32] = hv; p[2 * 32] = hv; p[3 * 32] = hv; p[4 * 32] = hv; p[5 * 32] = hv; p[6 * 32] = hv; p[7 * 32] = hv; p[8 * 32] = hv; p[9 * 32] = hv; p[10 * 32] = hv; p[11 * 32] = hv; p[12 * 32] = hv; p[13 * 32] = hv; p[14 * 32] = hv; p[15 * 32] = hv; })
TSS(tsts16, { threadgroup half * p = sm + (i & 1) * 4096 + lane * 8; p[0 * 256] = hv; p[1 * 256] = hv; p[2 * 256] = hv; p[3 * 256] = hv; p[4 * 256] = hv; p[5 * 256] = hv; p[6 * 256] = hv; p[7 * 256] = hv; p[8 * 256] = hv; p[9 * 256] = hv; p[10 * 256] = hv; p[11 * 256] = hv; p[12 * 256] = hv; p[13 * 256] = hv; p[14 * 256] = hv; p[15 * 256] = hv; })
TSS(tsts64, { threadgroup half * p = sm + lane * 32; p[0 * 1024] = hv; p[1 * 1024] = hv; p[2 * 1024] = hv; p[3 * 1024] = hv; p[4 * 1024] = hv; p[5 * 1024] = hv; p[6 * 1024] = hv; p[7 * 1024] = hv;p[0 * 1024 + 1] = hv; p[1 * 1024 + 1] = hv; p[2 * 1024 + 1] = hv; p[3 * 1024 + 1] = hv; p[4 * 1024 + 1] = hv; p[5 * 1024 + 1] = hv; p[6 * 1024 + 1] = hv; p[7 * 1024 + 1] = hv; })
TSS(tstv16, { threadgroup float4 * p = (threadgroup float4 *) (sm + (i & 1) * 4096) + lane; p[0 * 32] = fv; p[1 * 32] = fv; p[2 * 32] = fv; p[3 * 32] = fv; p[4 * 32] = fv; p[5 * 32] = fv; p[6 * 32] = fv; p[7 * 32] = fv; p[8 * 32] = fv; p[9 * 32] = fv; p[10 * 32] = fv; p[11 * 32] = fv; p[12 * 32] = fv; p[13 * 32] = fv; p[14 * 32] = fv; p[15 * 32] = fv; })
TSS(tstv64, { threadgroup float4 * p = (threadgroup float4 *) sm + lane * 4; p[0 * 128] = fv; p[1 * 128] = fv; p[2 * 128] = fv; p[3 * 128] = fv; p[4 * 128] = fv; p[5 * 128] = fv; p[6 * 128] = fv; p[7 * 128] = fv;p[0 * 128 + 1] = fv; p[1 * 128 + 1] = fv; p[2 * 128 + 1] = fv; p[3 * 128 + 1] = fv; p[4 * 128 + 1] = fv; p[5 * 128 + 1] = fv; p[6 * 128 + 1] = fv; p[7 * 128 + 1] = fv; })

// ---- do store lines, load lines and the convert unit share one core-wide path? (2026-11-02 small hours). Mixed rings of 8 + 8 per iteration:
// mixSL = 8 stride-16 2-byte stores (4 lines each) + 8 float tile loads (2 lines each); mixSC = 8 stride-16 stores + 8 int->float converts (rng_cv-style,
// consumed by fadd); mixLC = 8 float tile loads + 8 converts. Halves: stores alone (tsts16 scaled), loads alone (tldo16 scaled), converts alone (rng_cv
// scaled). Shared path: time = sum of halves at 4 per port; separate units: max.
#define MIX_HEAD FILL_TG(sm) float facc = 0.f; uint lane = tid & 31; half hv = half(d[t] & 7); threadgroup float * fr = (threadgroup float *) sm + 2048 + (sg % 6) * 1024; uint u0 = d[t+5], u1 = d[t+6], u2 = d[t+7], u3 = d[t+8], uq = d[t+9] | 1u;
#define MIX_ST8 { threadgroup half * p = sm + (i & 1) * 2048 + lane * 8; p[0] = hv; p[256] = hv; p[512] = hv; p[768] = hv; p[1024] = hv; p[1280] = hv; p[1536] = hv; p[1792] = hv; }
#define MIX_LD8 simdgroup_load(g0, fr, 8, 0, false); simdgroup_load(g1, fr + 64, 8, 0, false); simdgroup_load(g2, fr + 128, 8, 0, false); simdgroup_load(g3, fr + 192, 8, 0, false); simdgroup_load(g4, fr + 256, 8, 0, false); simdgroup_load(g5, fr + 320, 8, 0, false); simdgroup_load(g6, fr + 384, 8, 0, false); simdgroup_load(g7, fr + 448, 8, 0, false); \
    facc += g0.thread_elements()[0] + g1.thread_elements()[0] + g2.thread_elements()[0] + g3.thread_elements()[0] + g4.thread_elements()[0] + g5.thread_elements()[0] + g6.thread_elements()[0] + g7.thread_elements()[0];
#define MIX_CV8 u0 += uq; u1 += uq; u2 += uq; u3 += uq; facc += float(u0) + float(u1) + float(u2) + float(u3); u0 += uq; u1 += uq; u2 += uq; u3 += uq; facc += float(u0) + float(u1) + float(u2) + float(u3);
#define MIX(NAME, A, B) MEM_SIG(NAME) { MIX_HEAD simdgroup_float8x8 g0, g1, g2, g3, g4, g5, g6, g7; for (uint i = 0; i < n; ++i) { facc += float(hv); hv += 1.0h; A B } o[t] = facc + float(sm[lane]) + float(u0 ^ u1 ^ u2 ^ u3); }
MIX(mixSL, MIX_ST8, MIX_LD8) MIX(mixSC, MIX_ST8, MIX_CV8) MIX(mixLC, MIX_LD8, MIX_CV8)
MIX(mixS8, MIX_ST8, ) MIX(mixL8, MIX_LD8, ) MIX(mixC8, MIX_CV8, )

// which source form compiles to opcode 17168 (the '16-bit immediate extract' of the q3_K chain)? candidate rings (uint accumulators, 128 ops/iteration):
#define OP_E1(x, y) (((x) >> 16) ^ (y))
#define OP_E2(x, y) (uint(ushort((x) >> 8)) ^ (y))
#define OP_E3(x, y) (extract_bits((x), 8, 16) ^ (y))
#define OP_E4(p, q) (uint(as_type<ushort2>(p)[1]) ^ (q))
RNG(rng_e1, RNG_U8, OP_E1, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_e2, RNG_U8, OP_E2, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_e3, RNG_U8, OP_E3, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_e4, RNG_U8, OP_E4, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)

// 17168 takes a 16-bit (half-register) source and yields 32 bits: '17168 imm, 0, $rNl, 32, shift, width'. candidates with a ushort-typed source:
#define OP_F1(p, q) (extract_bits(uint(ushort(p)), 3, 6) ^ (q))
#define OP_F2(p, q) (((uint(ushort(p)) >> 2) & 3u) ^ (q))
#define OP_F3(p, q) (extract_bits(uint(as_type<ushort2>(p)[0]), 3, 6) ^ (q))
RNG(rng_f1, RNG_U8, OP_F1, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_f2, RNG_U8, OP_F2, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
RNG(rng_f3, RNG_U8, OP_F3, o[t] = float(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);)
