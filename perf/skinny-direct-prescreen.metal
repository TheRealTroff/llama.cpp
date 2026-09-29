#include <metal_stdlib>
using namespace metal;
// perf/skinny-direct-mma.md prescreen (2026-09-30): the verify-width 6-8 skinny tile (32 rows x 8 cols x 64 K,
// 64 threads / 2 simdgroups) with the A tile dequantized straight into the simdgroup_matrix registers via
// thread_elements() instead of the dequant -> threadgroup sa -> barrier -> simdgroup_load stage.
// Standalone: plain constant args, ne12 = 1, bsp = 0 form of the B stage. S = staged control (the in-tree
// kernel_mul_mm_skinny_q4_0_soa_f32 body), D* = direct forms. Rank by text/spill/size histogram only.

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

constexpr constant int NR0 = 32;
constexpr constant int NR1 = 8;
constexpr constant int NK  = 64;

// q4_0 SoA row: [half scale x nblk][uint pack8 x 4*nblk]; a pack8 word holds 8 SEQUENTIAL k of one row as
// nibbles (nibble i = k 8p+i), so one word is exactly one 8x8 A tile's k range for the 4 lanes sharing a row.

static inline void skinny_epilogue(threadgroup char * shmem, thread simdgroup_float8x8 * mc, device char * dst,
        int r0, int r1, short nr0, short nr1, int ne0, ushort tiitg, ushort sgitg) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_all = (threadgroup float *) shmem;
    simdgroup_store(mc[0], temp_all + (16*sgitg + 0)*NR1, NR1, 0, false);
    simdgroup_store(mc[1], temp_all + (16*sgitg + 8)*NR1, NR1, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short j = tiitg; j < nr1; j += 32) {
            device float * D = (device float *) dst + r0 + (r1 + j)*ne0;
            for (short i = 0; i < nr0; ++i) {
                D[i] = temp_all[i*NR1 + j];
            }
        }
    }
}

// ---------------------------------------------------------------- S: the staged control
kernel void skinny_S(
        device const char * src0 [[buffer(0)]],
        device const char * src1 [[buffer(1)]],
        device       char * dst  [[buffer(2)]],
        constant int & ne00 [[buffer(3)]],
        constant int & ne01 [[buffer(4)]],
        constant int & ne1  [[buffer(5)]],
        constant int & nb01 [[buffer(6)]],
        constant int & nb11 [[buffer(7)]],
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + 4096);

    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;
    const short nr0 = (ne01 - r0 < NR0) ? (ne01 - r0) : NR0;
    const short nr1 = (ne1  - r1 < NR1) ? (ne1  - r1) : NR1;

    const short ar  = tiitg/2;
    const short il0 = tiitg%2;
    const short lr0 = ar < nr0 ? ar : nr0 - 1;

    const int nblk = ne00/32;
    device const char * row0 = src0 + nb01*(r0 + lr0);
    uint ib = il0;
    device const uint * packs = (device const uint *)(row0 + 2*nblk);

    // B stage: the pick's GGML_MM_SKINNY_BSPLIT=2 form - 8 threads per column, two float4 loads each
    const short bcol = (short)(tiitg/8) < nr1 ? (short)(tiitg/8) : nr1 - 1;
    const short bsx  = tiitg%8;
    device const float * y = (device const float *)(src1 + nb11*(r1 + bcol) + 4*(8*bsx));

    simdgroup_half8x8 ma[2];
    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc[2];
    mc[0] = make_filled_simdgroup_matrix<float, 8>(0.f);
    mc[1] = make_filled_simdgroup_matrix<float, 8>(0.f);

    half dh = *(device const half *)(row0 + 2*ib);
    uint q0 = packs[4*ib + 0];
    uint q1 = packs[4*ib + 1];
    uint q2 = packs[4*ib + 2];
    uint q3 = packs[4*ib + 3];
    ib += NK/32;

    for (int loop_k = 0; loop_k < ne00; loop_k += NK) {
        half4x4 ta0;
        half4x4 ta1;
        const uint4 shifts = uint4(0, 4, 8, 12);
        ta0[0] = (half4((uint4(q0)       >> shifts) & 0x0Fu) - 8.h)*dh;
        ta0[1] = (half4((uint4(q0 >> 16) >> shifts) & 0x0Fu) - 8.h)*dh;
        ta0[2] = (half4((uint4(q1)       >> shifts) & 0x0Fu) - 8.h)*dh;
        ta0[3] = (half4((uint4(q1 >> 16) >> shifts) & 0x0Fu) - 8.h)*dh;
        ta1[0] = (half4((uint4(q2)       >> shifts) & 0x0Fu) - 8.h)*dh;
        ta1[1] = (half4((uint4(q2 >> 16) >> shifts) & 0x0Fu) - 8.h)*dh;
        ta1[2] = (half4((uint4(q3)       >> shifts) & 0x0Fu) - 8.h)*dh;
        ta1[3] = (half4((uint4(q3 >> 16) >> shifts) & 0x0Fu) - 8.h)*dh;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4 * pa = (threadgroup half4 *)(sa + ar*NK + 32*il0);
        pa[0] = ta0[0]; pa[1] = ta0[1]; pa[2] = ta0[2]; pa[3] = ta0[3];
        pa[4] = ta1[0]; pa[5] = ta1[1]; pa[6] = ta1[2]; pa[7] = ta1[3];

        {
            device const float4 * y4 = (device const float4 *) y;
            const float4 v0 = y4[0];
            const float4 v1 = y4[1];
            threadgroup half * sbp = sb + (8*bsx)*NR1 + tiitg/8;
            sbp[0*NR1] = (half) v0.x; sbp[1*NR1] = (half) v0.y; sbp[2*NR1] = (half) v0.z; sbp[3*NR1] = (half) v0.w;
            sbp[4*NR1] = (half) v1.x; sbp[5*NR1] = (half) v1.y; sbp[6*NR1] = (half) v1.z; sbp[7*NR1] = (half) v1.w;
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (loop_k + NK < ne00) {
            dh = *(device const half *)(row0 + 2*ib);
            q0 = packs[4*ib + 0];
            q1 = packs[4*ib + 1];
            q2 = packs[4*ib + 2];
            q3 = packs[4*ib + 3];
            ib += NK/32;
        }

        threadgroup const half * lsma = sa + 16*sgitg*NK;
        threadgroup const half * lsmb = sb;

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(ma[0], lsma + 8*ik,        NK,  0, false);
            simdgroup_load(ma[1], lsma + 8*NK + 8*ik, NK,  0, false);
            simdgroup_load(mb,    lsmb + 8*ik*NR1,    NR1, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(mc[0], ma[0], mb, mc[0]);
            simdgroup_multiply_accumulate(mc[1], ma[1], mb, mc[1]);
        }
    }
    skinny_epilogue(shmem, mc, dst, r0, r1, nr0, nr1, ne01, tiitg, sgitg);
}

// ---------------------------------------------------------------- D: direct A forms
// Lane map (measured, perf/probe-thread-elements-half.*): a lane holds A(row = ((l>>1)&3) + 4*(l>>4),
// k = 2*(l&1) + 4*((l>>3)&1) + {0,1}) of each 8x8 tile - two adjacent nibbles of one pack8 word.
//   BDIR : 0 = B staged through sb as the control (two barriers per slice), 1 = sb double-buffered (one
//          barrier per slice), 2 = B read straight from src1 into mb.thread_elements() (no shmem, no barrier)
//   WIDE : 1 = one uint4 load per lane per 32-k block (needs 16 B alignment: ne00 % 256 == 0), 0 = 4 uint loads
//   PF   : 1 = prefetch the next block's words before the MMAs (the staged kernel's pattern), 0 = plain
//   TAB  : 1 = 256-entry constant half2 table for the nibble pair, 0 = arithmetic (half2(nib) - 8) * d
constant half2 q4_pairs[256] = {
#define P4(b) half2((half)((b) & 15) - 8.h, (half)((b) >> 4) - 8.h)
#define P8(b) P4(b), P4(b+1), P4(b+2), P4(b+3), P4(b+4), P4(b+5), P4(b+6), P4(b+7)
#define P64(b) P8(b), P8(b+8), P8(b+16), P8(b+24), P8(b+32), P8(b+40), P8(b+48), P8(b+56)
    P64(0), P64(64), P64(128), P64(192)
};

template<short BDIR, short WIDE, short PF, short TAB>
static inline void skinny_direct_impl(
        device const char * src0, device const char * src1, device char * dst,
        int ne00, int ne01, int ne1, int nb01, int nb11,
        threadgroup char * shmem, uint3 tgpig, ushort tiitg, ushort sgitg) {
    threadgroup half * sb = (threadgroup half *)(shmem + 4096);

    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;
    const short nr0 = (ne01 - r0 < NR0) ? (ne01 - r0) : NR0;
    const short nr1 = (ne1  - r1 < NR1) ? (ne1  - r1) : NR1;

    const ushort tiisg = tiitg%32;
    const short lr = ((tiisg >> 1) & 3) + 4*(tiisg >> 4);       // tile row of this lane
    const short lc = 2*(tiisg & 1) + 4*((tiisg >> 3) & 1);      // tile column pair of this lane
    const short sh = 4*lc;                                       // nibble-pair shift inside the pack8 word

    const short ra = 16*sgitg + lr;                              // rows of ma[0] / ma[1]
    const short rb = ra + 8;
    const short ra_c = ra < nr0 ? ra : nr0 - 1;
    const short rb_c = rb < nr0 ? rb : nr0 - 1;

    const int nblk = ne00/32;
    device const char * rowa = src0 + nb01*(r0 + ra_c);
    device const char * rowb = src0 + nb01*(r0 + rb_c);
    device const half * da = (device const half *) rowa;
    device const half * db = (device const half *) rowb;
    device const uint4 * pa4 = (device const uint4 *)(rowa + 2*nblk);
    device const uint4 * pb4 = (device const uint4 *)(rowb + 2*nblk);
    device const uint  * pa1 = (device const uint  *)(rowa + 2*nblk);
    device const uint  * pb1 = (device const uint  *)(rowb + 2*nblk);

    // B stage (BDIR 0/1): the pick's bsp=2 form, 8 threads per column x two float4 loads
    const short bcol = (short)(tiitg/8) < nr1 ? (short)(tiitg/8) : nr1 - 1;
    const short bsx  = tiitg%8;
    device const float * y = (device const float *)(src1 + nb11*(r1 + bcol) + 4*(8*bsx));
    // B direct (BDIR 2): this lane's two columns, k = 8*ik + lr
    const short c0 = lc     < nr1 ? lc     : nr1 - 1;
    const short c1 = lc + 1 < nr1 ? lc + 1 : nr1 - 1;
    device const float * y0 = (device const float *)(src1 + nb11*(r1 + c0)) + lr;
    device const float * y1 = (device const float *)(src1 + nb11*(r1 + c1)) + lr;

    simdgroup_half8x8 mb;
    simdgroup_float8x8 mc[2];
    mc[0] = make_filled_simdgroup_matrix<float, 8>(0.f);
    mc[1] = make_filled_simdgroup_matrix<float, 8>(0.f);

    uint4 wa, wb;
    half  sa_, sb_;
    int ib = 0;
#define LOAD_BLOCK(IB) { \
        if (WIDE) { wa = pa4[IB]; wb = pb4[IB]; } \
        else { wa = uint4(pa1[4*(IB)+0], pa1[4*(IB)+1], pa1[4*(IB)+2], pa1[4*(IB)+3]); \
               wb = uint4(pb1[4*(IB)+0], pb1[4*(IB)+1], pb1[4*(IB)+2], pb1[4*(IB)+3]); } \
        sa_ = da[IB]; sb_ = db[IB]; }
    // TAB forms of the nibble pair -> half2 (all byte-identical to (half(n) - 8) * d, see the header):
    //   0 arithmetic     1 constant table     2 fma(n, d, -8d)     3 bias trick shift/or     4 bias trick mul 0x1001
    //   5 threadgroup-staged table (1 KB in the unused sa region)     6 bias trick, extract_bits
    threadgroup half2 * tpairs = (threadgroup half2 *) shmem;
    if (TAB == 5) {
        for (short i = tiitg; i < 256; i += 64) tpairs[i] = q4_pairs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const half2 bias2 = half2(1032.h, 1032.h);
#define NIB2(word)  (half2(ushort2((word) >> sh, (word) >> (sh + 4)) & (ushort2)0x0F))
#define BYTE(word)  (((word) >> sh) & 0xFFu)
#define BIAS3(word) as_type<half2>(((BYTE(word) | (BYTE(word) << 12)) & 0x000F000Fu) | 0x64006400u)
#define BIAS4(word) as_type<half2>(((BYTE(word) * 0x1001u) & 0x000F000Fu) | 0x64006400u)
#define BIAS6(word) as_type<half2>((extract_bits((word), (ushort) sh, (ushort) 4)) | (extract_bits((word), (ushort)(sh + 4), (ushort) 4) << 16) | 0x64006400u)
#define NIB7(word)  (half2(ushort2(extract_bits((word), (uint) sh, 4u), extract_bits((word), (uint) sh + 4u, 4u))))
#define NIB8(word)  (half2((ushort2((ushort)((word) >> sh)) >> ushort2(0, 4)) & (ushort2)0x0F))
#define NIB9(word)  (half2(ushort2(((word) >> sh) & 0xFu, ((word) >> sh) >> 4) & (ushort2)0x0F))
#define PAIR(word, d, m8d) \
    (TAB == 7 ? fma(NIB7(word), half2(d, d), (m8d)) : \
     TAB == 8 ? fma(NIB8(word), half2(d, d), (m8d)) : \
     TAB == 9 ? fma(NIB9(word), half2(d, d), (m8d)) : \
     TAB == 1 ? q4_pairs[BYTE(word)]*(d) : \
     TAB == 2 ? fma(NIB2(word), half2(d, d), (m8d)) : \
     TAB == 3 ? (BIAS3(word) - bias2)*(d) : \
     TAB == 4 ? (BIAS4(word) - bias2)*(d) : \
     TAB == 5 ? tpairs[BYTE(word)]*(d) : \
     TAB == 6 ? (BIAS6(word) - bias2)*(d) : \
                (NIB2(word) - 8.h)*(d))

    if (PF) LOAD_BLOCK(0);

    for (int loop_k = 0; loop_k < ne00; loop_k += NK) {
        threadgroup half * sbw = sb;
        threadgroup const half * sbr = sb;
        if (BDIR == 1) {
            const short buf = (loop_k/NK) & 1;
            sbw = sb + 512*buf;
            sbr = sbw;
        }
        if (BDIR != 2) {
            if (BDIR == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                device const float4 * y4 = (device const float4 *) y;
                const float4 v0 = y4[0];
                const float4 v1 = y4[1];
                threadgroup half * sbp = sbw + (8*bsx)*NR1 + tiitg/8;
                sbp[0*NR1] = (half) v0.x; sbp[1*NR1] = (half) v0.y; sbp[2*NR1] = (half) v0.z; sbp[3*NR1] = (half) v0.w;
                sbp[4*NR1] = (half) v1.x; sbp[5*NR1] = (half) v1.y; sbp[6*NR1] = (half) v1.z; sbp[7*NR1] = (half) v1.w;
            }
            y += NK;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        FOR_UNROLL (short kb = 0; kb < NK/32; ++kb) {
            if (!PF) LOAD_BLOCK(ib);
            const uint4 ca = wa; const uint4 cb = wb;
            const half  ea = sa_; const half eb = sb_;
            const half2 ma8 = half2(-8.h*ea, -8.h*ea), mb8 = half2(-8.h*eb, -8.h*eb);   // exact: power-of-two scale
            if (PF) { if (loop_k + 32*kb + 32 < ne00) LOAD_BLOCK(ib + 1); }
            ib += 1;

            FOR_UNROLL (short kt = 0; kt < 4; ++kt) {
                const short ik = 4*kb + kt;
                simdgroup_half8x8 ma0, ma1;
                ((thread half2 &) ma0.thread_elements()) = PAIR(ca[kt], ea, ma8);
                ((thread half2 &) ma1.thread_elements()) = PAIR(cb[kt], eb, mb8);
                if (BDIR == 2) {
                    thread half2 & e = (thread half2 &) mb.thread_elements();
                    e[0] = (half) y0[loop_k + 8*ik];
                    e[1] = (half) y1[loop_k + 8*ik];
                } else {
                    simdgroup_load(mb, sbr + 8*ik*NR1, NR1, 0, false);
                }
                simdgroup_multiply_accumulate(mc[0], ma0, mb, mc[0]);
                simdgroup_multiply_accumulate(mc[1], ma1, mb, mc[1]);
            }
        }
    }
#undef LOAD_BLOCK
#undef PAIR
#undef NIB2
#undef NIB7
#undef NIB8
#undef NIB9
#undef BYTE
#undef BIAS3
#undef BIAS4
#undef BIAS6
    skinny_epilogue(shmem, mc, dst, r0, r1, nr0, nr1, ne01, tiitg, sgitg);
}

#define DKERNEL(NAME, BDIR, WIDE, PF, TAB) \
kernel void NAME( \
        device const char * src0 [[buffer(0)]], device const char * src1 [[buffer(1)]], device char * dst [[buffer(2)]], \
        constant int & ne00 [[buffer(3)]], constant int & ne01 [[buffer(4)]], constant int & ne1 [[buffer(5)]], \
        constant int & nb01 [[buffer(6)]], constant int & nb11 [[buffer(7)]], \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig[[threadgroup_position_in_grid]], \
        ushort tiitg[[thread_index_in_threadgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    skinny_direct_impl<BDIR, WIDE, PF, TAB>(src0, src1, dst, ne00, ne01, ne1, nb01, nb11, shmem, tgpig, tiitg, sgitg); }

DKERNEL(skinny_D_b0_w1_p0_t0, 0, 1, 0, 0)
DKERNEL(skinny_D_b0_w1_p1_t0, 0, 1, 1, 0)
DKERNEL(skinny_D_b0_w0_p0_t0, 0, 0, 0, 0)
DKERNEL(skinny_D_b0_w1_p0_t1, 0, 1, 0, 1)
DKERNEL(skinny_D_b1_w1_p0_t0, 1, 1, 0, 0)
DKERNEL(skinny_D_b1_w1_p1_t0, 1, 1, 1, 0)
DKERNEL(skinny_D_b2_w1_p0_t0, 2, 1, 0, 0)
DKERNEL(skinny_D_b2_w1_p1_t0, 2, 1, 1, 0)
DKERNEL(skinny_D_b2_w1_p0_t1, 2, 1, 0, 1)
DKERNEL(skinny_D_b0_w1_p0_t2, 0, 1, 0, 2)
DKERNEL(skinny_D_b0_w1_p0_t3, 0, 1, 0, 3)
DKERNEL(skinny_D_b0_w1_p0_t4, 0, 1, 0, 4)
DKERNEL(skinny_D_b0_w1_p0_t5, 0, 1, 0, 5)
DKERNEL(skinny_D_b0_w1_p0_t6, 0, 1, 0, 6)
DKERNEL(skinny_D_b2_w1_p0_t2, 2, 1, 0, 2)
DKERNEL(skinny_D_b2_w1_p0_t3, 2, 1, 0, 3)
DKERNEL(skinny_D_b2_w1_p0_t5, 2, 1, 0, 5)
DKERNEL(skinny_D_b0_w1_p0_t7, 0, 1, 0, 7)
DKERNEL(skinny_D_b0_w1_p0_t8, 0, 1, 0, 8)
DKERNEL(skinny_D_b0_w1_p0_t9, 0, 1, 0, 9)
