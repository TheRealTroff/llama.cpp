#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include <cassert>
#include <algorithm>
#include <set>
#include <string>
#include <limits>
#include <cmath>

// max distance in graph nodes between a gated-delta-net op and its snapshot writeback
#define GGML_METAL_GDN_WB_WINDOW 16

static bool ggml_metal_gdn_wb_enabled(void) {
    static const bool res = getenv("GGML_GDN_FUSE_WB") ? atoi(getenv("GGML_GDN_FUSE_WB")) != 0 : false;
    return res;
}

// Accept one or more integer choices separated by any non-numeric delimiter.
// This keeps the historical GGML_FA_GQA_HEADS=6 spelling while allowing a
// target and drafter with different GQA ratios to opt in together (for example
// GGML_FA_GQA_HEADS=4,6).
static bool ggml_metal_env_has_i32(const char * value, int32_t wanted) {
    while (value && *value) {
        char * end = nullptr;
        const long parsed = strtol(value, &end, 10);

        if (end == value) {
            ++value;
            continue;
        }

        if (parsed == wanted) {
            return true;
        }

        value = end;
    }

    return false;
}

// if cpy moves the state snapshots of a gated-delta-net op into the recurrent state
// cache, return that op, else null.
// the op side and the copy side must agree exactly, or the copy gets dropped while the
// op still writes dst. so this depends only on the graph: no encoder state, and nothing
// that differs between the normal encoder and the per-op profiling encoder (which
// builds one op context per node)
// conv-state carry (GGML_SSM_CONV_WB=1): the K CPY nodes that move the last n_state columns of a
// conv window (the concat output) into the recurrent-state cache slots, encoded a few nodes BEFORE
// the SSM_CONV that reads the same window. The decode ssm_conv kernel writes those slots itself and
// the copies are dropped. Copy side and op side use the same predicate and the same window, so a
// dropped copy is always one the op writes. Pure function of the graph, like the GDN write-back.
#define GGML_METAL_SSM_CONV_WB_WINDOW 32
static bool ggml_metal_ssm_conv_wb_enabled(void) {
    static const int v = getenv("GGML_SSM_CONV_WB") ? atoi(getenv("GGML_SSM_CONV_WB")) : 0;
    return v != 0;
}
static bool ggml_metal_ssm_conv_wb_cpy(const ggml_tensor * cpy, const ggml_tensor * conv) {
    if (!cpy || !conv || cpy->op != GGML_OP_CPY || conv->op != GGML_OP_SSM_CONV || !cpy->src[0]) {
        return false;
    }
    const ggml_tensor * win = conv->src[0];              // the conv window [ne00 = n_state + n_tokens, channels, seqs]
    const ggml_tensor * src = cpy->src[0];               // view of the window: [n_state, channels, seqs]
    if (src->view_src != win || win->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) {
        return false;
    }
    if (conv->src[1]->type != GGML_TYPE_F32 || conv->ne[1] < 1 || conv->ne[1] > 16) {   // the rows-kernel widths
        return false;
    }
    const int64_t n_state = conv->src[1]->ne[0] - 1;
    if (n_state < 1 || src->ne[0] != n_state || src->ne[1] != win->ne[1] || src->ne[2] != win->ne[2] || src->ne[3] != 1) {
        return false;
    }
    if (src->nb[0] != sizeof(float) || src->nb[1] != win->nb[1] || src->nb[2] != win->nb[2]) {
        return false;
    }
    // dst: [n_state*channels, seqs] packed rows
    if (cpy->ne[0] != n_state*win->ne[1] || cpy->ne[1] != win->ne[2] || cpy->ne[2] != 1 || cpy->ne[3] != 1 || cpy->nb[0] != sizeof(float)) {
        return false;
    }
    return true;
}
// the op absorbs only the GGML_METAL_SSM_CONV_WB_MAX copies nearest to it (a conv carries one copy per
// verify row + 1, so more than that at draft depth 8 and up): a copy farther away stays a plain CPY
static bool ggml_metal_ssm_conv_wb_absorbed(const ggml_cgraph * gf, int icpy, int iconv) {
    int n_nearer = 0;
    for (int j = iconv - 1; j > icpy; j--) {
        if (ggml_metal_ssm_conv_wb_cpy(gf->nodes[j], gf->nodes[iconv])) {
            n_nearer++;
        }
    }
    return n_nearer < GGML_METAL_SSM_CONV_WB_MAX;
}


// small-op fusion (GGML_FUSE_SMALL=<bitmask>, perf/small-op-fusion.md). The cache-resident elementwise,
// norm and gate kernels between the weight-streaming matmuls each sit behind their own memory barrier
// and cost launch + drain, not bytes (~1200 dispatches per decode round). Every fusion here reproduces
// the unfused kernels' expressions and reduction geometry (byte-identical by construction) and is, like
// the GDN write-back, a pure function of the graph on the op side and on the drop side.
#define GGML_METAL_FUSE_SMALL_TWIN     1   // producers write an f16 twin of their output; width 2-8 mul_mv reads it instead of casting
#define GGML_METAL_FUSE_SMALL_SWIGLU   2   // the swiglu output gets a twin too (with bit 1)
#define GGML_METAL_FUSE_SMALL_GNORM    4   // rms_norm + mul(w) + mul(silu(z)): the delta-net gated norm in one kernel
#define GGML_METAL_FUSE_SMALL_ADDNORM  8   // residual add + rms_norm + mul(w) in one kernel
#define GGML_METAL_FUSE_SMALL_GDNGATE 16   // add/softplus/mul/sigmoid gate chain folded into the delta-net kernel
#define GGML_METAL_FUSE_SMALL_CONV    32   // concat + ssm_conv (+ carry) + silu in one kernel
#define GGML_METAL_FUSE_SMALL_GS_MARK   0x4753  // op_params[0] of the gated norm's MUL: src1 is z, silu applied in the kernel
#define GGML_METAL_FUSE_SMALL_CONV_SILU 1       // op_params[0] of a rewritten SSM_CONV: silu applied to the output
#define GGML_METAL_FUSE_SMALL_CONV_MAX_WB_SRC 6                          // carry copies that ride on the SSM_CONV's own src[4..9]
#define GGML_METAL_FUSE_SMALL_CONV_MAX_WB     GGML_METAL_SSM_CONV_CAT_MAX // carry copies the cat kernel takes (8): the ones past the
                                                                         // src slots ride on the FIRST copy's free src[2..9] (a CPY
                                                                         // uses src[0..1]). A conv carries n_rs_seq + 1 copies: 8 at
                                                                         // draft depth 7, so the 6-slot form lost this fusion on every
                                                                         // round of a depth-7 line (perf/spec-verify-narrow.md, 2026-09-18)
static_assert(2 + GGML_METAL_FUSE_SMALL_CONV_MAX_WB - GGML_METAL_FUSE_SMALL_CONV_MAX_WB_SRC <= GGML_MAX_SRC, "carry chain does not fit a CPY's src slots");

static int ggml_metal_fuse_small(void) {
    static const int v = getenv("GGML_FUSE_SMALL") ? atoi(getenv("GGML_FUSE_SMALL")) : 0;
    return v;
}

// uses of a tensor in the graph (ggml_node_get_use_count, by tensor)
static int32_t ggml_metal_use_count(const ggml_cgraph * gf, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&gf->visited_hash_set, t);
    if (!ggml_bitset_get(gf->visited_hash_set.used, pos)) {
        return 0;
    }
    return gf->use_counts[pos];
}

// through plain reshapes (same bytes, same order)
static const ggml_tensor * ggml_metal_unreshape(const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

// f16 twin: a decode-width f32 output whose producer also writes it as halves right after itself, in
// the layout the mul_mv cast scratch uses. Producers: the norm chain's MUL (rms_norm + mul(w), fused
// or not), the gated norm's MUL, the swiglu. The alloc hook reserves it, the producer's op writes it
// (its fused kernel, or a cast dispatch when its route cannot), the mul_mv reads it. A function of
// the tensor alone, so the alloc hook and both encoders agree.
size_t ggml_metal_op_extra_f16_twin(const ggml_tensor * t) {
    const int fs = ggml_metal_fuse_small();
    if (!(fs & GGML_METAL_FUSE_SMALL_TWIN)) {
        return 0;
    }
    if (t->type != GGML_TYPE_F32 || t->view_src || !ggml_is_contiguous(t)) {
        return 0;
    }
    if (t->ne[0] % 8 != 0 || ggml_nelements(t) > 8*32768) {
        return 0; // decode widths only ([17408, 8] is the largest)
    }
    bool ok = false;
    switch (t->op) {
        case GGML_OP_MUL:
            if (t->src[0] && t->src[0]->op == GGML_OP_RMS_NORM) {
                ok = true;
            }
            if (ggml_get_op_params_i32(t, 0) == GGML_METAL_FUSE_SMALL_GS_MARK && t->src[0] && t->src[0]->op == GGML_OP_MUL &&
                t->src[0]->src[0] && t->src[0]->src[0]->op == GGML_OP_RMS_NORM) {
                ok = true; // the gated norm's output (rewritten graph)
            }
            break;
        case GGML_OP_GLU:
            ok = (fs & GGML_METAL_FUSE_SMALL_SWIGLU) && ggml_get_glu_op(t) == GGML_GLU_OP_SWIGLU &&
                 t->src[1] != nullptr && t->src[0]->type == GGML_TYPE_F32 && t->src[1]->type == GGML_TYPE_F32 &&
                 ggml_is_contiguous_1(t->src[0]) && ggml_is_contiguous_1(t->src[1]);
            break;
        default:
            break;
    }
    return ok ? GGML_PAD(ggml_nelements(t)*sizeof(ggml_fp16_t), 32) : 0;
}

// GGML_FUSE_SMALL_NOFIX=1: the allocation fix off (diagnostic - reproduces the twin race, the alias guard logs it)
static bool ggml_metal_fuse_small_nofix(void) {
    static const bool v = getenv("GGML_FUSE_SMALL_NOFIX") != nullptr;
    return v;
}

// The norm output ahead of a twin-bearing MUL reserves the same tail, so the MUL takes the norm's block
// in place (ggml-alloc refuses a reuse that needs more space than the parent has). Without it the MUL's
// block is allocated at the MUL's own node, after the inputs of the group's earlier nodes were freed,
// and the fused norm kernel writes it while other threadgroups still read those inputs: the twin race
// of 2026-09-10 (perf/small-op-fusion.md, 'Root cause').
size_t ggml_metal_op_extra_f16_twin_norm(const ggml_tensor * t) {
    const int fs = ggml_metal_fuse_small();
    static const bool noreserve = getenv("GGML_FUSE_SMALL_NORESERVE") != nullptr; // diagnostic: the fix's reservation half off
    if (!(fs & GGML_METAL_FUSE_SMALL_TWIN) || ggml_metal_fuse_small_nofix() || noreserve || t->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    if (t->type != GGML_TYPE_F32 || t->view_src || !ggml_is_contiguous(t)) {
        return 0;
    }
    if (t->ne[0] % 8 != 0 || ggml_nelements(t) > 8*32768) {
        return 0;
    }
    return GGML_PAD(ggml_nelements(t)*sizeof(ggml_fp16_t), 32);
}

// the tensor whose f16 twin holds src1 (src1 itself, or the tensor it is a contiguous full view of)
static const ggml_tensor * ggml_metal_f16_twin_src(const ggml_tensor * src1) {
    const ggml_tensor * p = src1->view_src ? src1->view_src : src1;
    if (ggml_metal_op_extra_f16_twin(p) == 0) {
        return nullptr;
    }
    if (src1->type != GGML_TYPE_F32 || src1->data != p->data || ggml_nelements(src1) != ggml_nelements(p) || !ggml_is_contiguous(src1)) {
        return nullptr;
    }
    return p;
}


// Graph rewrite (ggml_metal_graph_optimize, before allocation). A kernel that absorbs other nodes reads
// their inputs, so the absorbing node takes those inputs as its own sources: the allocator keeps them alive
// until it runs and the hazard tracking orders it behind their producers. The absorbed nodes become
// GGML_OP_NONE (the construct ggml-backend uses for dependency-only nodes: never encoded, their sources
// still count). Reading a dropped node's input without this is a use-after-free by graph lifetime.
// Idempotent: rewritten nodes carry a marker.

static void ggml_metal_fuse_small_rewrite_conv(ggml_cgraph * gf, int iconv) {
    ggml_tensor * conv = gf->nodes[iconv];
    if (!ggml_metal_ssm_conv_wb_enabled() || conv->src[2] || conv->type != GGML_TYPE_F32 || conv->ne[1] < 1 || conv->ne[1] > 16) {
        return;
    }
    ggml_tensor * cat = conv->src[0];
    ggml_tensor * cw  = conv->src[1];
    if (!cat || cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 || cw->type != GGML_TYPE_F32) {
        return;
    }
    ggml_tensor * st = cat->src[0];
    ggml_tensor * x  = cat->src[1];
    if (!st || !x || st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return;
    }
    const int64_t nc = cw->ne[0];
    if (st->ne[0] != nc - 1 || st->ne[1] != cat->ne[1] || x->ne[1] != cat->ne[1] || st->ne[2] != cat->ne[2] || x->ne[2] != cat->ne[2] ||
        st->ne[0] + x->ne[0] != cat->ne[0] || x->ne[0] != conv->ne[1] || cat->ne[3] != 1 || cat->nb[0] != sizeof(float) || st->ne[0] + x->ne[0] > 24) {
        return;
    }
    if (!ggml_is_contiguous(conv) || !ggml_is_contiguous(cw)) {
        return;
    }
    // the carry copies read the window: they must all be absorbed, and nothing else may read it
    ggml_tensor * cpys[GGML_METAL_FUSE_SMALL_CONV_MAX_WB];
    int n_cpy = 0;
    for (int j = 0; j < gf->n_nodes; j++) {
        ggml_tensor * c = gf->nodes[j];
        if (c->op == GGML_OP_CPY && ggml_metal_ssm_conv_wb_cpy(c, conv)) {
            if (n_cpy == GGML_METAL_FUSE_SMALL_CONV_MAX_WB) {
                return;
            }
            cpys[n_cpy++] = c;
        }
    }
    if (ggml_metal_use_count(gf, cat) != 1 + n_cpy) {
        return;
    }
    ggml_tensor * silu = nullptr;
    if (ggml_metal_use_count(gf, conv) == 1) {
        for (int j = iconv + 1; j < gf->n_nodes; j++) {
            ggml_tensor * n = gf->nodes[j];
            if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU && n->src[0] == conv) {
                if (n->type == GGML_TYPE_F32 && !n->view_src && ggml_are_same_shape(n, conv) && ggml_is_contiguous(n)) {
                    silu = n;
                }
                break;
            }
        }
    }
    conv->src[2] = st;
    conv->src[3] = x;
    for (int k = 0; k < n_cpy; k++) {
        if (k < GGML_METAL_FUSE_SMALL_CONV_MAX_WB_SRC) {
            conv->src[4 + k] = cpys[k];
        } else {
            cpys[0]->src[2 + k - GGML_METAL_FUSE_SMALL_CONV_MAX_WB_SRC] = cpys[k];
        }
        cpys[k]->op = GGML_OP_NONE;
    }
    cat->op = GGML_OP_NONE;
    if (silu) {
        for (int j = iconv + 1; j < gf->n_nodes; j++) {
            ggml_tensor * n = gf->nodes[j];
            if (n->view_src == silu) {
                n->view_src = conv;
            }
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                if (n->src[k] == silu) {
                    n->src[k] = conv;
                }
            }
        }
        silu->op = GGML_OP_NONE;
        ggml_set_op_params_i32(conv, 0, GGML_METAL_FUSE_SMALL_CONV_SILU);
    }
}

static void ggml_metal_fuse_small_rewrite_gate(ggml_cgraph * gf, ggml_tensor * gdn) {
    ggml_tensor * r3 = gdn->src[3];
    ggml_tensor * r4 = gdn->src[4];
    // the gate arrives through a reshape ([H, T, S] -> [1, H, T, S]); the beta is either reshaped or the sigmoid node itself
    if (!r3 || !r4 || r3->op != GGML_OP_RESHAPE || r3->src[1] || r3->ne[0] != 1 || gdn->src[2]->ne[2] > 8) {
        return;
    }
    const int64_t H = gdn->src[2]->ne[1];
    ggml_tensor * mul = (ggml_tensor *) ggml_metal_unreshape(r3->src[0]);
    ggml_tensor * sig = r4->op == GGML_OP_RESHAPE ? (ggml_tensor *) ggml_metal_unreshape(r4->src[0]) : r4;
    if (!mul || mul->op != GGML_OP_MUL || !mul->src[0] || !mul->src[1] || mul->type != GGML_TYPE_F32) {
        return;
    }
    ggml_tensor * sp = mul->src[0];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->type != GGML_TYPE_F32 || !sp->src[0]) {
        return;
    }
    ggml_tensor * add = sp->src[0];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !add->src[0] || !add->src[1]) {
        return;
    }
    if (!sig || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->type != GGML_TYPE_F32 || !sig->src[0]) {
        return;
    }
    ggml_tensor * dtb   = add->src[1];
    ggml_tensor * av    = mul->src[1];
    ggml_tensor * alpha = add->src[0];
    ggml_tensor * beta  = sig->src[0];
    if (dtb->type != GGML_TYPE_F32 || av->type != GGML_TYPE_F32 || ggml_nelements(dtb) != H || ggml_nelements(av) != H ||
        !ggml_is_contiguous(dtb) || !ggml_is_contiguous(av) || dtb->ne[0] != H || av->ne[0] != H) {
        return;
    }
    if (add->ne[0] != H || !ggml_are_same_shape(add, alpha) || !ggml_are_same_shape(sp, add) || !ggml_are_same_shape(mul, add) ||
        ggml_nelements(sig) != ggml_nelements(beta)) {
        return;
    }
    if (alpha->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || !ggml_is_contiguous(alpha) || !ggml_is_contiguous(beta) ||
        !ggml_is_contiguous(add) || !ggml_is_contiguous(sp) || !ggml_is_contiguous(mul) || !ggml_is_contiguous(sig)) {
        return;
    }
    if (ggml_nelements(alpha) != ggml_nelements(r3) || ggml_nelements(beta) != ggml_nelements(r4)) {
        return;
    }
    if (ggml_metal_use_count(gf, add) != 1 || ggml_metal_use_count(gf, sp) != 1 || ggml_metal_use_count(gf, mul) != 1 || ggml_metal_use_count(gf, sig) != 1 ||
        ggml_metal_use_count(gf, r3) != 1 || ggml_metal_use_count(gf, r4) != 1 || r3->src[0] != mul || (r4 != sig && r4->src[0] != sig)) {
        return;
    }
    // the reshapes now view the raw projections; the weights ride on the gate reshape as its marker
    r3->src[0]    = alpha;
    r3->view_src  = alpha->view_src ? alpha->view_src : alpha;
    r3->view_offs = alpha->view_src ? alpha->view_offs : 0;
    r3->src[1]    = dtb;
    r3->src[2]    = av;
    if (r4 == sig) {
        gdn->src[4] = beta;
    } else {
        r4->src[0]    = beta;
        r4->view_src  = beta->view_src ? beta->view_src : beta;
        r4->view_offs = beta->view_src ? beta->view_offs : 0;
    }
    add->op = GGML_OP_NONE;
    sp->op  = GGML_OP_NONE;
    mul->op = GGML_OP_NONE;
    sig->op = GGML_OP_NONE;
}

static void ggml_metal_fuse_small_rewrite_gnorm(ggml_cgraph * gf, ggml_tensor * gmul) {
    ggml_tensor * wmul = gmul->src[0];
    ggml_tensor * silu = gmul->src[1];
    if (!wmul || !silu || wmul->op != GGML_OP_MUL || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->view_src) {
        return;
    }
    ggml_tensor * norm = wmul->src[0];
    ggml_tensor * z    = silu->src[0];
    if (!norm || norm->op != GGML_OP_RMS_NORM || !z || !norm->src[0]) {
        return;
    }
    if (gmul->type != GGML_TYPE_F32 || wmul->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32) {
        return;
    }
    if (!ggml_are_same_shape(gmul, wmul) || !ggml_are_same_shape(silu, wmul) || !ggml_are_same_shape(z, wmul) || !ggml_are_same_shape(norm, wmul)) {
        return;
    }
    if (!ggml_is_contiguous(gmul) || !ggml_is_contiguous(wmul) || !ggml_is_contiguous(z) || !ggml_is_contiguous(norm->src[0]) || norm->ne[0] % 4 != 0) {
        return;
    }
    if (wmul->src[1]->ne[0] != norm->ne[0] || !ggml_is_contiguous_rows(wmul->src[1])) {
        return;
    }
    if (ggml_metal_use_count(gf, norm) != 1 || ggml_metal_use_count(gf, wmul) != 1 || ggml_metal_use_count(gf, silu) != 1) {
        return;
    }
    if (ggml_metal_use_count(gf, z) != 1) {
        return; // the encoder-boundary fallback writes silu(z) over z
    }
    gmul->src[1] = z;
    ggml_set_op_params_i32(gmul, 0, GGML_METAL_FUSE_SMALL_GS_MARK);
    silu->op = GGML_OP_NONE;
}

// bit 8, the residual add + norm + mul group. Whichever add operand the sum does not take in place is
// dead after the add (the residual, `ggml_add(cur, inpSA)`; or the layer output when it is a view the
// allocator cannot reuse - the partial env's linear_attn_out), and the norm's block is allocated one node
// later: it can land over that operand, which the fused kernel still reads from other threadgroups while
// it writes the block. Both operands become dependencies of the norm, so they stay allocated until the
// norm's block exists; the MUL then takes the norm's block in place (ggml_metal_op_extra_f16_twin_norm
// sizes the norm for it). The norm kernels read src[0] only: the extra sources are lifetimes, not data.
// (The sum is then no longer in place over src0 - src0 has two children at the add - which costs one
// decode-width block per layer and nothing else; the kernel reads x and writes the sum wherever it is.)
// the structural half of the encoder's add+norm match (ggml_metal_addnorm_match): ONE predicate for the
// encoder and for the lifetime rewrite, so the rewrite never touches a group the encoder will not fuse
static bool ggml_metal_addnorm_shape_ok(const ggml_cgraph * gf, const ggml_tensor * add, const ggml_tensor * norm, const ggml_tensor * wmul) {
    if (add->op != GGML_OP_ADD || norm->op != GGML_OP_RMS_NORM || wmul->op != GGML_OP_MUL) {
        return false;
    }
    if (!add->src[0] || !add->src[1] || add->view_src || add->type != GGML_TYPE_F32 || add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(add, add->src[0]) || !ggml_are_same_shape(add, add->src[1]) ||
        !ggml_is_contiguous(add) || !ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous(add->src[1])) {
        return false;
    }
    if (norm->src[0] != add || norm->type != GGML_TYPE_F32 || ggml_metal_use_count(gf, norm) != 1 || norm->view_src) {
        return false;
    }
    if (wmul->src[0] != norm || !wmul->src[1] || wmul->src[1]->ne[0] != add->ne[0] || !ggml_is_contiguous_rows(wmul->src[1]) ||
        wmul->type != GGML_TYPE_F32 || !ggml_is_contiguous(wmul) || !ggml_are_same_shape(wmul, add) || wmul->view_src) {
        return false;
    }
    if (add->ne[0] % 4 != 0) {
        return false;
    }
    return true;
}

static void ggml_metal_fuse_small_rewrite_addnorm(ggml_cgraph * gf, int iadd, int inorm, int imul) {
    ggml_tensor * add  = gf->nodes[iadd];
    ggml_tensor * norm = gf->nodes[inorm];
    ggml_tensor * wmul = gf->nodes[imul];
    if (norm->src[1] || !ggml_metal_addnorm_shape_ok(gf, add, norm, wmul)) {
        return;
    }
    norm->src[1] = add->src[1];
    norm->src[2] = add->src[0];
    static const bool sites = getenv("GGML_FUSE_SMALL_SITES") != nullptr;
    if (sites) {
        static std::set<std::string> seen;
        const std::string key = std::string(add->name) + "|" + norm->name + "|" + std::to_string(add->ne[0]) + "x" + std::to_string(add->ne[1]);
        if (seen.insert(key).second) {
            GGML_LOG_WARN("fuse-dep: rewrite add=%s [%lld,%lld] src0=%s src1=%s norm=%s\n", add->name, (long long) add->ne[0], (long long) add->ne[1], add->src[0]->name, add->src[1]->name, norm->name);
        }
    }
}

void ggml_metal_op_fuse_small_rewrite(ggml_cgraph * gf) {
    const int fs = ggml_metal_fuse_small();
    if (fs == 0) {
        return;
    }
    for (int i = 0; i < gf->n_nodes; i++) {
        ggml_tensor * n = gf->nodes[i];
        if ((fs & GGML_METAL_FUSE_SMALL_CONV) && n->op == GGML_OP_SSM_CONV) {
            ggml_metal_fuse_small_rewrite_conv(gf, i);
        }
        if ((fs & GGML_METAL_FUSE_SMALL_GDNGATE) && n->op == GGML_OP_GATED_DELTA_NET) {
            ggml_metal_fuse_small_rewrite_gate(gf, n);
        }
        if ((fs & GGML_METAL_FUSE_SMALL_GNORM) && n->op == GGML_OP_MUL && ggml_get_op_params_i32(n, 0) != GGML_METAL_FUSE_SMALL_GS_MARK) {
            ggml_metal_fuse_small_rewrite_gnorm(gf, n);
        }
    }
}

// After the reorder: the add+norm dependency only where the encoder will fuse - the ADD, the RMS_NORM and
// the MUL adjacent (view nodes skipped, as the encoder does). A graph where they are not adjacent (the
// drafter's conv layers) keeps its plain nodes untouched: the first cut applied the dependency to every
// structural match, and a stray lifetime on an unfused norm changed the drafter's allocation enough to
// expose a race the fused sites never showed (2026-09-10, 'from the drafter's side').
void ggml_metal_op_fuse_small_rewrite_post(ggml_cgraph * gf) {
    const int fs = ggml_metal_fuse_small();
    static const bool nodep = getenv("GGML_FUSE_SMALL_NODEP") != nullptr; // diagnostic: the fix's dependency half off
    if (!(fs & GGML_METAL_FUSE_SMALL_ADDNORM) || ggml_metal_fuse_small_nofix() || nodep) {
        return;
    }
    auto next = [&](int i) {
        for (int j = i + 1; j < gf->n_nodes; j++) {
            if (!ggml_op_is_empty(gf->nodes[j]->op)) {
                return j;
            }
        }
        return -1;
    };
    for (int i = 0; i < gf->n_nodes; i++) {
        if (gf->nodes[i]->op != GGML_OP_ADD) {
            continue;
        }
        const int j = next(i);
        if (j < 0 || gf->nodes[j]->op != GGML_OP_RMS_NORM || gf->nodes[j]->src[0] != gf->nodes[i]) {
            continue;
        }
        const int k = next(j);
        if (k < 0 || gf->nodes[k]->op != GGML_OP_MUL || gf->nodes[k]->src[0] != gf->nodes[j]) {
            continue;
        }
        ggml_metal_fuse_small_rewrite_addnorm(gf, i, j, k);
    }
}

static const ggml_tensor * ggml_metal_gdn_wb_op(const ggml_tensor * cpy) {
    if (cpy->op != GGML_OP_CPY || !cpy->src[0]) {
        return nullptr;
    }

    const ggml_tensor * op = cpy->src[0]->view_src;

    // K == 1 (no rollback snapshots): the single new state is copied the same way, from the
    // block right after the attention scores into the cache rows; fuse that too
    if (!op || op->op != GGML_OP_GATED_DELTA_NET) {
        return nullptr;
    }

    if (cpy->src[0]->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32) {
        return nullptr;
    }

    if (!ggml_is_contiguous(cpy->src[0]) || cpy->nb[0] != sizeof(float)) {
        return nullptr;
    }

    // the snapshots start right after the attention scores in dst
    if ((size_t) ((char *) cpy->src[0]->data - (char *) op->data) != ggml_nelements(op->src[2])*sizeof(float)) {
        return nullptr;
    }

    return op;
}

// if cpy moves the kept per-token inputs of a gated-delta-net op (ext semantics, n_keep > 0)
// into the kept-input store - a CPY into a strided view, or a SET_ROWS into the store's rows -
// return that op, else null. same rules as ggml_metal_gdn_wb_op: a pure function of the graph
static const ggml_tensor * ggml_metal_gdn_xk_op(const ggml_tensor * cpy) {
    if ((cpy->op != GGML_OP_CPY && cpy->op != GGML_OP_SET_ROWS) || !cpy->src[0]) {
        return nullptr;
    }

    if (cpy->op == GGML_OP_SET_ROWS && (cpy->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(cpy->src[1]))) {
        return nullptr;
    }

    const ggml_tensor * op = cpy->src[0]->view_src;

    if (!op || op->op != GGML_OP_GATED_DELTA_NET || ggml_get_op_params_i32(op, 3) == 0) {
        return nullptr;
    }

    if (ggml_get_op_params_i32(op, 1) == 0) {
        return nullptr;
    }

    if (cpy->src[0]->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32) {
        return nullptr;
    }

    if (!ggml_is_contiguous(cpy->src[0]) || cpy->nb[0] != sizeof(float)) {
        return nullptr;
    }

    // the kept inputs start right after the K snapshots
    const int64_t K = ggml_get_op_params_i32(op, 0);
    const ggml_tensor * v = op->src[2];
    const int64_t off = ggml_nelements(v) + K*v->ne[0]*v->ne[0]*v->ne[1]*v->ne[3];
    if ((size_t) ((char *) cpy->src[0]->data - (char *) op->data) != (size_t) off*sizeof(float)) {
        return nullptr;
    }

    return op;
}

static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    return ggml_metal_buffer_get_id(ctx, t);
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        int  idx_start,
        int  idx_end,
        bool use_fusion,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph,
        int  debug_fusion,
        void * prof_smpbuf,
        int  prof_idx0) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->cmd_buf         = cmd_buf;
        this->enc             = prof_smpbuf ? ggml_metal_encoder_init_timed(cmd_buf, prof_smpbuf, prof_idx0) : ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = ggml_mem_ranges_init(debug_graph);
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_fusion      = use_fusion;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->debug_fusion    = debug_fusion;
        this->gf              = gf;

        idxs.reserve(gf->n_nodes);

        // filter empty nodes
        // TODO: this can be removed when the allocator starts filtering them earlier
        //       https://github.com/ggml-org/llama.cpp/pull/16130#issuecomment-3327905830
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
                idxs.push_back(i);
            }
        }
    }

    ~ggml_metal_op() {
        ggml_metal_encoder_end_encoding(this->enc);
        ggml_metal_encoder_free(this->enc);
        ggml_mem_ranges_free(this->mem_ranges);
    }

    int n_nodes() const {
        return idxs.size();
    }

    const ggml_cgraph * graph() const {
        return gf;
    }

    ggml_tensor * node(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_graph_node(gf, idxs[i]);
    }

    int node_idx(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return idxs[i];
    }

    bool can_fuse(int i0, const ggml_op * ops, int n_ops) const {
        assert(use_fusion);
        assert(i0 >= 0 && i0 < n_nodes());

        if (i0 + n_ops > n_nodes()) {
            return false;
        }

        return ggml_can_fuse_ext(gf, idxs.data() + i0, ops, n_ops);
    }

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_cmd_buf_t cmd_buf;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    bool use_fusion;
    bool use_concurrency;
    bool use_capture;

    // group-timed profiling (GGML_METAL_PROFILE=2): one timed concurrent encoder per concurrency group
    bool   prof_group       = false;
    bool   prof_in_node     = false; // a node is registered in the current group and still encoding
    int    prof_split       = 0;     // barriers taken inside a node's encode (not an encoder split)
    int    prof_max_samples = 0;
    void * prof_smpbuf      = nullptr;
    std::vector<std::vector<int>> prof_groups; // raw graph indices per group

    int debug_graph;
    int debug_fusion;

private:
    ggml_cgraph * gf;

    int idx_start;
    int idx_end;

    // non-empty node indices
    std::vector<int> idxs;
};

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        int idx_start,
        int idx_end,
        bool use_fusion,
        bool use_concurrency,
        bool use_capture,
        int debug_graph,
        int debug_fusion,
        void * prof_smpbuf,
        int prof_idx0) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        idx_start,
        idx_end,
        use_fusion,
        use_concurrency,
        use_capture,
        debug_graph,
        debug_fusion,
        prof_smpbuf,
        prof_idx0);

    return res;
}

void ggml_metal_op_free(ggml_metal_op_t ctx) {
    delete ctx;
}

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx) {
    return ctx->n_nodes();
}

int ggml_metal_op_node_idx(ggml_metal_op_t ctx, int i) {
    return ctx->node_idx(i);
}

// Alias guard for the fused groups (perf/small-op-fusion.md, 'Root cause'). A group's outputs are
// allocated at their own nodes, after inputs of the group's earlier nodes may have been freed, so an
// output block can overlap an input the kernel still reads from other threadgroups. Exact in-place
// (same address, same layout) is safe by the per-thread read-before-write rule; any other overlap, and
// any overlap of an output's f16 twin tail, is a race. The allocation fix makes this unreachable; the
// guard stays as the tripwire: it logs the first hits and does not fuse the group (the unfused path is
// safe). GGML_FUSE_SMALL_ALIAS=0 disables it, =2 aborts on a hit.
static bool ggml_metal_fuse_small_alias_ok(const char * what, const ggml_tensor * const * ins, int n_in, const ggml_tensor * const * outs, int n_out) {
    static const int mode = getenv("GGML_FUSE_SMALL_ALIAS") ? atoi(getenv("GGML_FUSE_SMALL_ALIAS")) : 1;
    static int n_logged = 0;
    if (mode == 0) {
        return true;
    }
    for (int o = 0; o < n_out; o++) {
        const ggml_tensor * to = outs[o];
        const ggml_metal_buffer_id bo = ggml_metal_get_buffer_id(to);
        const size_t o0 = bo.offs;
        const size_t o1 = o0 + ggml_nbytes(to);
        const size_t o2 = o1 + ggml_metal_op_extra_f16_twin(to);
        // an output range (twin tail included) past the end of its ggml buffer is a write into whatever
        // buffer follows in the address space
        if (to->buffer) {
            const size_t bsz = ggml_backend_buffer_get_size(to->buffer);
            const size_t off = (const char *) to->data - (const char *) ggml_backend_buffer_get_base(to->buffer);
            if (off + (o2 - o0) > bsz) {
                if (n_logged < 32) {
                    n_logged++;
                    GGML_LOG_WARN("fuse-oob: %s: output %s at %zu + %zu exceeds its buffer (%zu bytes)\n", what, to->name, off, o2 - o0, bsz);
                }
                if (mode == 2) {
                    GGML_ABORT("fuse-oob");
                }
                return false;
            }
        }
        for (int i = 0; i < n_in; i++) {
            const ggml_tensor * ti = ins[i];
            if (!ti) {
                continue;
            }
            const ggml_metal_buffer_id bi = ggml_metal_get_buffer_id(ti);
            if (bi.metal != bo.metal) {
                continue;
            }
            const size_t i0 = bi.offs;
            const size_t i1 = i0 + ggml_nbytes(ti);
            const bool body = o0 < i1 && i0 < o1;
            const bool tail = o1 < i1 && i0 < o2;
            bool exact = body && i0 == o0 && ti->type == to->type;
            for (int d = 0; d < GGML_MAX_DIMS && exact; d++) {
                exact = ti->ne[d] == to->ne[d] && ti->nb[d] == to->nb[d];
            }
            if ((body && !exact) || tail) {
                if (n_logged < 32) {
                    n_logged++;
                    GGML_LOG_WARN("fuse-alias: %s: output %s [%zu, %zu, twin to %zu) overlaps input %s [%zu, %zu) - not fused\n",
                            what, to->name, o0, o1, o2, ti->name, i0, i1);
                }
                if (mode == 2) {
                    GGML_ABORT("fuse-alias: a fused group's output aliases an input");
                }
                return false;
            }
        }
    }
    return true;
}

// residual add + rms_norm + mul(w) at encoder index i: node(i) = ADD(a, b) (its sum feeds the next
// residual too, so it is still written), node(i + 1) = RMS_NORM(add), node(i + 2) = MUL(norm, w)
static bool ggml_metal_addnorm_match(ggml_metal_op_t ctx, int i) {
    if (!(ggml_metal_fuse_small() & GGML_METAL_FUSE_SMALL_ADDNORM) || !ctx->use_fusion || i < 0 || i + 2 >= ctx->n_nodes()) {
        return false;
    }
    const ggml_cgraph * gf = ctx->graph();
    const ggml_tensor * add  = ctx->node(i);
    const ggml_tensor * norm = ctx->node(i + 1);
    const ggml_tensor * wmul = ctx->node(i + 2);
    if (!ggml_metal_addnorm_shape_ok(gf, add, norm, wmul)) {
        return false;
    }
    // diagnostics: GGML_FUSE_SMALL_ADDNORM_SKIP=<substring> leaves groups whose add or mul name contains it
    // unfused; GGML_FUSE_SMALL_SITES=1 logs each distinct site once
    {
        static const char * skip = getenv("GGML_FUSE_SMALL_ADDNORM_SKIP");
        if (skip && (strstr(add->name, skip) || strstr(wmul->name, skip))) {
            return false;
        }
        static const bool sites = getenv("GGML_FUSE_SMALL_SITES") != nullptr;
        if (sites) {
            static std::set<std::string> seen;
            const std::string key = std::string(add->name) + "|" + wmul->name;
            if (seen.insert(key).second) {
                GGML_LOG_WARN("fuse-site: add+norm add=%s [%lld,%lld,%lld] src0=%s src1=%s norm=%s mul=%s twin=%zu\n",
                        add->name, (long long) add->ne[0], (long long) add->ne[1], (long long) add->ne[2],
                        add->src[0]->name, add->src[1]->name, norm->name, wmul->name, ggml_metal_op_extra_f16_twin(wmul));
            }
        }
    }
    {
        const ggml_tensor * ins[3]  = { add->src[0], add->src[1], add };
        const ggml_tensor * outs[2] = { add, wmul };
        if (!ggml_metal_fuse_small_alias_ok("add+norm", ins, 3, outs, 2)) {
            return false;
        }
    }
    return true;
}

static bool ggml_metal_op_concurrency_reset(ggml_metal_op_t ctx) {
    if (!ctx->mem_ranges) {
        return true;
    }

    if (ctx->prof_group && !ctx->prof_in_node) {
        // group-timed profiling: the barrier becomes an encoder boundary - end the group's timed encoder, start the next
        ggml_metal_encoder_end_encoding(ctx->enc);
        ggml_metal_encoder_free(ctx->enc);

        const int g = (int) ctx->prof_groups.size();
        if (2*(g + 1) <= ctx->prof_max_samples) {
            ctx->enc = ggml_metal_encoder_init_timed_concurrent(ctx->cmd_buf, ctx->prof_smpbuf, 2*g);
        } else {
            ctx->enc = ggml_metal_encoder_init(ctx->cmd_buf, true); // out of samples: untimed from here
        }
        ctx->prof_groups.emplace_back();

        ggml_mem_ranges_reset(ctx->mem_ranges);

        return true;
    }

    if (ctx->prof_group) {
        ctx->prof_split++; // a barrier inside a node's encode: the op functions hold the encoder, so it stays a barrier
    }

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_mem_ranges_reset(ctx->mem_ranges);

    return true;
}

static bool ggml_metal_op_concurrency_check(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return false;
    }

    return ggml_mem_ranges_check(ctx->mem_ranges, node);
}

static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return true;
    }

    return ggml_mem_ranges_add(ctx->mem_ranges, node);
}

static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {
    struct ggml_tensor * node = ctx->node(idx);

    //GGML_LOG_INFO("%s: encoding node %3d, op = %8s\n", __func__, idx, ggml_op_name(node->op));

    if (ggml_is_empty(node)) {
        return 1;
    }

    // the gated-delta-net op wrote these snapshots (or kept inputs) into the cache already
    if (ggml_metal_gdn_wb_enabled() && (node->op == GGML_OP_CPY || node->op == GGML_OP_SET_ROWS)) {
        const ggml_tensor * op = ggml_metal_gdn_wb_op(node);
        if (!op) {
            op = ggml_metal_gdn_xk_op(node);
        }

        if (op) {
            const ggml_cgraph * gf = ctx->graph();

            const int ci = ctx->node_idx(idx);

            for (int j = ci - 1; j >= 0 && j >= ci - GGML_METAL_GDN_WB_WINDOW; j--) {
                if (gf->nodes[j] == op) {
                    return 1;
                }
            }
        }
    }

    if (ggml_metal_ssm_conv_wb_enabled() && node->op == GGML_OP_CPY) {
        const ggml_cgraph * gf = ctx->graph();
        const int ci = ctx->node_idx(idx);
        for (int j = ci + 1; j < gf->n_nodes && j <= ci + GGML_METAL_SSM_CONV_WB_WINDOW; j++) {
            if (ggml_metal_ssm_conv_wb_cpy(node, gf->nodes[j])) {
                if (ggml_metal_ssm_conv_wb_absorbed(gf, ci, j)) {
                    return 1;
                }
                break;
            }
        }
    }

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            {
                // noop -> next node
                if (ctx->debug_graph > 0) {
                    GGML_LOG_DEBUG("%s: node[%5d] - %-12s %s\n", __func__, idx, ggml_op_name(node->op), "(noop)");
                }
            } return 1;
        default:
            {
            } break;
    }

    if (!ggml_metal_device_supports_op(ctx->dev, node)) {
        GGML_LOG_ERROR("%s: error: unsupported op '%s'\n", __func__, ggml_op_desc(node));
        GGML_ABORT("unsupported op");
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }

    int n_fuse = 1;

    // check if the current node can run concurrently with other nodes before it
    // the condition is that:
    //  - the current node cannot write to any previous src or dst ranges
    //  - the current node cannot read from any previous dst ranges
    //
    // if the condition is not satisfied, we put a memory barrier and clear all ranges
    // otherwise, we add the new ranges to the encoding context and process the node concurrently
    //
    {
        ctx->prof_in_node = false;

        const bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

        if (!is_concurrent) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        if (ctx->prof_group) {
            ctx->prof_groups.back().push_back(ctx->node_idx(idx));
            ctx->prof_in_node = true;
        }

        if (ctx->debug_graph > 0) {
            GGML_LOG_DEBUG("%s: node[%5d] - %-12s %-12s %s\n", __func__, idx, ggml_op_name(node->op), ggml_get_name(node), is_concurrent ? "(concurrent)" : "");
        }
        if (ctx->debug_graph > 1) {
            GGML_TENSOR_LOCALS( int64_t, ne0, node->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, node->src[0], nb);
            GGML_TENSOR_LOCALS( int64_t, ne1, node->src[1], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb1, node->src[1], nb);
            GGML_TENSOR_LOCALS( int64_t, ne2, node->src[2], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb2, node->src[2], nb);
            GGML_TENSOR_LOCALS( int64_t, ne3, node->src[3], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb3, node->src[3], nb);
            GGML_TENSOR_LOCALS( int64_t, ne,  node,         ne);
            GGML_TENSOR_LOCALS(uint64_t, nb,  node,         nb);

            if (node->src[0]) {
                GGML_LOG_DEBUG("%s: src0 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[0]->type), ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                        ggml_is_contiguous(node->src[0]), node->src[0]->name);
            }
            if (node->src[1]) {
                GGML_LOG_DEBUG("%s: src1 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[1]->type), ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13,
                        ggml_is_contiguous(node->src[1]), node->src[1]->name);
            }
            if (node->src[2]) {
                GGML_LOG_DEBUG("%s: src2 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[2]->type), ne20, ne21, ne22, ne23, nb20, nb21, nb22, nb23,
                        ggml_is_contiguous(node->src[2]), node->src[2]->name);
            }
            if (node->src[3]) {
                GGML_LOG_DEBUG("%s: src3 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[3]->type), ne30, ne31, ne32, ne33, nb30, nb31, nb32, nb33,
                        ggml_is_contiguous(node->src[3]), node->src[3]->name);
            }
            if (node) {
                GGML_LOG_DEBUG("%s: node  - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
                        node->name);
            }
        }
    }

    switch (node->op) {
        case GGML_OP_CONCAT:
            {
                n_fuse = ggml_metal_op_concat(ctx, idx);
            } break;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                n_fuse = ggml_metal_op_bin(ctx, idx);
            } break;
        case GGML_OP_ADD_ID:
            {
                n_fuse = ggml_metal_op_add_id(ctx, idx);
            } break;
        case GGML_OP_REPEAT:
            {
                n_fuse = ggml_metal_op_repeat(ctx, idx);
            } break;
        case GGML_OP_ACC:
            {
                n_fuse = ggml_metal_op_acc(ctx, idx);
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
            {
                n_fuse = ggml_metal_op_unary(ctx, idx);
            } break;
        case GGML_OP_SILU_BACK:
            {
                n_fuse = ggml_metal_op_silu_back(ctx, idx);
            } break;
        case GGML_OP_GLU:
            {
                n_fuse = ggml_metal_op_glu(ctx, idx);
            } break;
        case GGML_OP_SUM:
            {
                n_fuse = ggml_metal_op_sum(ctx, idx);
            } break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            {
                n_fuse = ggml_metal_op_sum_rows(ctx, idx);
            } break;
        case GGML_OP_CUMSUM:
            {
                n_fuse = ggml_metal_op_cumsum(ctx, idx);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_fuse = ggml_metal_op_lightning_indexer(ctx, idx);
            } break;
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_fuse = ggml_metal_op_soft_max(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV:
            {
                n_fuse = ggml_metal_op_ssm_conv(ctx, idx);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                n_fuse = ggml_metal_op_ssm_scan(ctx, idx);
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            {
                n_fuse = ggml_metal_op_rwkv(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                n_fuse = ggml_metal_op_gated_delta_net(ctx, idx);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                n_fuse = ggml_metal_op_solve_tri(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT:
            {
                n_fuse = ggml_metal_op_mul_mat(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_mul_mat_id(ctx, idx);
            } break;
        case GGML_OP_GET_ROWS:
            {
                n_fuse = ggml_metal_op_get_rows(ctx, idx);
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_fuse = ggml_metal_op_set_rows(ctx, idx);
            } break;
        case GGML_OP_DIAG:
            {
                n_fuse = ggml_metal_op_diag(ctx, idx);
            } break;
        case GGML_OP_L2_NORM:
            {
                n_fuse = ggml_metal_op_l2_norm(ctx, idx);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                n_fuse = ggml_metal_op_group_norm(ctx, idx);
            } break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            {
                n_fuse = ggml_metal_op_norm(ctx, idx);
            } break;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            {
                n_fuse = ggml_metal_op_rope(ctx, idx);
            } break;
        case GGML_OP_IM2COL:
            {
                n_fuse = ggml_metal_op_im2col(ctx, idx);
            } break;
        case GGML_OP_CONV_2D:
            {
                n_fuse = ggml_metal_op_conv_2d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                n_fuse = ggml_metal_op_conv_2d_dw(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                n_fuse = ggml_metal_op_col2im_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_3D:
            {
                n_fuse = ggml_metal_op_conv_3d(ctx, idx);
            } break;
        case GGML_OP_UPSCALE:
            {
                n_fuse = ggml_metal_op_upscale(ctx, idx);
            } break;
        case GGML_OP_PAD:
            {
                n_fuse = ggml_metal_op_pad(ctx, idx);
            } break;
        case GGML_OP_TURBO_WHT:
            {
                n_fuse = ggml_metal_op_turbo_wht(ctx, idx);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                n_fuse = ggml_metal_op_pad_reflect_1d(ctx, idx);
            } break;
        case GGML_OP_ROLL:
            {
                n_fuse = ggml_metal_op_roll(ctx, idx);
            } break;
        case GGML_OP_ARANGE:
            {
                n_fuse = ggml_metal_op_arange(ctx, idx);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                n_fuse = ggml_metal_op_timestep_embedding(ctx, idx);
            } break;
        case GGML_OP_ARGSORT:
            {
                n_fuse = ggml_metal_op_argsort(ctx, idx);
            } break;
        case GGML_OP_TOP_K:
            {
                n_fuse = ggml_metal_op_top_k(ctx, idx);
            } break;
        case GGML_OP_TRI:
            {
                n_fuse = ggml_metal_op_tri(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                n_fuse = ggml_metal_op_flash_attn_ext(ctx, idx);
            } break;
        case GGML_OP_SET:
            {
                n_fuse = ggml_metal_op_set(ctx, idx);
            } break;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            {
                n_fuse = ggml_metal_op_cpy(ctx, idx);
            } break;
        case GGML_OP_POOL_1D:
            {
                n_fuse = ggml_metal_op_pool_1d(ctx, idx);
            } break;
        case GGML_OP_POOL_2D:
            {
                n_fuse = ggml_metal_op_pool_2d(ctx, idx);
            } break;
        case GGML_OP_ARGMAX:
            {
                n_fuse = ggml_metal_op_argmax(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                n_fuse = ggml_metal_op_opt_step_adamw(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_SGD:
            {
                n_fuse = ggml_metal_op_opt_step_sgd(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                n_fuse = ggml_metal_op_count_equal(ctx, idx);
            } break;
        default:
            {
                GGML_LOG_ERROR("%s: error: node %3d, op = %8s not implemented\n", __func__, idx, ggml_op_name(node->op));
                GGML_ABORT("fatal error");
            }
    }

    if (ctx->debug_graph > 0) {
        if (n_fuse > 1) {
            GGML_LOG_DEBUG("%s:               fuse %d ops\n", __func__, n_fuse);
        }
    }

    // update the mem ranges in the encoding context
    for (int i = 0; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_add(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
        }
    }

    return n_fuse;
}

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_capture && !ctx->prof_group) {
        ggml_metal_encoder_debug_group_push(ctx->enc, ggml_op_desc(ctx->node(idx)));
    }

    int res = ggml_metal_op_encode_impl(ctx, idx);
    if (idx + res > ctx->n_nodes()) {
        GGML_ABORT("fusion error: nodes spanning multiple encoders have been fused. this indicates a bug in the fusion logic %s",
                "https://github.com/ggml-org/llama.cpp/pull/14849");
    }

    if (ctx->use_capture && !ctx->prof_group) {
        ggml_metal_encoder_debug_group_pop(ctx->enc);
    }

    return res;
}

void ggml_metal_op_prof_groups_begin(ggml_metal_op_t ctx, void * smpbuf, int max_samples) {
    // replace the (still empty) encoder with the first group's timed concurrent encoder
    ggml_metal_encoder_end_encoding(ctx->enc);
    ggml_metal_encoder_free(ctx->enc);

    ctx->prof_group       = true;
    ctx->prof_in_node     = false;
    ctx->prof_split       = 0;
    ctx->prof_max_samples = max_samples;
    ctx->prof_smpbuf      = smpbuf;
    ctx->prof_groups.clear();
    ctx->prof_groups.emplace_back();

    ctx->enc = ggml_metal_encoder_init_timed_concurrent(ctx->cmd_buf, smpbuf, 0);
}

int ggml_metal_op_prof_n_groups(ggml_metal_op_t ctx) {
    return (int) ctx->prof_groups.size();
}

int ggml_metal_op_prof_group_n_nodes(ggml_metal_op_t ctx, int g) {
    return (int) ctx->prof_groups[g].size();
}

int ggml_metal_op_prof_group_node(ggml_metal_op_t ctx, int g, int i) {
    return ctx->prof_groups[g][i];
}

int ggml_metal_op_prof_n_split(ggml_metal_op_t ctx) {
    return ctx->prof_split;
}

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    ggml_metal_kargs_concat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.dim  =*/ dim,
    };

    auto pipeline = ggml_metal_library_get_pipeline_concat(lib, op->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    int nth = std::min(256, ne0);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;
    if (nth < 256) {
        nrptg = std::min((256 + nth - 1) / nth, ne1);
        if (nrptg * nth > 256) {
            nrptg = 256 / nth;
        }
    }

    const int nw0 = (ne1 + nrptg - 1) / nrptg;

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0, ne2, ne3, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_repeat(lib, op->type);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_acc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ pnb1,
        /*.nb02 =*/ pnb2,
        /*.nb03 =*/ pnb3,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
        /*.offs =*/ offs,
        /*.o1   =*/ { 0 },
    };

    auto pipeline = ggml_metal_library_get_pipeline_bin_one(lib, GGML_OP_ADD);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 1;

    while (2*nth < args.ne0 && nth < nth_max) {
        nth *= 2;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_unary args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.slope =*/ 0.0,
        /*.scale =*/ 0.0,
        /*.bias  =*/ 0.0,
        /*.val   =*/ 0.0,
        /*.min   =*/ 0.0,
        /*.max   =*/ 0.0,
    };

    if (op->op == GGML_OP_LEAKY_RELU) {
        args.slope = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_SCALE) {
        args.scale = ggml_get_op_params_f32(op, 0);
        args.bias  = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_FILL) {
        args.val = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_CLAMP) {
        args.min = ggml_get_op_params_f32(op, 0);
        args.max = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
        args.slope = ggml_get_op_params_f32(op, 1); // alpha_n
        args.scale = ggml_get_op_params_f32(op, 2); // alpha_p
        args.bias  = ggml_get_op_params_f32(op, 3); // beta
        args.val   = ggml_get_op_params_f32(op, 4); // eps
    }

    auto pipeline = ggml_metal_library_get_pipeline_unary(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, 1, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        const int nth = MIN(args.ne00, nth_max);
        const int nk0 = (args.ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    if (op->src[1]) {
        GGML_ASSERT(ggml_are_same_shape(op->src[0], op->src[1]));
    }

    auto pipeline = ggml_metal_library_get_pipeline_glu(lib, op);

    // small-op fusion (GGML_FUSE_SMALL bit 2): the swiglu writes the f16 twin of its output as well
    const size_t twin = ggml_metal_op_extra_f16_twin(op);
    if (twin) {
        const char * kname = "kernel_swiglu_tw_f32";
        pipeline = ggml_metal_library_get_pipeline(lib, kname);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
        }
    }

    const int32_t swp = ggml_get_op_params_i32(op, 1);
    const float alpha = ggml_get_op_params_f32(op, 2);
    const float limit = ggml_get_op_params_f32(op, 3);

    const int32_t i00 = swp ? ne0 : 0;
    const int32_t i10 = swp ? 0 : ne0;

    ggml_metal_kargs_glu args = {
        /*.ne00 =*/ ne00,
        /*.nb01 =*/ nb01,
        /*.ne10 =*/ op->src[1] ? ne10 : ne00,
        /*.nb11 =*/ op->src[1] ? nb11 : nb01,
        /*.ne0  =*/ ne0,
        /*.nb1  =*/ nb1,
        /*.i00  =*/ op->src[1] ? 0 : i00,
        /*.i10  =*/ op->src[1] ? 0 : i10,
        /*.alpha=*/ alpha,
        /*.limit=*/ limit
    };

    const int64_t nrows = ggml_nrows(op->src[0]);

    const int32_t nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00/2);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
    if (twin) {
        ggml_metal_buffer_id bid_twin = ggml_metal_get_buffer_id(op);
        bid_twin.offs += ggml_nbytes(op);
        ggml_metal_encoder_set_buffer  (enc, bid_twin, 4);
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op  = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const uint64_t n = (uint64_t) ggml_nelements(op->src[0]);

    ggml_metal_kargs_sum args = {
        /*.np =*/ n,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum(lib, op);

    int nth = 32; // SIMD width

    while (nth < (int) n && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) n);

    const int nsg = (nth + 31) / 32;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, nsg * sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sum_rows args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum_rows(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < args.ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) args.ne00);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cumsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline_blk = ggml_metal_library_get_pipeline_cumsum_blk(lib, op);

    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_blk)) {
        nth *= 2;
    }

    GGML_ASSERT(ne00 <= nth*nth);

    const int64_t net0 = (ne00 + nth - 1) / nth;
    const int64_t net1 = ne01;
    const int64_t net2 = ne02;
    const int64_t net3 = ne03;

    const uint64_t nbt0 = sizeof(float);
    const uint64_t nbt1 = net0*nbt0;
    const uint64_t nbt2 = net1*nbt1;
    const uint64_t nbt3 = net2*nbt2;

    const size_t smem = GGML_PAD(32*sizeof(float), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    {
        ggml_metal_kargs_cumsum_blk args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.net0 =*/ net0,
            /*.net1 =*/ net1,
            /*.net2 =*/ net2,
            /*.net3 =*/ net3,
            /*.nbt0 =*/ nbt0,
            /*.nbt1 =*/ nbt1,
            /*.nbt2 =*/ nbt2,
            /*.nbt3 =*/ nbt3,
            /*.outb =*/ ne00 > nth,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
    }

    if (ne00 > nth) {
        ggml_metal_op_concurrency_reset(ctx);

        {
            ggml_metal_kargs_cumsum_blk args = {
                /*.ne00 =*/ net0,
                /*.ne01 =*/ net1,
                /*.ne02 =*/ net2,
                /*.ne03 =*/ net3,
                /*.nb00 =*/ nbt0,
                /*.nb01 =*/ nbt1,
                /*.nb02 =*/ nbt2,
                /*.nb03 =*/ nbt3,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
                /*.outb =*/ false,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, net1, net2, net3, nth, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline_add = ggml_metal_library_get_pipeline_cumsum_add(lib, op);

            ggml_metal_kargs_cumsum_add args = {
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne03 =*/ ne03,
                /*.nb00 =*/ nb00,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_add);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
        }
    }

    return 1;
}

int ggml_metal_op_get_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_get_rows(lib, op->src[0]->type);

    // f32 rows with 16-byte-aligned rows (the recurrent states: 786432 floats per row) move as
    // float4: the scalar kernel runs at ~80 GB/s on them
    const bool rows_x4 = op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                         ne00 % 4 == 0 && nb00 == 4 && nb0 == 4 && (nb01 | nb02 | nb03 | nb1 | nb2 | nb3) % 16 == 0 &&
                         ((uintptr_t) op->src[0]->data % 16) == 0 && ((uintptr_t) op->data % 16) == 0 && ne00 >= 4096;
    if (rows_x4) {
        pipeline = ggml_metal_library_get_pipeline(lib, "kernel_get_rows_f32x4");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_get_rows_f32x4", "kernel_get_rows_f32x4", nullptr);
        }
    }

    ggml_metal_kargs_get_rows args = {
        /*.ne00t =*/ rows_x4 ? ne00/4 : ggml_is_quantized(op->src[0]->type) ? ne00/16 : ne00,
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const int nw0 = (args.ne00t + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne10, ne11, ne12, nth, 1, 1);

    return 1;
}

int ggml_metal_op_set_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    {
        static const bool fa_debug = getenv("GGML_FA_DEBUG") != nullptr;
        if (fa_debug) {
            static std::set<std::string> seen;
            const ggml_tensor * a = op->src[0]; const ggml_tensor * b = op->src[1]; const ggml_tensor * d = op;
            char buf[512];
            snprintf(buf, sizeof(buf), "set_rows: src[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] idx[%lld,%lld,%lld,%lld] dst[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] type=%s",
                (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3], (size_t) a->nb[0], (size_t) a->nb[1], (size_t) a->nb[2], (size_t) a->nb[3],
                (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2], (long long) b->ne[3],
                (long long) d->ne[0], (long long) d->ne[1], (long long) d->ne[2], (long long) d->ne[3], (size_t) d->nb[0], (size_t) d->nb[1], (size_t) d->nb[2], (size_t) d->nb[3], ggml_type_name(d->type));
            if (seen.insert(buf).second) { GGML_LOG_INFO("%s\n", buf); }
        }
    }
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op);

    const int32_t nk0 = ne0/ggml_blck_size(op->type);

    int nth = 32; // SIMD width

    while (nth < nk0 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    int nrptg = 1;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1)/nk0;
        nth   = nk0;

        if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nrptg--;
        }
    }

    nth = std::min(nth, nk0);

    ggml_metal_kargs_set_rows args = {
        /*.nk0  =*/ nk0,
        /*.ne01 =*/ ne01,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_diag(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(int32_t,  ne, op, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb, op, nb);

    ggml_metal_kargs_diag args = {
        /*.ne00 =*/ne00,
        /*.ne01 =*/ne01,
        /*.ne02 =*/ne02,
        /*.ne03 =*/ne03,
        /*.nb00 =*/nb00,
        /*.nb01 =*/nb01,
        /*.nb02 =*/nb02,
        /*.nb03 =*/nb03,
        /*.ne0  =*/ne0,
        /*.ne1  =*/ne1,
        /*.ne2  =*/ne2,
        /*.ne3  =*/ne3,
        /*.nb0  =*/nb0,
        /*.nb1  =*/nb1,
        /*.nb2  =*/nb2,
        /*.nb3  =*/nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_diag(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, 32, 1, 1);

    return 1;
}

int ggml_metal_op_lightning_indexer(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32  ||
                k->type == GGML_TYPE_F16  ||
                k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q4_0 ||
                k->type == GGML_TYPE_Q4_1 ||
                k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q5_1 ||
                k->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16);
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    GGML_ASSERT(q->ne[0] == OP_LIGHTNING_INDEXER_DK);
    GGML_ASSERT(q->ne[1] == OP_LIGHTNING_INDEXER_NH);

    ggml_metal_kargs_lightning_indexer args = {
        /*.n_kv      =*/ (int32_t) k->ne[2],
        /*.n_batch   =*/ (int32_t) q->ne[2],
        /*.mask_ne3  =*/ (int32_t) m->ne[3],
        /*.nb1       =*/ op->nb[1],
        /*.nb3       =*/ op->nb[3],
        /*.nbq1      =*/ q->nb[1],
        /*.nbq2      =*/ q->nb[2],
        /*.nbq3      =*/ q->nb[3],
        /*.nbk2      =*/ k->nb[2],
        /*.nbk3      =*/ k->nb[3],
        /*.nbw1      =*/ w->nb[1],
        /*.nbw3      =*/ w->nb[3],
        /*.nbm1      =*/ m->nb[1],
        /*.nbm3      =*/ m->nb[3],
    };

    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k),  2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m),  4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);

    const int nsg   = OP_LIGHTNING_INDEXER_NSG;
    const int nkptg = OP_LIGHTNING_INDEXER_NKPSG*nsg;
    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;

    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc,
            (k->ne[2] + nkptg - 1)/nkptg,
            (q->ne[2] + nbptg - 1)/nbptg,
            q->ne[3], 32, nsg, 1);

    return 1;
}

int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;
    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op->op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            {
                const ggml_tensor * mixes = op->src[0];
                const ggml_tensor * scale = op->src[1];
                const ggml_tensor * base  = op->src[2];

                GGML_ASSERT(mixes->type == GGML_TYPE_F32);
                GGML_ASSERT(scale->type == GGML_TYPE_F32);
                GGML_ASSERT(base->type  == GGML_TYPE_F32);
                GGML_ASSERT(op->type    == GGML_TYPE_F32);
                GGML_ASSERT(mixes->ne[0] == 24);
                GGML_ASSERT(op->ne[0] == 4 && op->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_comb args = {
                    /*.n_tokens =*/ (int32_t) mixes->ne[1],
                    /*.n_iter   =*/ ggml_get_op_params_i32(op, 1),
                    /*.nb_m0    =*/ mixes->nb[0],
                    /*.nb_m1    =*/ mixes->nb[1],
                    /*.nb_s0    =*/ scale->nb[0],
                    /*.nb_b0    =*/ base->nb[0],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mixes), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(base),  3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),    4);

                // One SIMDgroup owns one 4x4 Sinkhorn matrix. Packing up to four
                // independent tokens per threadgroup keeps both decode and prompt
                // dispatches compact without any threadgroup-memory synchronization.
                const int nsg = std::min(4, args.n_tokens);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (args.n_tokens + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];
                const ggml_tensor * weights = op->src[1];

                GGML_ASSERT(x->type       == GGML_TYPE_F32);
                GGML_ASSERT(weights->type == GGML_TYPE_F32);
                GGML_ASSERT(op->type      == GGML_TYPE_F32);
                GGML_ASSERT(x->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_pre args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[2],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_x2    =*/ x->nb[2],
                    /*.nb_w0    =*/ weights->nb[0],
                    /*.nb_w1    =*/ weights->nb[1],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),       1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      3);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * x        = op->src[0];
                const ggml_tensor * residual = op->src[1];
                const ggml_tensor * post     = op->src[2];
                const ggml_tensor * comb     = op->src[3];

                GGML_ASSERT(x->type        == GGML_TYPE_F32);
                GGML_ASSERT(residual->type == GGML_TYPE_F32);
                GGML_ASSERT(post->type     == GGML_TYPE_F32);
                GGML_ASSERT(comb->type     == GGML_TYPE_F32);
                GGML_ASSERT(op->type       == GGML_TYPE_F32);
                GGML_ASSERT(residual->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_post args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[1],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_r0    =*/ residual->nb[0],
                    /*.nb_r1    =*/ residual->nb[1],
                    /*.nb_r2    =*/ residual->nb[2],
                    /*.nb_p0    =*/ post->nb[0],
                    /*.nb_p1    =*/ post->nb[1],
                    /*.nb_c0    =*/ comb->nb[0],
                    /*.nb_c1    =*/ comb->nb[1],
                    /*.nb_c2    =*/ comb->nb[2],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),        1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(residual), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(post),     3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(comb),     4);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),       5);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    return 1;
}

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // softmax

    ggml_metal_kargs_soft_max args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne11        =*/ ne11,
        /*.ne12        =*/ ne12,
        /*.ne13        =*/ ne13,
        /*.nb11        =*/ nb11,
        /*.nb12        =*/ nb12,
        /*.nb13        =*/ nb13,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.scale       =*/ scale,
        /*.max_bias    =*/ max_bias,
        /*.m0          =*/ m0,
        /*.m1          =*/ m1,
        /*.n_head_log2 =*/ n_head_log2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max(lib, op);

    int nth = 32; // SIMD width

    if (ne00%4 == 0) {
        while (nth < ne00/4 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
    };

    // decode/verify widths: one thread per (row, token) with 256-thread threadgroups; the batched
    // kernel at these widths dispatches ne01 x ne02 two-thread threadgroups (480 us/call at 8 seqs)
    if (ne1 >= 1 && ne1 <= 16 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32) {
        // small-op fusion (GGML_FUSE_SMALL bit 32, rewritten graph): src[2] = the state, src[3] = the batch's tokens,
        // src[4..9] = the carry slots (the CPY nodes), src[4]->src[2..] = the carry slots past the six (see
        // GGML_METAL_FUSE_SMALL_CONV_MAX_WB), op_params[0] = apply the silu. One dispatch for the window
        // concat, the conv, the carry and the silu.
        if (op->src[2] && op->src[3]) {
            const ggml_tensor * st = op->src[2];
            const ggml_tensor * x  = op->src[3];
            ggml_metal_kargs_ssm_conv_cat cargs = {};
            cargs.nr      = ne01;
            cargs.n_t     = ne1;
            cargs.nc      = ne10;
            cargs.n_state = st->ne[0];
            cargs.nbs0 = st->nb[0]; cargs.nbs1 = st->nb[1]; cargs.nbs2 = st->nb[2];
            cargs.nbx0 = x->nb[0];  cargs.nbx1 = x->nb[1];  cargs.nbx2 = x->nb[2];
            cargs.nbc1 = nb11;
            cargs.nb0 = nb0; cargs.nb1 = nb1; cargs.nb2 = nb2;
            cargs.silu = ggml_get_op_params_i32(op, 0) == GGML_METAL_FUSE_SMALL_CONV_SILU ? 1 : 0;
            ggml_metal_buffer_id bid_state = {};
            const ggml_tensor * cpys[GGML_METAL_FUSE_SMALL_CONV_MAX_WB];
            int n_cpy = 0;
            for (int k = 4; k < GGML_MAX_SRC && op->src[k]; k++) {
                cpys[n_cpy++] = op->src[k];
            }
            for (int k = 2; op->src[4] && k < GGML_MAX_SRC && op->src[4]->src[k] && n_cpy < GGML_METAL_FUSE_SMALL_CONV_MAX_WB; k++) {
                cpys[n_cpy++] = op->src[4]->src[k];
            }
            for (int k = 0; k < n_cpy; k++) {
                const ggml_tensor * cpy = cpys[k];
                ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(cpy);
                if (cargs.n_wb == 0) {
                    bid_state = bid;
                    cargs.wb_nb1 = cpy->nb[1];
                } else if (bid.metal != bid_state.metal || cpy->nb[1] != cargs.wb_nb1) {
                    GGML_ABORT("ssm_conv cat: state slots in different buffers");
                }
                cargs.wb_col[cargs.n_wb] = (int32_t) (cpy->src[0]->view_offs/sizeof(float));
                cargs.wb_off[cargs.n_wb] = (uint64_t) (bid.offs - bid_state.offs);
                cargs.n_wb++;
            }
            GGML_ASSERT(st->ne[0] + ne1 <= 24);
            const char * kname = "kernel_ssm_conv_f32_f32_rows_cat";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }
            if (ctx->debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: CONCAT + SSM_CONV%s%s\n", __func__, cargs.n_wb ? " + carry" : "", cargs.silu ? " + SILU" : "");
            }
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(st),         1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),          2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         4);
            ggml_metal_encoder_set_buffer(enc, cargs.n_wb ? bid_state : ggml_metal_get_buffer_id(op), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((ne01 + 255)/256), 1, ne02, 256, 1, 1);
            // the absorbed copies' slots are written by this dispatch: register them as destinations for the
            // concurrency tracker (as sources of the conv they only counted as reads)
            for (int k = 0; k < n_cpy; k++) {
                ggml_metal_op_concurrency_add(ctx, cpys[k]);
            }
            return 1;
        }
        // the conv-state carry copies this op absorbs (dropped on the copy side over the same window)
        ggml_metal_kargs_ssm_conv_wb wb = {};
        ggml_metal_buffer_id bid_state = {};
        if (ggml_metal_ssm_conv_wb_enabled()) {
            const ggml_cgraph * gf = ctx->graph();
            const int gi = ctx->node_idx(idx);
            for (int j = gi - 1; j >= 0 && j >= gi - GGML_METAL_SSM_CONV_WB_WINDOW && wb.n_wb < GGML_METAL_SSM_CONV_WB_MAX; j--) {
                const ggml_tensor * cpy = gf->nodes[j];
                if (!ggml_metal_ssm_conv_wb_cpy(cpy, op)) {
                    continue;
                }
                ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(cpy);
                if (wb.n_wb == 0) {
                    bid_state = bid;
                    wb.n_state = (int32_t) cpy->src[0]->ne[0];
                    wb.dst_nb1 = cpy->nb[1];
                } else if (bid.metal != bid_state.metal || cpy->nb[1] != wb.dst_nb1) {
                    GGML_ABORT("ssm_conv wb: state slots in different buffers");
                }
                wb.src_off[wb.n_wb] = (uint64_t) ((const char *) cpy->src[0]->data - (const char *) op->src[0]->data);
                wb.dst_off[wb.n_wb] = (uint64_t) (bid.offs - bid_state.offs);
                wb.n_wb++;
            }
        }
        const char * kname = wb.n_wb ? "kernel_ssm_conv_f32_f32_rows_wb" : "kernel_ssm_conv_f32_f32_rows";
        auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         3);
        if (wb.n_wb) {
            ggml_metal_encoder_set_bytes (enc, &wb, sizeof(wb), 4);
            ggml_metal_encoder_set_buffer(enc, bid_state, 5);
        }
        const int64_t n = (int64_t) ne01*ne1;
        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n + 255)/256), 1, ne02, 256, 1, 1);
        return 1;
    }

    // Use batched kernel for prefill (ne1 > 1) to reduce threadgroup dispatch overhead
    const bool use_batched = (ne1 > 1);

    if (use_batched) {
        // Determine the smallest power of 2 that's >= ne1, but <= 256
        int BATCH_SIZE;
        if      (ne1 > 128) BATCH_SIZE = 256;
        else if (ne1 > 64 ) BATCH_SIZE = 128;
        else if (ne1 > 32 ) BATCH_SIZE = 64;
        else if (ne1 > 16 ) BATCH_SIZE = 32;
        else if (ne1 > 8  ) BATCH_SIZE = 16;
        else if (ne1 > 4  ) BATCH_SIZE = 8;
        else                BATCH_SIZE = 2;

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         3);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne1, ne02, 1, 1, 1);
    }

    return 1;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne4, op->src[4], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb4, op->src[4], nb);
    GGML_TENSOR_LOCALS( int32_t, ne5, op->src[5], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb5, op->src[5], nb);
    GGML_TENSOR_LOCALS( int32_t, ne6, op->src[6], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb6, op->src[6], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * src3 = op->src[3];
    const ggml_tensor * src4 = op->src[4];
    const ggml_tensor * src5 = op->src[5];
    const ggml_tensor * src6 = op->src[6];

    GGML_ASSERT(src3);
    GGML_ASSERT(src4);
    GGML_ASSERT(src5);
    GGML_ASSERT(src6);

    const int64_t d_state      = ne00;
    const int64_t d_inner      = ne01;
    const int64_t n_head       = ne02;
    const int64_t n_group      = ne41;
    const int64_t n_seq_tokens = ne12;
    const int64_t n_seqs       = ne13;
    const int64_t K            = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(op->src[1]) + K*d_state*d_inner*n_head*n_seqs == ggml_nelements(op));

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seqs       =*/ n_seqs,
        /*.K            =*/ K,
        /*.s_off        =*/ ggml_nelements(op->src[1]) * sizeof(float),
        /*.nb00         =*/ nb00,
        /*.nb01         =*/ nb01,
        /*.nb02         =*/ nb02,
        /*.nb03         =*/ nb03,
        /*.nb10         =*/ nb10,
        /*.nb11         =*/ nb11,
        /*.nb12         =*/ nb12,
        /*.ns12         =*/ nb12/nb10,
        /*.nb13         =*/ nb13,
        /*.nb20         =*/ nb20,
        /*.nb21         =*/ nb21,
        /*.ns21         =*/ nb21/nb20,
        /*.nb22         =*/ nb22,
        /*.ne30         =*/ ne30,
        /*.nb31         =*/ nb31,
        /*.nb41         =*/ nb41,
        /*.nb42         =*/ nb42,
        /*.ns42         =*/ nb42/nb40,
        /*.nb43         =*/ nb43,
        /*.nb51         =*/ nb51,
        /*.nb52         =*/ nb52,
        /*.ns52         =*/ nb52/nb50,
        /*.nb53         =*/ nb53,
        /*.nb0          =*/ nb0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_scan(lib, op);

    GGML_ASSERT(d_state <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), 7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         8);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, d_inner, n_head, n_seqs, d_state, 1, 1);

    return 1;
}

int ggml_metal_op_rwkv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t B = op->op == GGML_OP_RWKV_WKV6 ? op->src[5]->ne[1] : op->src[6]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_rwkv(lib, op);

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++);
    if (op->op == GGML_OP_RWKV_WKV7) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &B, sizeof(B), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &T, sizeof(T), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &C, sizeof(C), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &H, sizeof(H), ida++);

    ggml_metal_encoder_dispatch_threadgroups(enc, B * H, 1, 1, C/H, 1, 1);

    return 1;
}

int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;


    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // the graph writes the K snapshots into dst, then copies them into the state cache.
    // write them straight to the cache instead, so ggml_metal_op_encode_impl can drop
    // that copy. the copy sits a few nodes later (the attention output path comes
    // first), so look for it over the same window the copy side uses
    const ggml_tensor * cpy    = nullptr;
    const ggml_tensor * cpy_xk = nullptr;

    if (ggml_metal_gdn_wb_enabled()) {
        const ggml_cgraph * gf = ctx->graph();

        const int gi = ctx->node_idx(idx);

        for (int j = gi + 1; j < gf->n_nodes && j <= gi + GGML_METAL_GDN_WB_WINDOW; j++) {
            if (!cpy && ggml_metal_gdn_wb_op(gf->nodes[j]) == op) {
                cpy = gf->nodes[j];
            }
            if (!cpy_xk && ggml_metal_gdn_xk_op(gf->nodes[j]) == op) {
                cpy_xk = gf->nodes[j];
            }
        }
    }

    const bool fuse_wb = cpy != nullptr;
    const bool fuse_xk = cpy_xk != nullptr;

    // ext semantics
    const bool    ext    = ggml_get_op_params_i32(op, 3) != 0;
    const int32_t n_keep = ext ? ggml_get_op_params_i32(op, 1) : 0;
    const int32_t n_x    = ext ? ggml_get_op_params_i32(op, 2) : 0;
    const int32_t K      = ggml_get_op_params_i32(op, 0);
    const ggml_tensor * xp   = ext ? op->src[6] : nullptr;
    const ggml_tensor * xrep = ext ? op->src[7] : nullptr;
    const ggml_tensor * xrow = ext ? op->src[8] : nullptr;
    const int32_t xp_cap = xp ? (int32_t) xp->ne[1] : 0;
    const int32_t xk_cap = ext ? ggml_get_op_params_i32(op, 4) : 0;
    // a fused SET_ROWS writes the store rows its index names; a fused CPY writes a strided view
    const bool fuse_xk_rows = fuse_xk && cpy_xk->op == GGML_OP_SET_ROWS;
    const ggml_tensor * xwrow = fuse_xk_rows ? cpy_xk->src[1] : nullptr;
    // kept-input region: right after the K snapshots in dst, [seq][token][n_x]
    const uint64_t xk_off_dst = (uint64_t) (ggml_nelements(op->src[2]) + (int64_t) K*ne20*ne20*ne21*ne23)*sizeof(float);
    if (getenv("GGML_GDN_DEBUG")) {
        const ggml_tensor * st = op->src[5];
        fprintf(stderr, "gdn: tok=%lld seqs=%lld K=%d fuse=%d state ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] view_src=%s data_off=%lld | dst ne=[%lld,%lld] %s\n",
            (long long) op->src[2]->ne[2], (long long) op->src[2]->ne[3], ggml_get_op_params_i32(op, 0), (int) fuse_wb,
            (long long) st->ne[0], (long long) st->ne[1], (long long) st->ne[2], (long long) st->ne[3], st->nb[0], st->nb[1], st->nb[2], st->nb[3],
            st->view_src ? st->view_src->name : "-", st->view_src ? (long long) ((char *) st->data - (char *) st->view_src->data) : 0LL,
            (long long) op->ne[0], (long long) op->ne[1], cpy ? cpy->name : "");
    }

    // the kernel writes the state cache, which is not part of this node's ranges,
    // so order it against earlier nodes before touching the encoder
    if ((fuse_wb && !ggml_metal_op_concurrency_check(ctx, cpy)) || (fuse_xk && !ggml_metal_op_concurrency_check(ctx, cpy_xk))) {
        ggml_metal_op_concurrency_reset(ctx);
    }

    // small-op fusion (GGML_FUSE_SMALL bit 16): the gate chain folded into the kernel; g and b are
    // then the raw alpha / beta projections and the chain's nodes are dropped by the encoder
    const bool fuse_gate = op->src[3]->op == GGML_OP_RESHAPE && op->src[3]->src[1] != nullptr && op->src[3]->src[2] != nullptr;
    const ggml_tensor * gt_dtb = fuse_gate ? op->src[3]->src[1] : nullptr;
    const ggml_tensor * gt_av  = fuse_gate ? op->src[3]->src[2] : nullptr;
    if (fuse_gate && ctx->debug_fusion > 1) {
        GGML_LOG_DEBUG("%s: fuse: gate chain (ADD + SOFTPLUS + MUL, SIGMOID) into GATED_DELTA_NET\n", __func__);
    }

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net(lib, op, fuse_wb, ext, fuse_gate);

    int ida = 0;

    ggml_metal_kargs_gated_delta_net args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne20 =*/ ne20,
        /*.ne21 =*/ ne21,
        /*.ne22 =*/ ne22,
        /*.ne23 =*/ ne23,
        /*.nb20 =*/ nb20,
        /*.nb21 =*/ nb21,
        /*.nb22 =*/ nb22,
        /*.nb23 =*/ nb23,
        /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
        /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
        /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.wb_nb1 =*/ fuse_wb ? cpy->nb[1] : 0,
        /*.wb_nb2 =*/ fuse_wb ? cpy->nb[2] : 0,
        /*.n_keep =*/ n_keep,
        /*.n_x    =*/ n_x,
        /*.xp_cap =*/ xp_cap,
        /*.xk_off =*/ fuse_xk ? 0 : xk_off_dst,
        /*.xk_nb1 =*/ fuse_xk ? (fuse_xk_rows ? cpy_xk->src[2]->nb[1] : cpy_xk->nb[2]) : (uint64_t) xk_cap*n_x*sizeof(float),
        /*.xk_nb2 =*/ fuse_xk ? (fuse_xk_rows ? (uint64_t) n_x*sizeof(float) : cpy_xk->nb[1]) : (uint64_t) n_x*sizeof(float),
        /*.has_xrow  =*/ xrow  ? 1 : 0,
        /*.has_xwrow =*/ xwrow ? 1 : 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate (the raw alpha when fused)
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta (the raw beta when fused)
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fuse_wb ? cpy : op), ida++); // snapshot writeback
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xp   ? xp   : op), ida++); // replay inputs
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xrep ? xrep : op), ida++); // replay counts
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fuse_xk ? cpy_xk : op), ida++); // kept inputs
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xrow  ? xrow  : op), ida++); // replay rows
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xwrow ? xwrow : op), ida++); // kept-input rows
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fuse_gate ? gt_dtb : op), ida++); // dt_bias [H]
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fuse_gate ? gt_av  : op), ida++); // A [H]

    const int nsg = pipeline.nsg;
    const int nr  = pipeline.nr0 > 1 ? pipeline.nr0 : 1; // state rows per simdgroup (GGML_GDN_NR)

    ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/(nsg*nr), op->src[2]->ne[1], op->src[2]->ne[3], 32, nsg, 1);

    if (fuse_wb) {
        ggml_metal_op_concurrency_add(ctx, cpy);
    }
    if (fuse_xk) {
        ggml_metal_op_concurrency_add(ctx, cpy_xk);
    }

    return 1;
}

int ggml_metal_op_solve_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_solve_tri args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_solve_tri(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nsg - 1)/nsg, ne02, ne03, 32, nsg, 1);

    return 1;
}

int ggml_metal_op_set(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[1]->type, op->type);

    GGML_ASSERT(ne10 % ggml_blck_size(op->src[1]->type) == 0);

    int64_t nk0 = ne10;
    if (ggml_is_quantized(op->src[1]->type)) {
        nk0 = ne10/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne10/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne11, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[1]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb10,
        /*.nb01 =*/ nb11,
        /*.nb02 =*/ nb12,
        /*.nb03 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ ggml_element_size(op),
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    bid_dst.offs += offs;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne11 + nrptg - 1)/nrptg, ne12, ne13, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // contiguous same-type copies are raw byte moves; the generic kernel does scalar
    // element-wise indexing and runs ~7x below bandwidth on large tensors
    if (op->src[0]->type == op->type &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
        ggml_nbytes(op->src[0]) == ggml_nbytes(op)) {
        const uint64_t nb = ggml_nbytes(op);

        auto pipeline_cont = ggml_metal_library_get_pipeline(lib, "kernel_cpy_cont");
        if (!pipeline_cont.pipeline) {
            pipeline_cont = ggml_metal_library_compile_pipeline(lib, "kernel_cpy_cont", "kernel_cpy_cont", nullptr);
        }

        ggml_metal_kargs_cpy_cont cargs = { /*.nb =*/ nb };

        const int ntg = (int) std::min<uint64_t>((nb/16 + 255)/256, 1024);

        ggml_metal_encoder_set_pipeline(enc, pipeline_cont);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, std::max(ntg, 1), 1, 1, 256, 1, 1);

        return 1;
    }

    // row-contiguous same-type copies with arbitrary outer strides (e.g. the strided 3D
    // recurrent-state snapshot writebacks) are per-row byte moves; the generic kernel's
    // scalar indexing runs ~7x below bandwidth on them
    if (op->src[0]->type == op->type && !ggml_is_quantized(op->type) &&
        ne00 == ne0 && ne01 == ne1 && ne02 == ne2 && ne03 == ne3 &&
        nb00 == ggml_type_size(op->type) && nb0 == ggml_type_size(op->type) &&
        ((uint64_t) ne00*nb00) % 16 == 0 &&
        (nb01 | nb02 | nb03 | nb1 | nb2 | nb3) % 16 == 0 &&
        ((uintptr_t) op->src[0]->data % 16) == 0 && ((uintptr_t) op->data % 16) == 0) {
        auto pipeline_rows = ggml_metal_library_get_pipeline(lib, "kernel_cpy_cont_rows");
        if (!pipeline_rows.pipeline) {
            pipeline_rows = ggml_metal_library_compile_pipeline(lib, "kernel_cpy_cont_rows", "kernel_cpy_cont_rows", nullptr);
        }

        const uint64_t nb_row = (uint64_t) ne00*nb00;

        ggml_metal_kargs_cpy_cont_rows cargs = {
            /*.nb_row =*/ nb_row,
            /*.ne2    =*/ ne2,
            /*.nb1    =*/ nb1,
            /*.nb2    =*/ nb2,
            /*.nb3    =*/ nb3,
            /*.nb01   =*/ nb01,
            /*.nb02   =*/ nb02,
            /*.nb03   =*/ nb03,
        };

        const int ntg = (int) std::min<uint64_t>((nb_row/16 + 255)/256, 1024);

        ggml_metal_encoder_set_pipeline(enc, pipeline_rows);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, std::max(ntg, 1), ne1, ne2*ne3, 256, 1, 1);

        return 1;
    }

    // strided f32 source -> contiguous f32 destination, rows not 16-byte aligned (the conv-state
    // updates: [3,10240,S] views with 28-byte row stride): scalar flat copy, one thread per element
    if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op) && !ggml_is_contiguous(op->src[0]) &&
        ggml_nelements(op) == ggml_nelements(op->src[0]) && nb00 == 4 &&
        !(ne00 % 4 == 0 && (nb01 | nb02 | nb03) % 16 == 0 && ((uintptr_t) op->src[0]->data % 16) == 0 && ((uintptr_t) op->data % 16) == 0)) {
        auto pipeline_g = ggml_metal_library_get_pipeline(lib, "kernel_cpy_f32_gather");
        if (!pipeline_g.pipeline) {
            pipeline_g = ggml_metal_library_compile_pipeline(lib, "kernel_cpy_f32_gather", "kernel_cpy_f32_gather", nullptr);
        }
        ggml_metal_kargs_cpy_gather_x4 gargs = {
            /*.ne00x4 =*/ ne00, // element count along dim 0 for the scalar kernel
            /*.ne01   =*/ ne01,
            /*.ne02   =*/ ne02,
            /*.ne03   =*/ ne03,
            /*.nb01   =*/ nb01,
            /*.nb02   =*/ nb02,
            /*.nb03   =*/ nb03,
        };
        const int64_t n = ggml_nelements(op);
        ggml_metal_encoder_set_pipeline(enc, pipeline_g);
        ggml_metal_encoder_set_bytes   (enc, &gargs, sizeof(gargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n + 255)/256), 1, 1, 256, 1, 1);
        return 1;
    }

    // strided f32 source -> contiguous f32 destination with the same element count: one thread
    // per float4 over a flat grid. The generic kernel dispatches one threadgroup per source row,
    // which for the GDN state writeback ([128,128,48,S] head-interleaved view -> cache rows) is
    // 6144 x S threadgroups of 512 bytes: 210 us per layer at 8 seqs, launch-bound
    if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op) && !ggml_is_contiguous(op->src[0]) &&
        ggml_nelements(op) == ggml_nelements(op->src[0]) &&
        nb00 == 4 && ne00 % 4 == 0 && (nb01 | nb02 | nb03) % 16 == 0 &&
        ((uintptr_t) op->src[0]->data % 16) == 0 && ((uintptr_t) op->data % 16) == 0) {
        auto pipeline_g = ggml_metal_library_get_pipeline(lib, "kernel_cpy_f32_gather_x4");
        if (!pipeline_g.pipeline) {
            pipeline_g = ggml_metal_library_compile_pipeline(lib, "kernel_cpy_f32_gather_x4", "kernel_cpy_f32_gather_x4", nullptr);
        }
        ggml_metal_kargs_cpy_gather_x4 gargs = {
            /*.ne00x4 =*/ ne00/4,
            /*.ne01   =*/ ne01,
            /*.ne02   =*/ ne02,
            /*.ne03   =*/ ne03,
            /*.nb01   =*/ nb01,
            /*.nb02   =*/ nb02,
            /*.nb03   =*/ nb03,
        };
        const int64_t n = ggml_nelements(op)/4;
        ggml_metal_encoder_set_pipeline(enc, pipeline_g);
        ggml_metal_encoder_set_bytes   (enc, &gargs, sizeof(gargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n + 255)/256), 1, 1, 256, 1, 1);
        return 1;
    }

    // chunk-contiguous same-type copies whose shapes differ (the GDN state writeback: a
    // [128,128,48,S] view of the kernel output into the [786432,S] cache rows): each side is a
    // run of equal-size contiguous chunks with one outer stride; move them as rows
    {
        auto chunks = [](const ggml_tensor * t, uint64_t & chunk_bytes, int64_t & count, uint64_t & stride) {
            const uint64_t ts = ggml_type_size(t->type);
            if (t->nb[0] != ts) return false;
            uint64_t chunk = (uint64_t) t->ne[0]; int d = 1;
            while (d < 4 && t->nb[d] == chunk*ts) { chunk *= t->ne[d]; d++; }
            count = 1; stride = 0; int n_outer = 0;
            for (int k = d; k < 4; ++k) { if (t->ne[k] > 1) { n_outer++; count = t->ne[k]; stride = t->nb[k]; } }
            if (n_outer > 1) return false;
            chunk_bytes = chunk*ts;
            return true;
        };
        uint64_t cs = 0, cd = 0, ss = 0, sd = 0; int64_t ns = 0, nd = 0;
        const bool ok_shape = op->src[0]->type == op->type && !ggml_is_quantized(op->type) &&
            chunks(op->src[0], cs, ns, ss) && chunks(op, cd, nd, sd);
        // a fully contiguous side is one big chunk: split it to match the other side's chunking
        if (ok_shape && nd == 1 && ns > 1 && cd == cs*ns) { nd = ns; cd = cs; sd = cs; }
        if (ok_shape && ns == 1 && nd > 1 && cs == cd*nd) { ns = nd; cs = cd; ss = cd; }
        if (ok_shape &&
            cs == cd && ns == nd && cs % 16 == 0 && (ss | sd) % 16 == 0 &&
            ((uintptr_t) op->src[0]->data % 16) == 0 && ((uintptr_t) op->data % 16) == 0) {
            auto pipeline_rows = ggml_metal_library_get_pipeline(lib, "kernel_cpy_cont_rows");
            if (!pipeline_rows.pipeline) {
                pipeline_rows = ggml_metal_library_compile_pipeline(lib, "kernel_cpy_cont_rows", "kernel_cpy_cont_rows", nullptr);
            }
            ggml_metal_kargs_cpy_cont_rows cargs = {
                /*.nb_row =*/ cs,
                /*.ne2    =*/ 1,
                /*.nb1    =*/ sd,
                /*.nb2    =*/ 0,
                /*.nb3    =*/ 0,
                /*.nb01   =*/ ss,
                /*.nb02   =*/ 0,
                /*.nb03   =*/ 0,
            };
            const int ntg = (int) std::min<uint64_t>((cs/16 + 255)/256, 1024);
            ggml_metal_encoder_set_pipeline(enc, pipeline_rows);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
            ggml_metal_encoder_dispatch_threadgroups(enc, std::max(ntg, 1), (int) ns, 1, 256, 1, 1);
            return 1;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    int64_t nk0 = ne00;
    if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne01, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_pool_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t s0 = opts[2];
    const int32_t p0 = opts[3];

    const int64_t IW = op->src[0]->ne[0];
    const int64_t OW = op->ne[0];

    const int64_t np = ggml_nelements(op);

    ggml_metal_kargs_pool_1d args_pool_1d = {
        /* .k0 = */  k0,
        /* .s0 = */  s0,
        /* .p0 = */  p0,
        /* .IW = */  IW,
        /* .OW = */  OW,
        /* .np = */  np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_1d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// supported FWHT sizes, must stay in sync with the
// kernel_fwht_f32_<N> templates in ggml-metal.metal
static bool ggml_metal_fwht_supported_size(int64_t n) {
    return n == 64 || n == 128 || n == 256 || n == 512;
}

int ggml_metal_op_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_tensor * src1 = op->src[1];

    const int64_t n = src1->ne[0];
    const int64_t nrows = ggml_nrows(src1);

    ggml_metal_kargs_fwht args = {
        /*.nrows = */ (int32_t) nrows,
    };

    auto pipeline = ggml_metal_library_get_pipeline_fwht(lib, n);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src1), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);

    const int th_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    const int simd_size = 32;

    int sg_per_tg = 2;
    sg_per_tg = std::min(sg_per_tg, th_max/simd_size);
    sg_per_tg = std::max(sg_per_tg, 1);

    const int64_t n_tg = (nrows + sg_per_tg - 1) / sg_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, 32*sg_per_tg, 1, 1);

    return 1;
}

int ggml_metal_op_pool_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t k1 = opts[2];
    const int32_t s0 = opts[3];
    const int32_t s1 = opts[4];
    const int32_t p0 = opts[5];
    const int32_t p1 = opts[6];

    const int64_t IH = op->src[0]->ne[1];
    const int64_t IW = op->src[0]->ne[0];

    const int64_t N  = op->ne[3];
    const int64_t OC = op->ne[2];
    const int64_t OH = op->ne[1];
    const int64_t OW = op->ne[0];

    const int64_t np = N * OC * OH * OW;

    ggml_metal_kargs_pool_2d args_pool_2d = {
        /* .k0 = */ k0,
        /* .k1 = */ k1,
        /* .s0 = */ s0,
        /* .s1 = */ s1,
        /* .p0 = */ p0,
        /* .p1 = */ p1,
        /* .IH = */ IH,
        /* .IW = */ IW,
        /* .OH = */ OH,
        /* .OW = */ OW,
        /* .np = */ np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_2d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_2d, sizeof(args_pool_2d), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// convert f32 src1 to f16 for the small-batch mul_mv_ext kernels (fewer y load instructions)
static bool ggml_metal_mul_mat_use_f16_src1_n(const ggml_tensor * op, int64_t ne11) {
    static const int env = getenv("GGML_MV_EXT_F16Y") ? atoi(getenv("GGML_MV_EXT_F16Y")) : 1;
    if (env == 0 && !ggml_metal_is_soa_type(op->src[0]->type)) {
        return false;
    }
    if (op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[0]->ne[0] % 128 != 0) {
        return false;
    }
    if (ne11 < 2 || ne11 > 8) {
        return false;
    }
    switch (op->src[0]->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_0_SOA:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_XS_SOA:
        case GGML_TYPE_Q4_K_SOA:
        case GGML_TYPE_Q5_K_SOA:
        // the remaining stored UD formats: encode forces f16 activations at widths 2..8 (stored_kq)
        case GGML_TYPE_IQ4_NL_SOA:
        case GGML_TYPE_Q3_K_SOA:
        case GGML_TYPE_Q6_K_SOA:
        case GGML_TYPE_IQ3_S_SOA:
            return true;
        default:
            return false;
    }
}

static bool ggml_metal_mul_mat_use_f16_src1(const ggml_tensor * op) {
    return ggml_metal_mul_mat_use_f16_src1_n(op, op->src[1]->ne[1]);
}

// stored-SoA weights fold a broadcast [K, T, S] activation into [K, T*S] columns at encode time
// (ggml_metal_op_mul_mat); every shape-dependent decision here has to see the folded column count
static bool ggml_metal_mul_mat_soa_folds(const ggml_tensor * op) {
    return ggml_metal_is_soa_type(op->src[0]->type) &&
           op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 &&
           (op->src[1]->ne[2] > 1 || op->src[1]->ne[3] > 1) &&
           ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
}

static int64_t ggml_metal_mul_mat_eff_ne11(const ggml_tensor * op) {
    return ggml_metal_mul_mat_soa_folds(op) ? op->src[1]->ne[1]*op->src[1]->ne[2]*op->src[1]->ne[3] : op->src[1]->ne[1];
}

// the fold itself: the 2D op the encoder actually routes ([K, T*S] activation, [M, T*S] output). Shared by
// ggml_metal_op_mul_mat and the alloc-size query so both see the same shape - the 2026-09-23 multi-slot
// hunt (perf/slot-mix.md): the encoder folded a per-sequence projection, took the GGML_MM_F16B mm route and
// cast T*S columns into the scratch behind dst, while the alloc-size query saw the 3D op, failed the mm
// gate (ne12 > 1) and reserved nothing -> the cast overwrote the tensors behind dst (garbage logits,
// NaN drafter caches) or unmapped memory (the GPU hang) in every multi-sequence graph.
static void ggml_metal_mul_mat_fold(const ggml_tensor * op, ggml_tensor & dstf, ggml_tensor & src1f) {
    src1f = *op->src[1];
    dstf  = *op;
    src1f.ne[1] = op->src[1]->ne[1]*op->src[1]->ne[2]*op->src[1]->ne[3];
    src1f.ne[2] = 1; src1f.ne[3] = 1;
    src1f.nb[2] = src1f.nb[1]*src1f.ne[1]; src1f.nb[3] = src1f.nb[2];
    dstf.ne[1] = op->ne[1]*op->ne[2]*op->ne[3];
    dstf.ne[2] = 1; dstf.ne[3] = 1;
    dstf.nb[2] = dstf.nb[1]*dstf.ne[1]; dstf.nb[3] = dstf.nb[2];
    dstf.src[1] = &src1f;
}

// prefill-side f16 activations (perf/ud-model.md step 10, GGML_MM_F16B=1): the mul_mm tile converts
// its B operand to half at staging anyway, so casting src1 once into the scratch and running the
// *_f16 tile is byte-identical and skips the per-K-step convert plus half the B bytes. Must agree
// with the encode-time route in ggml_metal_op_mul_mat (same gate, same GGML_MM_MIN).
static bool ggml_metal_mul_mat_use_f16_src1_mm(const ggml_tensor * op) {
    static const int env = getenv("GGML_MM_F16B") ? atoi(getenv("GGML_MM_F16B")) : 0;
    static const int ne11_mm_min = getenv("GGML_MM_MIN") ? atoi(getenv("GGML_MM_MIN")) : 8;
    static const bool acc_half = getenv("GGML_MM_ACC_HALF") != nullptr && atoi(getenv("GGML_MM_ACC_HALF")) != 0;
    if (env == 0 || op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_is_transposed(op->src[0]) || ggml_is_transposed(op->src[1]) || op->src[0]->ne[0] < 64 || op->src[1]->ne[1] <= ne11_mm_min) {
        return false;
    }
    if (op->src[1]->ne[2] != 1 || op->src[1]->ne[3] != 1 || op->src[0]->ne[2] != 1 || op->src[0]->ne[3] != 1 || !ggml_is_contiguous(op->src[1]) || (op->src[1]->ne[0]*op->src[1]->ne[1]) % 8 != 0) {
        return false;
    }
    switch (op->src[0]->type) {
        case GGML_TYPE_Q4_0: (void) acc_half; return true; // acch tiles have f16-B instantiations too
        case GGML_TYPE_Q4_0_SOA: return true;              // the stored file, same tiles (ud-model.md step 16 F)
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS_SOA:
        case GGML_TYPE_Q4_K_SOA:
        case GGML_TYPE_Q5_K_SOA:
        case GGML_TYPE_IQ4_NL_SOA:
        case GGML_TYPE_Q3_K_SOA:
        case GGML_TYPE_Q6_K_SOA:
        case GGML_TYPE_IQ3_S_SOA:
            return true;
        default:
            return false;
    }
}

// GGML_MM_SKINNY_HALFB=1 (perf/kernel-perf-model.md 2026-11-01): the generic skinny tile (widths 6..8 of the stored ud formats) reads
// its activations from a half copy made by kernel_cvt_f32_f16_cont into the scratch after dst - the mul_mv f16y copy's mechanism.
// Evaluated at ALLOCATION time (the scratch) and at ENCODE time (the route) and must agree: it is deliberately a superset of the
// encode-time route (device props and the width cap are not checked here; a reserved-but-unused scratch is harmless, an unreserved
// one overwrites the next tensor - the 2026-09-04 trap).
// =1: read src1's f16 TWIN when its producer wrote one (GGML_FUSE_SMALL bit 1, no cast and no barrier of our own) - the form that
//     pays in the graph; =2: cast into the scratch after dst + concurrency reset before every skinny op (the first form, 2026-11-01:
//     -3.5% per call but -4.4% t/s on the width-8 round: the reset breaks the concurrency groups the skinny ops live in)
static int ggml_metal_mul_mat_skinny_halfb_mode(void) {
    static const int env_halfb = getenv("GGML_MM_SKINNY_HALFB") ? atoi(getenv("GGML_MM_SKINNY_HALFB")) : 0;
    return env_halfb;
}
static bool ggml_metal_mul_mat_skinny_halfb(const ggml_tensor * op) {
    const int env_halfb = ggml_metal_mul_mat_skinny_halfb_mode();
    if (env_halfb != 2 || op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    static const int env_mm_skinny_gen = getenv("GGML_MM_SKINNY_GEN") ? atoi(getenv("GGML_MM_SKINNY_GEN")) : 0;
    static const char * env_gen_types = getenv("GGML_MM_SKINNY_GEN_TYPES");
    const bool gen_kq_only = env_gen_types && strcmp(env_gen_types, "kq") == 0;
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = ggml_metal_mul_mat_eff_ne11(op);
    const ggml_type t0base = ggml_metal_soa_base_type(op->src[0]->type);
    const bool generic_skinny = env_mm_skinny_gen > 0 && ne11 >= std::max(2, env_mm_skinny_gen) && ne11 <= 8 &&
                                ne00 % 64 == 0 && ne00 % ggml_blck_size(op->src[0]->type) == 0 &&
                                (t0base == GGML_TYPE_Q4_K  || t0base == GGML_TYPE_Q5_K  || t0base == GGML_TYPE_IQ4_XS ||
                                 (!gen_kq_only &&
                                  (t0base == GGML_TYPE_Q8_0  || t0base == GGML_TYPE_Q3_K  ||
                                   t0base == GGML_TYPE_Q6_K  || t0base == GGML_TYPE_IQ3_S ||
                                   t0base == GGML_TYPE_IQ4_NL)));
    if (!generic_skinny) {
        return false;
    }
    // the contiguous cast's conditions (the f16y copy's cvt_cont)
    const ggml_tensor * s1 = op->src[1];
    const int64_t ny = s1->ne[0]*s1->ne[1]*s1->ne[2]*s1->ne[3];
    return s1->nb[0] == sizeof(float) && s1->nb[1] == (size_t) s1->ne[0]*sizeof(float) &&
           s1->nb[2] == (size_t) s1->ne[0]*s1->ne[1]*sizeof(float) && s1->nb[3] == (size_t) s1->ne[0]*s1->ne[1]*s1->ne[2]*sizeof(float) &&
           ny % 4 == 0;
}

size_t ggml_metal_op_mul_mat_extra_src1f16(const ggml_tensor * op) {
    if (ggml_metal_mul_mat_skinny_halfb(op)) {
        return GGML_PAD(ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 32);
    }
    if (ggml_metal_mul_mat_use_f16_src1_mm(op)) {
        return GGML_PAD(ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 32);
    }
    // a folded per-sequence projection is routed as its 2D fold: ask the mm gate about THAT shape (the fix of
    // 2026-09-23, see ggml_metal_mul_mat_fold); the element count is the same either way
    if (ggml_metal_mul_mat_soa_folds(op)) {
        ggml_tensor src1f, dstf;
        ggml_metal_mul_mat_fold(op, dstf, src1f);
        if (ggml_metal_mul_mat_use_f16_src1_mm(&dstf)) {
            return GGML_PAD(ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 32);
        }
    }
    // the f16 activation scratch lives right after dst; this must match the encode-time route
    // (the fold made a [K,1,S] projection a 3-column f16y op while this reserved nothing: the
    // convert then wrote S*K halves over the next tensor - found by the 2026-09-04 in-place state hunt)
    const int64_t ne11 = ggml_metal_mul_mat_eff_ne11(op);
    if (op->src[0]->type == GGML_TYPE_Q4_0_SOA && (ne11 == 2 || ne11 >= 6)) {
        return 0;
    }
    if (ggml_metal_is_kq_soa_type(op->src[0]->type) && ne11 == 1) {
        return 0;
    }
    if (!ggml_metal_mul_mat_use_f16_src1_n(op, ne11)) {
        return 0;
    }
    return GGML_PAD(ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 32);
}

// GGML_MM_SKINNY_KS=2|4|8|16 (+ GGML_MM_SKINNY_KS_MODE=1|2, default 2): the split-K forms of the q4_0 SoA skinny tile for the
// small-row matmuls that run alone in their concurrency group (perf/splitk-single-op.md, 2026-11-10). Routed for stored
// Q4_0_SOA rows, 2D, widths 6..8, GGML_MM_SKINNY_KS_NE01_MIN (5120) <= ne01 <= GGML_MM_SKINNY_KS_NE01 (5120), K of at least
// GGML_MM_SKINNY_KS_K (6144) in slices of at least GGML_MM_SKINNY_KS_KMIN (256) activations that are whole 64-K steps: in the
// Qwen3.8 graphs that is ffn_down and the attention / GDN out projections, which run alone. The gate is by shape because
// mode 2's barrier ends the concurrency group: on a row that shares its group (the drafter's 5120x4096 attn_q with k and v)
// it cost +35 us per group (2026-11-10). Changes the K summation order: not byte-identical.
// Decided from the op alone: the allocation (mode 2's partials live after dst) and the encode must agree, so both pass the
// op the encoder routes - the 2D fold of a [K, T, S] activation (ggml_metal_op_mul_mat_extra_splitk).
static int ggml_metal_mul_mat_skinny_ks_mode(void) {
    static const int env_mode = getenv("GGML_MM_SKINNY_KS_MODE") ? atoi(getenv("GGML_MM_SKINNY_KS_MODE")) : 2;
    return env_mode == 1 ? 1 : 2;
}

static int ggml_metal_mul_mat_skinny_ks(const ggml_tensor * op) {
    static const int env_ks      = getenv("GGML_MM_SKINNY_KS")          ? atoi(getenv("GGML_MM_SKINNY_KS"))          : 0;
    static const int env_ne01    = getenv("GGML_MM_SKINNY_KS_NE01")     ? atoi(getenv("GGML_MM_SKINNY_KS_NE01"))     : 5120;
    static const int env_ne01min = getenv("GGML_MM_SKINNY_KS_NE01_MIN") ? atoi(getenv("GGML_MM_SKINNY_KS_NE01_MIN")) : 5120;
    static const int env_kmin    = getenv("GGML_MM_SKINNY_KS_KMIN")     ? atoi(getenv("GGML_MM_SKINNY_KS_KMIN"))     : 256;
    static const int env_k       = getenv("GGML_MM_SKINNY_KS_K")        ? atoi(getenv("GGML_MM_SKINNY_KS_K"))        : 6144;
    static const int env_gen     = getenv("GGML_MM_SKINNY_GEN")         ? atoi(getenv("GGML_MM_SKINNY_GEN"))         : 0;
    if (env_ks != 2 && env_ks != 4 && env_ks != 8 && env_ks != 16) {
        return 0;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || s1->type != GGML_TYPE_F32) {
        return 0;
    }
    // the q4_0 SoA tile (slices of whole 64-K steps), or the generic tile over the stored SoA formats of the ud line in
    // mode 2 (slices of whole 256-element superblocks; the route's own gate is GGML_MM_SKINNY_GEN)
    const bool q4s = s0->type == GGML_TYPE_Q4_0_SOA;
    const bool gen = !q4s && ggml_metal_mul_mat_skinny_ks_mode() == 2 && env_gen > 0 && s1->ne[1] >= std::max(2, env_gen) &&
                     (s0->type == GGML_TYPE_Q4_K_SOA || s0->type == GGML_TYPE_Q5_K_SOA || s0->type == GGML_TYPE_IQ4_XS_SOA);
    if (!q4s && !gen) {
        return 0;
    }
    if (s0->ne[2] != 1 || s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1) {
        return 0;
    }
    if (s1->ne[1] < 6 || s1->ne[1] > 8 || s0->ne[1] > env_ne01 || s0->ne[1] < env_ne01min || s0->ne[0] < env_k) {
        return 0;
    }
    if (ggml_is_transposed(s0) || ggml_is_transposed(s1) || !ggml_is_contiguous(s1)) {
        return 0;
    }
    // the largest slice count up to the env's that cuts K on the format's block boundary
    const int64_t step = q4s ? 64 : 256;
    for (int ks = env_ks; ks >= 2; ks /= 2) {
        if (s0->ne[0] % (step*ks) == 0 && s0->ne[0]/ks >= env_kmin) {
            return ks;
        }
    }
    return 0;
}

size_t ggml_metal_op_mul_mat_extra_splitk(const ggml_tensor * op) {
    // the encoder routes a folded per-sequence projection as its 2D fold (ggml_metal_mul_mat_fold): ask about THAT shape.
    // Asking about the 3D op reserved nothing while the encoder split the fold and wrote ks partials behind dst - garbage
    // logits on ud, a GPU hang on q4 in every multi-sequence graph of 6..8 columns (2026-11-12, the 2026-09-23 defect again)
    int ks;
    if (ggml_metal_mul_mat_soa_folds(op)) {
        ggml_tensor src1f, dstf;
        ggml_metal_mul_mat_fold(op, dstf, src1f);
        ks = ggml_metal_mul_mat_skinny_ks(&dstf);
    } else {
        ks = ggml_metal_mul_mat_skinny_ks(op);
    }
    if (ks == 0 || ggml_metal_mul_mat_skinny_ks_mode() != 2) {
        return 0;
    }
    return GGML_PAD((size_t) ks*ggml_nbytes(op), 32);
}

static bool ggml_metal_mul_mat_soa_w4_rows(int64_t ne01) {
    // GGML_MV_SOA_WL_XL=1 extends the whitelist beyond the six verify projections:
    // the 248320-vocab lm_head (target AND drafter share the shape) and the drafter's
    // 4096-row projection. Sub-16M shapes (1024/1280/256 rows) stay excluded - the
    // f16y size gate blocks them before this list is consulted anyway.
    static const int env_xl = getenv("GGML_MV_SOA_WL_XL") ? atoi(getenv("GGML_MV_SOA_WL_XL")) : 0;
    switch (ne01) {
        case  5120:
        case  6144:
        case 10240:
        case 12288:
        case 17408:
            return true;
        case   4096:
        case 248320:
            return env_xl != 0;
        default:
            return false;
    }
}

// weight-repack probe: redirect an immutable 2D q4_0 weight to a persistent
// deinterleaved side buffer ([d x nblk][pad16][qs x nblk] per row), encoding the one-time repack
// kernel on first use. GGML_MV_REPACK=2 also permits non-weight buffers for correctness tests.
// Pin XL tensors to SoA because the lm_head runs before the first verify. GGML_MV_SOA_PIN
// extends that policy to every eligible row count for adaptive widths: a first-call DI
// repack would otherwise lock later SoA routes out for the process lifetime. Consumers
// without an SoA kernel fall back to the original weights.
static bool ggml_metal_op_mul_mat_try_repack_q4_0(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id & bid_src0, uint64_t & nb01_eff, bool * repack_soa = nullptr) {
    if (repack_soa) {
        *repack_soa = false;
    }

    // Q4_0_SOA is already in its final persistent layout. The model buffer is
    // used directly; no private side allocation or repack dispatch is needed.
    if (op->src[0]->type == GGML_TYPE_Q4_0_SOA) {
        if (repack_soa) {
            *repack_soa = true;
        }
        return true;
    }

    static const int env_repack = getenv("GGML_MV_REPACK") ? atoi(getenv("GGML_MV_REPACK")) : 0;
    static const int env_skinny_n16_rp = getenv("GGML_MM_SKINNY_N16") ? atoi(getenv("GGML_MM_SKINNY_N16")) : 0; // runtime-repack SoA also serves the 16-column tile
    static const int env_soa_pin = getenv("GGML_MV_SOA_PIN") ? atoi(getenv("GGML_MV_SOA_PIN")) : 0;
    static const int env_skinny_soa = getenv("GGML_MM_SKINNY_SOA") ? atoi(getenv("GGML_MM_SKINNY_SOA")) : 0;
    static const int env_soa_w3 = getenv("GGML_MV_SOA_W3") ? atoi(getenv("GGML_MV_SOA_W3")) : 0;
    static const int env_soa_w4 = getenv("GGML_MV_SOA_W4") ? atoi(getenv("GGML_MV_SOA_W4")) : 0;
    static const int env_soa_w5 = getenv("GGML_MV_SOA_W5") ? atoi(getenv("GGML_MV_SOA_W5")) : 0;
    static const int env_soa_w6 = getenv("GGML_MV_SOA_W6") ? atoi(getenv("GGML_MV_SOA_W6")) : 0;
    static const int env_soa_w7 = getenv("GGML_MV_SOA_W7") ? atoi(getenv("GGML_MV_SOA_W7")) : 0;
    const bool soa_width = (env_soa_w3 && op->src[1]->ne[1] == 3) ||
                           (env_soa_w4 && op->src[1]->ne[1] == 4) || (env_soa_w5 && op->src[1]->ne[1] == 5) ||
                           (repack_soa && env_skinny_soa && op->src[1]->ne[1] >= 6 && op->src[1]->ne[1] <= (env_skinny_n16_rp ? 16 : 8)) ||
                           (env_soa_w6 && op->src[1]->ne[1] == 6) || (env_soa_w7 && op->src[1]->ne[1] == 7);
    const bool soa_shape = op->src[1]->ne[2] == 1 &&
                           op->src[1]->ne[3] == 1 && op->src[0]->ne[0]%64 == 0 &&
                           ggml_metal_mul_mat_soa_w4_rows(op->src[0]->ne[1]);
    const bool use_soa = soa_width && soa_shape;
    const bool any_soa = env_skinny_soa || env_soa_w3 || env_soa_w4 || env_soa_w5 || env_soa_w6 || env_soa_w7;
    const bool pin_soa = any_soa && soa_shape &&
                         (env_soa_pin || op->src[0]->ne[1] == 4096 || op->src[0]->ne[1] == 248320);
    const bool create_soa = use_soa || pin_soa;

    if (!(env_repack &&
          op->src[0]->type == GGML_TYPE_Q4_0 &&
          op->src[0]->buffer && (env_repack == 2 || op->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) &&
          !op->src[0]->view_src && op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1)) {
        return false;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    const int      nblk = ne00/32;
    const uint64_t doff = ((2*(uint64_t) nblk + 15)/16)*16;
    const uint64_t nbd1 = create_soa ? 18*(uint64_t) nblk : doff + 16*(uint64_t) nblk;

    bool is_new = false;
    ggml_metal_buffer_id bid_di = ggml_metal_device_get_repack_buffer(ctx->dev, op->src[0], nbd1*ne01, create_soa, &is_new);
    if (!bid_di.metal) {
        return false;
    }

    if (is_new) {
        auto pipeline_rp = create_soa ? ggml_metal_library_get_pipeline_repack_q4_0_soa(lib) :
                                        ggml_metal_library_get_pipeline_repack_q4_0_di(lib);

        ggml_metal_kargs_repack_q4_0_di rargs = {
            /*.nblk =*/ nblk,
            /*.ne01 =*/ (int32_t) ne01,
            /*.nb01 =*/ op->src[0]->nb[1],
            /*.nbd1 =*/ nbd1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_rp);
        ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_di,   2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nblk + 31)/32, ne01, 1, 32, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    // SoA is pinned, but this consumer reads DI: use the original weights.
    if (create_soa != use_soa) {
        return false;
    }

    bid_src0 = bid_di;
    nb01_eff = nbd1;
    if (repack_soa) {
        *repack_soa = use_soa;
    }

    return true;
}

// UD line (perf/ud-model.md step 6): iq4_xs weights -> persistent SoA side buffer for the
// width-4 scalar kernels. Layout per row (nsb = ne00/256): halfs=false [half d x nsb]
// [int8 (ls-32) x 8*nsb][pad16][uint pack8 x 32*nsb]; halfs=true [half d*(ls-32) x 8*nsb]
// [uint pack8 x 32*nsb]. Cached per tensor like the q4_0 repack; other widths keep reading
// the original weights, so there is no layout conflict to detect.
static bool ggml_metal_op_mul_mat_try_repack_iq4_xs(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id & bid_src0, uint64_t & nb01_eff, bool halfs) {
    static const int env_repack = getenv("GGML_MV_REPACK") ? atoi(getenv("GGML_MV_REPACK")) : 0;
    if (!(op->src[0]->type == GGML_TYPE_IQ4_XS &&
          op->src[0]->buffer && (env_repack == 2 || op->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) &&
          !op->src[0]->view_src && op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 && op->src[0]->ne[0] % 256 == 0)) {
        return false;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    const int      nsb  = ne00/256;
    const uint64_t doff = halfs ? 16*(uint64_t) nsb : ((10*(uint64_t) nsb + 15)/16)*16;
    const uint64_t nbd1 = doff + 128*(uint64_t) nsb;

    bool is_new = false;
    ggml_metal_buffer_id bid_di = ggml_metal_device_get_repack_buffer(ctx->dev, op->src[0], nbd1*ne01, true, &is_new);
    if (!bid_di.metal) {
        return false;
    }

    if (is_new) {
        auto pipeline_rp = ggml_metal_library_get_pipeline_repack_iq4_xs_soa(lib, halfs);

        ggml_metal_kargs_repack_q4_0_di rargs = {
            /*.nblk =*/ nsb,
            /*.ne01 =*/ (int32_t) ne01,
            /*.nb01 =*/ op->src[0]->nb[1],
            /*.nbd1 =*/ nbd1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_rp);
        ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_di,   2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nsb + 31)/32, ne01, 1, 32, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    bid_src0 = bid_di;
    nb01_eff = nbd1;
    return true;
}

// q4_K / q5_K -> SoA side buffer for the width-4 kernels (UD line). Row layout in the shader header.
static bool ggml_metal_op_mul_mat_try_repack_kq(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id & bid_src0, uint64_t & nb01_eff, bool halfs) {
    static const int env_repack = getenv("GGML_MV_REPACK") ? atoi(getenv("GGML_MV_REPACK")) : 0;
    const bool hb = op->src[0]->type == GGML_TYPE_Q5_K;
    if (!((op->src[0]->type == GGML_TYPE_Q4_K || hb) &&
          op->src[0]->buffer && (env_repack == 2 || op->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) &&
          !op->src[0]->view_src && op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1 && op->src[0]->ne[0] % 256 == 0)) {
        return false;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    const int      nsb  = ne00/256;
    const uint64_t doff = halfs ? 32*(uint64_t) nsb : ((20*(uint64_t) nsb + 15)/16)*16;
    const uint64_t nbd1 = doff + 128*(uint64_t) nsb + (hb ? 32*(uint64_t) nsb : 0);

    bool is_new = false;
    ggml_metal_buffer_id bid_di = ggml_metal_device_get_repack_buffer(ctx->dev, op->src[0], nbd1*ne01, true, &is_new);
    if (!bid_di.metal) {
        return false;
    }

    if (is_new) {
        auto pipeline_rp = ggml_metal_library_get_pipeline_repack_kq_soa(lib, op->src[0]->type, halfs);

        ggml_metal_kargs_repack_q4_0_di rargs = {
            /*.nblk =*/ nsb,
            /*.ne01 =*/ (int32_t) ne01,
            /*.nb01 =*/ op->src[0]->nb[1],
            /*.nbd1 =*/ nbd1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_rp);
        ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_di,   2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nsb + 31)/32, ne01, 1, 32, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    bid_src0 = bid_di;
    nb01_eff = nbd1;
    return true;
}

static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx, ggml_tensor * op);

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // stored-SoA weights (Q4_0_SOA GGUFs) have no broadcast kernels: the soa_w*/ext routes need
    // ne12 == ne13 == 1 and the ext fallback names a kernel that does not exist. A 2D weight times
    // a contiguous [K, T, S] activation (per-sequence GDN projections in a multi-slot graph) is the
    // same matmul as [K, T*S]: fold the batch dims into the column count so the width routes
    // (w1..w8, skinny, mm) apply with N = T*S columns, exactly like the token-major projections.
    if (ggml_metal_mul_mat_soa_folds(op)) {
        ggml_tensor src1f, dstf;
        ggml_metal_mul_mat_fold(op, dstf, src1f);
        return ggml_metal_op_mul_mat_impl(ctx, idx, &dstf);
    }

    return ggml_metal_op_mul_mat_impl(ctx, idx, op);
}

static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx, ggml_tensor * op) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t hint = ggml_get_op_params_i32(op, 1);

    if (hint == GGML_HINT_SRC0_IS_HADAMARD) {
        if (op->src[1]->type == GGML_TYPE_F32 &&
            op->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(op->src[1]) &&
            ggml_is_contiguous(op) &&
            ggml_are_same_shape(op->src[1], op) &&
            ggml_metal_fwht_supported_size(op->src[1]->ne[0])) {
            return ggml_metal_op_fwht(ctx, idx);
        }
    }
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 == ne10);

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    // find the break-even point where the matrix-matrix kernel becomes more efficient compared
    // to the matrix-vector kernel
    static const int ne11_mm_min = getenv("GGML_MM_MIN")     ? atoi(getenv("GGML_MM_MIN"))     : 8;
    static const int ne11_mv_max = getenv("GGML_MV_EXT_MAX") ? atoi(getenv("GGML_MV_EXT_MAX")) : 8;
    static const int ne11_kq_min = getenv("GGML_MV_EXT_KQ_MIN") ? atoi(getenv("GGML_MV_EXT_KQ_MIN")) : 2;
    static const int env_nsg     = getenv("GGML_MV_EXT_NSG")   ? atoi(getenv("GGML_MV_EXT_NSG"))   : 0;
    static const int env_nxpsg   = getenv("GGML_MV_EXT_NXPSG") ? atoi(getenv("GGML_MV_EXT_NXPSG")) : 0;

    // Remaining stored UD formats (IQ4_NL/Q3_K/Q6_K/IQ3_S SoA) at width 1: the shared scalar body
    // (perf/ud-remaining-quants.md). Widths 3..5 take the kq-SoA form through use_kq_soa below,
    // 2 and 6..8 the ext SoA readers.
    if (ggml_metal_is_ud_remaining_soa_type(op->src[0]->type) && ne11 == 1) {
        const int nc = 1;
        const int nsg = 2;
        // the kq-SoA body at NC = 1 (contiguous f32 column, ne12 = ne13 = 1, K % 256) - +3..+35% over the
        // shared body on every shape (perf/ud-remaining-quants.md width-1 A/B); GGML_MV_UD_W1=0 = the shared body
        static const int env_ud_w1 = getenv("GGML_MV_UD_W1") ? atoi(getenv("GGML_MV_UD_W1")) : 1;
        const bool kq_form = env_ud_w1 != 0 && op->src[1]->type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1 &&
                             !ggml_is_transposed(op->src[0]) && !ggml_is_transposed(op->src[1]) &&
                             ne00 % 256 == 0 && nb10 == sizeof(float) && nb11 == (uint64_t) ne10*sizeof(float);
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ud_soa(lib, op->src[0]->type, nc, kq_form);
        ggml_metal_kargs_mul_mv_ext args = {
            ne00, ne01, ne02, nb00, nb01, nb02, nb03,
            ne10, ne11, ne12, nb10, nb11, nb12, nb13, ne0, ne1, r2, r3,
        };
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3)/4, (ne11 + nc - 1)/nc, ne12*ne13, 32, nsg, 1);
        return 1;
    }

    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    // multi-column mv probe (GGML_MV_NC=1): plain-mv structure with an ne11 loop, N=2..4
    // GGML_MV_NC_SMALL=<ne01_max>: small-dst matmuls (ne01 <= ne01_max) route here for
    // ne11 up to 8, taking precedence over skinny - skinny tiles 32 dst rows per TG, so
    // small-ne01 dsts dispatch starved (2 TGs for [*,48]) and pay a flat ~80 us at N=7;
    // the mv structure keeps rows/nr0 parallelism. The NC>=3 fixed spill penalty is paid
    // per row-group, so small ne01 dodges most of it.
    static const int env_mv_nc       = getenv("GGML_MV_NC")       ? atoi(getenv("GGML_MV_NC"))       : 0;
    static const int env_mv_nc_small = getenv("GGML_MV_NC_SMALL") ? atoi(getenv("GGML_MV_NC_SMALL")) : 0;

    // Stored UD-format SoA rows at width 1: the half-planar 4-row kernel body at NC = 1 with f32
    // activations (perf/ud-model.md step 12). Widths 2 and 6..8 take the ext SoA readers below
    // (exact header dequant, bit-identical to the block kernels); 3..5 the pick's SoA kernels.
    if (ggml_metal_is_kq_soa_type(op->src[0]->type) &&
        op->src[1]->type == GGML_TYPE_F32 && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        !ggml_is_transposed(op->src[0]) && !ggml_is_transposed(op->src[1]) &&
        ne00 % 256 == 0 && nb10 == sizeof(float) && nb11 == (uint64_t) ne10*sizeof(float)) {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_kq_soa_w1(lib, op->src[0]->type, ne11);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3)/4, 1, 1, 32, 2, 1);
        return 1;
    }

    // Widths one and two read persistent SoA rows directly. Both reuse a
    // weight-stream pass across four output rows; width two also reuses it
    // across both columns instead of paying for an eight-column skinny tile.
    if (op->src[0]->type == GGML_TYPE_Q4_0_SOA &&
        op->src[1]->type == GGML_TYPE_F32 && (ne11 == 1 || ne11 == 2) &&
        !ggml_is_transposed(op->src[0]) && !ggml_is_transposed(op->src[1]) &&
        ne00 % 64 == 0) {
        auto pipeline = ne11 == 1 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w1(lib) :
                                    ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w2(lib);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3)/4, 1, ne12*ne13, 32, 2, 1);
        return 1;
    }

    const bool mv_nc_route = (ne11 >= 2 && ne11 <= std::min(env_mv_nc, 4)) ||
                             (env_mv_nc_small > 0 && ne01 <= env_mv_nc_small && ne11 >= 2 && ne11 <= 8);

    if (mv_nc_route &&
        op->src[0]->type == GGML_TYPE_Q4_0 &&
        op->src[1]->type == GGML_TYPE_F32 &&
        !ggml_is_transposed(op->src[0]) &&
        !ggml_is_transposed(op->src[1]) &&
        ne00 % 32 == 0) {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_nc(lib, op, (int) ne11);

        ggml_metal_kargs_mul_mv args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nr0  =*/ pipeline.nr0,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        const int nrptg = pipeline.nr0*pipeline.nsg;

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nrptg - 1)/nrptg), 1, ne12*ne13, 32, pipeline.nsg, 1);

        return 1;
    }

    // skinny simdgroup-matrix kernel for speculative-verify batches
    // GGML_MM_SKINNY=N: route ne11 in [max(2,N), 8] to the skinny kernel (0/unset = off)
    static const int env_mm_skinny = getenv("GGML_MM_SKINNY") ? atoi(getenv("GGML_MM_SKINNY")) : 0;
    // GGML_MM_SKINNY_MAX=N (default 8): widest ne11 the skinny route takes. The kernel tiles 8
    // columns per threadgroup and the grid iterates column tiles, so 9..16 run as two column
    // tiles that each re-read the weight rows (probe for the 9-16 hole; a 16-column tile that
    // shares the dequantized A tile is the real kernel)
    static const int env_mm_skinny_max_env = getenv("GGML_MM_SKINNY_MAX") ? atoi(getenv("GGML_MM_SKINNY_MAX")) : 8;
    // GGML_MM_SKINNY_N16=1: 9..16 columns take the fused 16-column SoA tile (one weight stream,
    // two B tiles) instead of two 8-column tiles; implies a cap of at least 16
    static const int env_skinny_n16 = getenv("GGML_MM_SKINNY_N16") ? atoi(getenv("GGML_MM_SKINNY_N16")) : 0;
    const int env_mm_skinny_max = env_skinny_n16 ? std::max(env_mm_skinny_max_env, 16) : env_mm_skinny_max_env;

    const bool stored_soa_skinny = op->src[0]->type == GGML_TYPE_Q4_0_SOA &&
                                   ne11 >= 6 && ne11 <= env_mm_skinny_max;
    const bool runtime_repack_skinny = env_mm_skinny > 0 && ne11 >= std::max(2, env_mm_skinny) &&
                                       op->src[0]->type == GGML_TYPE_Q4_0;
    // GGML_MM_SKINNY_GEN=N: route ne11 in [max(2,N), 8] to the generic-format skinny tile
    // (kernel_mul_mm_skinny_t) for the UD-Q4_K_M formats, which have no SoA/repack path and
    // otherwise run the per-column mul_mv at these widths (perf/ud-model.md step 5)
    static const int env_mm_skinny_gen = getenv("GGML_MM_SKINNY_GEN") ? atoi(getenv("GGML_MM_SKINNY_GEN")) : 0;
    // the stored SoA rows (*_SOA, the UD file) take the same tile with FC_mul_mm_soa (perf/w6-verify-cliff.md: the
    // width-6..8 probe against the mul_mm cliff; Q4_0_SOA keeps its own skinny SoA kernel)
    const ggml_type t0base = ggml_metal_soa_base_type(op->src[0]->type);
    // GGML_MM_SKINNY_GEN_TYPES=kq: only the three bulk formats (q4_K / q5_K / iq4_xs) take the tile; the remaining
    // formats (q6_K incl. the lm_head, q3_K, iq4_nl, iq3_s, q8_0) keep their routes - the KLD attribution probe
    static const char * env_gen_types = getenv("GGML_MM_SKINNY_GEN_TYPES");
    const bool gen_kq_only = env_gen_types && strcmp(env_gen_types, "kq") == 0;
    // GGML_MM_SKINNY_GEN_N16=1: 9..16 columns of the same formats take the 16-column generic tile
    // (kernel_mul_mm_skinny_n16_t) instead of the 64x32 mul_mm tile (perf/ud-skinny-n16.md)
    static const int env_gen_n16 = getenv("GGML_MM_SKINNY_GEN_N16") ? atoi(getenv("GGML_MM_SKINNY_GEN_N16")) : 0;
    const bool gen_n16 = env_gen_n16 != 0 && ne11 > 8 && ne11 <= 16;
    const bool generic_skinny = env_mm_skinny_gen > 0 && ne11 >= std::max(2, env_mm_skinny_gen) && (ne11 <= 8 || gen_n16) &&
                                ne00 % 64 == 0 && ne00 % ggml_blck_size(op->src[0]->type) == 0 &&
                                (t0base == GGML_TYPE_Q4_K  || t0base == GGML_TYPE_Q5_K  || t0base == GGML_TYPE_IQ4_XS ||
                                 (!gen_kq_only &&
                                  (t0base == GGML_TYPE_Q8_0  || t0base == GGML_TYPE_Q3_K  ||
                                   t0base == GGML_TYPE_Q6_K  || t0base == GGML_TYPE_IQ3_S ||
                                   t0base == GGML_TYPE_IQ4_NL)));

    if ((stored_soa_skinny || runtime_repack_skinny || generic_skinny) &&
        op->src[1]->type == GGML_TYPE_F32 &&
        !ggml_is_transposed(op->src[0]) &&
        !ggml_is_transposed(op->src[1]) &&
        props_dev->has_simdgroup_mm &&
        ne00 % 32 == 0 && (ne11 <= env_mm_skinny_max || (generic_skinny && gen_n16))) {
        // optionally read the deinterleaved side copy (repack infra from the mv probe)
        ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
        uint64_t nb01_eff = nb01;

        bool repack_soa = stored_soa_skinny;
        const bool use_di = stored_soa_skinny ? true : generic_skinny ? false :
            ggml_metal_op_mul_mat_try_repack_q4_0(ctx, op, bid_src0, nb01_eff, &repack_soa);

        const bool use_n16 = env_skinny_n16 && repack_soa && ne11 > 8 && ne11 <= 16;
        // GGML_MM_SKINNY_HALFB: the generic tile reads the half activations - =1 from src1's f16 twin when the producer wrote
        // one (ggml_metal_f16_twin_src; nothing encoded here), =2 from a cast into the scratch (ggml_metal_mul_mat_skinny_halfb)
        const ggml_tensor * halfb_twin = (generic_skinny && !repack_soa && ggml_metal_mul_mat_skinny_halfb_mode() == 1 && op->src[1]->type == GGML_TYPE_F32)
                                         ? ggml_metal_f16_twin_src(op->src[1]) : nullptr;
        const bool halfb_cast = generic_skinny && !repack_soa && ggml_metal_mul_mat_skinny_halfb(op);
        {   // GGML_MM_SKINNY_HALFB_DEBUG=1: why the twin is or is not found (once per distinct src1 producer)
            static const bool dbg = getenv("GGML_MM_SKINNY_HALFB_DEBUG") != nullptr;
            if (dbg && generic_skinny) {
                const ggml_tensor * s1 = op->src[1]; const ggml_tensor * p = s1->view_src ? s1->view_src : s1;
                GGML_LOG_WARN("halfb: %s src1=%s op=%s view_src=%s p.op=%s p.src0.op=%s cont=%d ne=[%lld,%lld,%lld,%lld] twin(p)=%zu twin_src=%s\n",
                    op->name, s1->name, ggml_op_name(s1->op), s1->view_src ? s1->view_src->name : "-", ggml_op_name(p->op),
                    p->src[0] ? ggml_op_name(p->src[0]->op) : "-", (int) ggml_is_contiguous(s1), (long long) s1->ne[0], (long long) s1->ne[1], (long long) s1->ne[2], (long long) s1->ne[3],
                    ggml_metal_op_extra_f16_twin(p), halfb_twin ? halfb_twin->name : "null");
            }
        }
        const bool halfb = halfb_twin != nullptr || halfb_cast;
        // GGML_MM_SKINNY_KS: the split-K forms of the stored q4_0 SoA tile (perf/splitk-single-op.md)
        const bool ks_q4s = stored_soa_skinny && !use_n16;
        const bool ks_gen = generic_skinny && !repack_soa && !use_di && ggml_metal_is_soa_type(op->src[0]->type);
        const int ks  = ((ks_q4s || ks_gen) && ne12*ne13 == 1) ? ggml_metal_mul_mat_skinny_ks(op) : 0;
        const int ksm = ks_gen ? 2 : ggml_metal_mul_mat_skinny_ks_mode();
        assert(ks == 0 || ksm != 2 || ggml_metal_op_mul_mat_extra_splitk(op) != 0);
        auto pipeline = ks && ks_q4s ? ggml_metal_library_get_pipeline_mul_mm_skinny_soa_ks(lib, op, ks, ksm) :
                        use_n16      ? ggml_metal_library_get_pipeline_mul_mm_skinny_soa_n16(lib, op) :
                        repack_soa   ? ggml_metal_library_get_pipeline_mul_mm_skinny_soa(lib, op) :
                                       ggml_metal_library_get_pipeline_mul_mm_skinny(lib, op, use_di, halfb, ks, generic_skinny && gen_n16);

        ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
        if (halfb_twin) {
            // the twin's range is the producer's allocation: the encode loop's hazard check already ordered us behind it
            bid_src1 = ggml_metal_get_buffer_id(halfb_twin);
            bid_src1.offs += ggml_nbytes(halfb_twin);
        } else if (halfb_cast) {
            assert(ggml_metal_op_mul_mat_extra_src1f16(op) != 0);
            ggml_metal_buffer_id bid_y16 = ggml_metal_get_buffer_id(op);
            bid_y16.offs += ggml_nbytes(op);

            auto pipeline_cvt = ggml_metal_library_get_pipeline_cvt_f32_f16_cont(lib);
            const int64_t ny = ne10*ne11*ne12*ne13;
            ggml_metal_kargs_cvt_cont cargs = { /*.n =*/ ny };
            const int64_t nthr = ny/8;

            ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_y16,  2);
            ggml_metal_encoder_dispatch_threadgroups(enc, (nthr + 255)/256, 1, 1, 256, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            bid_src1 = bid_y16;
        }

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01_eff,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ halfb ? sizeof(ggml_fp16_t)                : nb10,
            /*.nb11 =*/ halfb ? sizeof(ggml_fp16_t)*ne10           : nb11,
            /*.nb12 =*/ halfb ? sizeof(ggml_fp16_t)*ne10*ne11      : nb12,
            /*.nb13 =*/ halfb ? sizeof(ggml_fp16_t)*ne10*ne11*ne12 : nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0,                              1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,                              2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        // GGML_MM_SKINNY_SMEM_PAD=<bytes>: extra threadgroup memory the skinny tile does not touch - lowers the resident
        // threadgroups per core without changing the kernel (the occupancy probe, exp/issue-probes 2026-10-26)
        static const int env_sk_pad = getenv("GGML_MM_SKINNY_SMEM_PAD") ? atoi(getenv("GGML_MM_SKINNY_SMEM_PAD")) : 0;
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem + env_sk_pad, 0);

        if (ks && ksm == 2) {
            // slices in the grid: partials to the scratch after dst, summed in slice order behind a barrier
            ggml_metal_buffer_id bid_part = ggml_metal_get_buffer_id(op);
            bid_part.offs += ggml_nbytes(op) + ggml_metal_op_mul_mat_extra_src1f16(op);
            assert(ggml_metal_op_mul_mat_extra_splitk(op) != 0);

            ggml_metal_encoder_set_buffer(enc, bid_part, 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + pipeline.nr1 - 1)/pipeline.nr1), ((ne01 + 31)/32)*ks, 1, 32, 2, 1);

            ggml_metal_op_concurrency_reset(ctx);

            auto pipeline_cmb = ggml_metal_library_get_pipeline_mul_mm_splitk_combine(lib, ks);
            const int64_t nd = (int64_t) ne0*ne1;
            ggml_metal_kargs_cvt_cont cargs = { /*.n =*/ nd };

            ggml_metal_encoder_set_pipeline(enc, pipeline_cmb);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_part, 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 2);
            ggml_metal_encoder_dispatch_threadgroups(enc, (nd/4 + 255)/256, 1, 1, 256, 1, 1);

            return 1;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + pipeline.nr1 - 1)/pipeline.nr1), ((ne01 + 31)/32), ne12*ne13, 32, pipeline.nsg, 1);

        return 1;
    }

    if (op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
           op->src[0]->type == GGML_TYPE_BF16 ||
           op->src[0]->type == GGML_TYPE_Q1_0 ||
           op->src[0]->type == GGML_TYPE_Q2_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0_SOA ||
           op->src[0]->type == GGML_TYPE_Q4_1 ||
           op->src[0]->type == GGML_TYPE_Q5_0 ||
           op->src[0]->type == GGML_TYPE_Q5_1 ||
           op->src[0]->type == GGML_TYPE_Q8_0 ||
           op->src[0]->type == GGML_TYPE_MXFP4 ||
           op->src[0]->type == GGML_TYPE_IQ4_NL ||
           false) && (ne11 >= 2 && ne11 <= ne11_mv_max)
         ) ||
         (
          (
           op->src[0]->type == GGML_TYPE_Q4_K ||
           op->src[0]->type == GGML_TYPE_Q5_K ||
           op->src[0]->type == GGML_TYPE_Q6_K ||
           op->src[0]->type == GGML_TYPE_Q2_K ||
           op->src[0]->type == GGML_TYPE_Q3_K ||
           op->src[0]->type == GGML_TYPE_IQ4_XS ||
           op->src[0]->type == GGML_TYPE_IQ4_XS_SOA ||
           op->src[0]->type == GGML_TYPE_Q4_K_SOA ||
           op->src[0]->type == GGML_TYPE_Q5_K_SOA ||
           op->src[0]->type == GGML_TYPE_IQ4_NL_SOA ||
           op->src[0]->type == GGML_TYPE_Q3_K_SOA ||
           op->src[0]->type == GGML_TYPE_Q6_K_SOA ||
           op->src[0]->type == GGML_TYPE_IQ3_S_SOA ||
           false) && (ne11 >= ne11_kq_min && ne11 <= ne11_mv_max)
         )
        )
       ) {
        // TODO: determine the optimal parameters based on grid utilization
        //       I still don't know why we should not always use the maximum available threads:
        //
        //       nsg = pipeline.maxTotalThreadsPerThreadgroup / 32
        //
        //       my current hypothesis is that the work grid is not evenly divisible for different nsg
        //       values and there can be some tail effects when nsg is high. need to confirm this
        //
        const int nsg    = env_nsg > 0 ? env_nsg : 2; // num simdgroups per threadgroup

        // num threads along row per simdgroup
        int16_t nxpsg = 0;
        if (ne00 % 256 == 0 && ne11 < 3) {
            nxpsg = 16;
        } else if (ne00 % 128 == 0) {
            nxpsg = 8;
        } else {
            nxpsg = 4;
        }

        if (env_nxpsg > 0) {
            nxpsg = env_nxpsg;
        }

        // r1_6/r1_8 kernel variants exist only for the t4 family
        const bool is_t4 =
            op->src[0]->type != GGML_TYPE_Q4_K &&
            op->src[0]->type != GGML_TYPE_Q5_K &&
            op->src[0]->type != GGML_TYPE_Q6_K &&
            op->src[0]->type != GGML_TYPE_Q2_K &&
            op->src[0]->type != GGML_TYPE_Q3_K &&
            op->src[0]->type != GGML_TYPE_IQ4_XS &&
            !ggml_metal_is_kq_soa_type(op->src[0]->type);

        static const int env_nr0 = getenv("GGML_MV_EXT_NR0") ? atoi(getenv("GGML_MV_EXT_NR0")) : 0;

        const bool is_float =
            op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16;

        // f16 src1 halves the y load instructions; skip small ops where the convert dispatch costs more than it saves
        const bool stored_soa = op->src[0]->type == GGML_TYPE_Q4_0_SOA;
        const bool stored_kq  = ggml_metal_is_kq_soa_type(op->src[0]->type);
        const bool use_f16y = stored_soa || stored_kq ||
                              (ggml_metal_mul_mat_use_f16_src1(op) &&
                               (int64_t) ne00*ne01 >= (is_t4 ? 16 : 8)*1024*1024);

        // num src0 rows per thread: more rows amortize the src1 loads, but shrink the grid and use more registers
        // quantized types benefit the most; float types are limited by the weight reads instead
        // the f16y r1_5 kernel is register-heavy: cap nr0 at 2 there
        const int16_t nr0 = env_nr0 > 0 ? env_nr0 :
                            is_float ? (ne11 >= 5 ? 2 : 1) :
                            !is_t4 ? 2 :
                            (use_f16y && ne11 == 5) ? 2 :
                            (ne11 >= 5 || ne01 >= 8192) ? 4 : 2;

        const int16_t nypsg  = 32/nxpsg;          // num threads along col per simdgroup (i.e. a simdgroup processes that many src0 rows at a time)
        const int16_t r0ptg  = nypsg*nsg*nr0;     // num src0 rows per threadgroup
              int16_t r1ptg  = 4;                 // num src1 rows per threadgroup

        static const int env_r1max = getenv("GGML_MV_EXT_R1MAX") ? atoi(getenv("GGML_MV_EXT_R1MAX")) : 5;

        // note: not sure how optimal are those across all different hardware. there might be something cleverer
        switch (ne11) {
            case 2:
                r1ptg = 2; break;
            case 3:
            case 6:
                r1ptg = 3; break;
            case 4:
            case 7:
            case 8:
                r1ptg = 4; break;
            case 5:
                r1ptg = 5; break;
            default:
                GGML_ABORT("unsupported ne11");
        };

        // the t4 family also has r1_6 and r1_8 variants that cover ne11 6..8 in a single pass over the weights
        if (is_t4 && env_r1max >= 6) {
            switch (ne11) {
                case 6:
                    r1ptg = 6; break;
                case 7:
                case 8:
                    r1ptg = env_r1max >= 8 ? 8 : r1ptg; break;
                default:
                    break;
            }
        }

        // weight-repack probe: deinterleaved q4_0 weights in a persistent side buffer
        ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
        uint64_t nb01_eff = nb01;

        const bool use_di = use_f16y && ggml_metal_op_mul_mat_try_repack_q4_0(ctx, op, bid_src0, nb01_eff);

        // iq4_xs width-4 SoA route (UD line): GGML_MV_SOA_IQ4XS=1..6 selects the kernel variant
        static const int env_soa_iq4xs = getenv("GGML_MV_SOA_IQ4XS") ? atoi(getenv("GGML_MV_SOA_IQ4XS")) : 0;
        // stored SoA rows (IQ4_XS_SOA / Q4_K_SOA / Q5_K_SOA, perf/ud-model.md step 12): the same kernels read the
        // model buffer directly (row prefix = the half-planar side-buffer layout), no env, no repack; shapes off
        // the row whitelist take the ext SoA readers instead (exact header dequant)
        const bool kq_soa_shape = ne11 >= 3 && ne11 <= 5 && use_f16y && ne12 == 1 && ne13 == 1 && ne00 % 256 == 0 &&
                                  ggml_metal_mul_mat_soa_w4_rows(ne01);
        // the remaining stored formats also take the kq body at width 2 and, as ceil(ne11/4) column groups of
        // the 4-column body, at 6..8 (perf/ud-remaining-quants.md q6_K widths); GGML_MV_UD_KQ_ALL=0 = ext readers
        static const int env_ud_kq_all = getenv("GGML_MV_UD_KQ_ALL") ? atoi(getenv("GGML_MV_UD_KQ_ALL")) : 1;
        const bool ud_rem = ggml_metal_is_ud_remaining_soa_type(op->src[0]->type);
        const bool ud_kq_shape = ud_rem && env_ud_kq_all && ne11 >= 2 && ne11 <= 8 && use_f16y && ne12 == 1 && ne13 == 1 &&
                                 ne00 % 256 == 0 && ggml_metal_mul_mat_soa_w4_rows(ne01);
        const int  ud_kq_nc = ne11 <= 5 ? ne11 : 4;
        const int  ud_kq_groups = (ne11 + ud_kq_nc - 1)/ud_kq_nc;
        const bool use_iq4xs_soa = (op->src[0]->type == GGML_TYPE_IQ4_XS_SOA && kq_soa_shape) ||
                                   (env_soa_iq4xs && op->src[0]->type == GGML_TYPE_IQ4_XS && kq_soa_shape && ne01 % 4 == 0 &&
                                    ggml_metal_op_mul_mat_try_repack_iq4_xs(ctx, op, bid_src0, nb01_eff, env_soa_iq4xs >= 5));
        // q4_K / q5_K width-4 SoA route: GGML_MV_SOA_KQ=1 (exact scale/min) or 2 (half planar)
        static const int env_soa_kq = getenv("GGML_MV_SOA_KQ") ? atoi(getenv("GGML_MV_SOA_KQ")) : 0;
        const bool use_kq_soa = ((op->src[0]->type == GGML_TYPE_Q4_K_SOA || op->src[0]->type == GGML_TYPE_Q5_K_SOA) && kq_soa_shape) ||
                                (ud_rem && (kq_soa_shape || ud_kq_shape)) ||
                                (env_soa_kq && (op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q5_K) &&
                                 kq_soa_shape && ne01 % 4 == 0 &&
                                 ggml_metal_op_mul_mat_try_repack_kq(ctx, op, bid_src0, nb01_eff, env_soa_kq >= 2));
        const int iq4xs_soa_variant = op->src[0]->type == GGML_TYPE_IQ4_XS_SOA ? 5 : env_soa_iq4xs;
        const int kq_soa_variant    = stored_kq ? 2 : env_soa_kq;

        // src1 buffer; the optional f16 conversion of it is encoded below, after the route is known
        ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);

        // small-op fusion (GGML_FUSE_SMALL bit 1): src1's producer wrote an f16 twin right after it
        // (GGML_FUSE_SMALL_TWIN_NOREAD=1: diagnostic, twins are written but every mul_mv casts as before)
        static const bool twin_noread = getenv("GGML_FUSE_SMALL_TWIN_NOREAD") != nullptr;
        const ggml_tensor * twin_src = twin_noread ? nullptr : ggml_metal_f16_twin_src(op->src[1]);

        static const int env_ilp = getenv("GGML_MV_EXT_ILP") ? atoi(getenv("GGML_MV_EXT_ILP")) : 1;
        static const int env_di_v2 = getenv("GGML_MV_EXT_DI_V2") ? atoi(getenv("GGML_MV_EXT_DI_V2")) : 0;
        static const int env_half_product = getenv("GGML_MV_EXT_HALF_PRODUCT") ? atoi(getenv("GGML_MV_EXT_HALF_PRODUCT")) : 0;
        static const int env_soa_w3 = getenv("GGML_MV_SOA_W3") ? atoi(getenv("GGML_MV_SOA_W3")) : 0;
        static const int env_soa_w4 = getenv("GGML_MV_SOA_W4") ? atoi(getenv("GGML_MV_SOA_W4")) : 0;
        static const int env_soa_w4_k1 = getenv("GGML_MV_SOA_W4_K1") ? atoi(getenv("GGML_MV_SOA_W4_K1")) : 0;
        static const int env_soa_w4_r2 = getenv("GGML_MV_SOA_W4_R2") ? atoi(getenv("GGML_MV_SOA_W4_R2")) : 0;
        static const int env_soa_w4_r3 = getenv("GGML_MV_SOA_W4_R3") ? atoi(getenv("GGML_MV_SOA_W4_R3")) : 0;
        static const int env_soa_w4_r2_scalar = getenv("GGML_MV_SOA_W4_R2_SCALAR") ? atoi(getenv("GGML_MV_SOA_W4_R2_SCALAR")) : 0;
        static const int env_soa_w4_r4kp = getenv("GGML_MV_SOA_W4_R4KP") ? atoi(getenv("GGML_MV_SOA_W4_R4KP")) : 0;
        const bool soa_shape = ne12 == 1 && ne13 == 1 && use_f16y && use_di && ne00%64 == 0 &&
                               (stored_soa || ggml_metal_mul_mat_soa_w4_rows(ne01));
        const bool use_soa_w4 = (stored_soa || env_soa_w4) && ne11 == 4 && soa_shape;
        const bool use_soa_w3 = (stored_soa || env_soa_w3) && ne11 == 3 && soa_shape;
        static const int env_soa_w7 = getenv("GGML_MV_SOA_W7") ? atoi(getenv("GGML_MV_SOA_W7")) : 0;
        const bool use_soa_w7 = !stored_soa && env_soa_w7 && ne11 == 7 && soa_shape;
        static const int env_soa_w5 = getenv("GGML_MV_SOA_W5") ? atoi(getenv("GGML_MV_SOA_W5")) : 0;
        static const int env_soa_w5_hp = getenv("GGML_MV_SOA_W5_HALF") ? atoi(getenv("GGML_MV_SOA_W5_HALF")) : 0;
        const bool use_soa_w5 = (stored_soa || env_soa_w5) && ne11 == 5 && soa_shape;
        // short-K head probe (GGML_MV_SOA_SKH=1..3): reroute the whitelisted w5 shapes
        // above the head-size cutoff to the skh cells. 1=r6, 2=r8rs, 3=r8cs.
        static const int env_soa_skh = getenv("GGML_MV_SOA_SKH") ? atoi(getenv("GGML_MV_SOA_SKH")) : 0;
        const bool use_soa_skh = use_soa_w5 && env_soa_skh && ne01 >= 32768;
        static const int env_soa_w6 = getenv("GGML_MV_SOA_W6") ? atoi(getenv("GGML_MV_SOA_W6")) : 0;
        static const int env_soa_w6_hp = getenv("GGML_MV_SOA_W6_HALF") ? atoi(getenv("GGML_MV_SOA_W6_HALF")) : 0;
        const bool use_soa_w6 = !stored_soa && env_soa_w6 && ne11 == 6 && soa_shape;
        const int soa_w4_r4kp = stored_soa ? 3 : env_soa_w4_r4kp;
        const int soa_w5_rows = stored_soa ? 4 : env_soa_w5;
        const bool soa_w5_hp = stored_soa || env_soa_w5_hp;
        // GGML_MV_EXT_Q6K_WIDE=1: the q6_K ext readers (the UD lm_head at widths 2-5) with four 8-byte packed loads per
        // 16-element tile instead of sixteen ushort loads (perf/w8-decomp-sep18.md, the q6_K head item); byte-identical
        static const int env_q6k_wide = getenv("GGML_MV_EXT_Q6K_WIDE") ? atoi(getenv("GGML_MV_EXT_Q6K_WIDE")) : 0;
        const int variant = (op->src[0]->type == GGML_TYPE_Q6_K && env_q6k_wide == 1) ? 5 :
                            ne11 == 4 && use_f16y && !use_di && op->src[0]->type == GGML_TYPE_Q4_0 && env_ilp == 2 ? 2 :
                            ne11 == 4 && use_di && env_di_v2 ? 3 :
                            ne11 == 4 && use_f16y && !use_di && op->src[0]->type == GGML_TYPE_Q4_0 && env_half_product ? 4 : 1;

        // wider-weight-load probe (GGML_MV_SOA_W5_QW=2/4): uint2/uint4 q loads on the
        // 4-row half-product body
        static const int env_soa_w5_qw = getenv("GGML_MV_SOA_W5_QW") ? atoi(getenv("GGML_MV_SOA_W5_QW")) : 0;
        const bool use_soa_w5_qw = use_soa_w5 && env_soa_w5_qw && env_soa_w5 == 4 && env_soa_w5_hp && !use_soa_skh;

        // GGML_MV_SOA_Y32=1: on the stored-weight SoA routes that have an f32-activation twin (kernel *_y32),
        // read f32 y directly instead of encoding a kernel_cpy_f32_f16 + concurrency reset before every
        // op (3.3-3.5% of decode GPU time on the Sep 06 profiles, perf/agx-backend-access.md).
        // The twins convert y to half in registers: same arithmetic as the half-y kernels.
        static const int env_y32 = getenv("GGML_MV_SOA_Y32") ? atoi(getenv("GGML_MV_SOA_Y32")) : 0;
        bool y32 = false;
        if ((env_y32 == 1 || env_y32 == 3) && use_f16y) {
            if (use_iq4xs_soa) {
                y32 = op->src[0]->type == GGML_TYPE_IQ4_XS_SOA && iq4xs_soa_variant == 5 && ne11 >= 3 && ne11 <= 5;
            } else if (use_kq_soa) {
                y32 = stored_kq && (ud_rem ? (ne11 >= 2 && ne11 <= 8) : (kq_soa_variant == 2 && ne11 >= 3 && ne11 <= 5));
            } else if (use_soa_w5) {
                y32 = stored_soa && soa_w5_rows == 4 && soa_w5_hp && !use_soa_skh && !use_soa_w5_qw;
            } else if (use_soa_w4) {
                y32 = stored_soa && soa_w4_r4kp == 3;
            }
        }
        // GGML_MV_SOA_Y32=2: probe only - skip the copy but run the half-y kernel on the stale scratch (WRONG
        // RESULTS): times the copy dispatch itself, independent of any kernel change
        const bool copy_y16 = use_f16y && !y32 && env_y32 != 2;
        // The copy path ends in a memory barrier (concurrency reset) that also serializes this op behind
        // whatever preceded it; without it, back-to-back streaming dispatches overlap and contend
        // (perf loop: +20..90% per op, perf/agx-backend-access.md). =1 and =2 keep that barrier; =3 = the
        // y32 kernel with no forced barrier (the graph's own hazard tracking decides).
        if (use_f16y && !copy_y16 && env_y32 != 3) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // optionally convert src1 to f16 into the scratch after dst: one 16B load then covers 8 elements
        // GGML_MV_Y16_CVT=1: the contiguous vectorized cast (8 elements per thread, no index math) instead of
        // the generic kernel_cpy (one element per thread, four 64-bit divisions each) for the decode-side
        // f32->f16 activation copy; same round-to-nearest conversion, byte-identical (perf/agx-backend-access.md)
        static const int env_y16_cvt = getenv("GGML_MV_Y16_CVT") ? atoi(getenv("GGML_MV_Y16_CVT")) : 0;
        const int64_t ny = ne10*ne11*ne12*ne13;
        const bool cvt_cont = env_y16_cvt && nb10 == sizeof(float) && nb11 == (uint64_t) ne10*sizeof(float) &&
                              nb12 == (uint64_t) ne10*ne11*sizeof(float) && nb13 == (uint64_t) ne10*ne11*ne12*sizeof(float) &&
                              ny % 4 == 0;

        if (copy_y16 && twin_src) {
            // no cast dispatch and no barrier of our own: the twin's range is the producer's allocation
            // (alloc size, twin included), so the encode loop's check already put the barrier between
            // the producer and this op. The extra reset of 2026-09-10 was a second back-to-back barrier,
            // a no-op; the race it seemed to reduce was the fused groups' allocation aliasing (see
            // ggml_metal_fuse_small_alias_ok) and is fixed at the allocation.
            bid_src1 = ggml_metal_get_buffer_id(twin_src);
            bid_src1.offs += ggml_nbytes(twin_src);
        } else if (copy_y16 && cvt_cont) {
            assert(ggml_metal_op_mul_mat_extra_src1f16(op) != 0);

            ggml_metal_buffer_id bid_y16 = ggml_metal_get_buffer_id(op);
            bid_y16.offs += ggml_nbytes(op);

            auto pipeline_cvt = ggml_metal_library_get_pipeline_cvt_f32_f16_cont(lib);

            ggml_metal_kargs_cvt_cont cargs = {
                /*.n =*/ ny,
            };
            const int64_t nthr = ny/8;

            ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_y16,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (nthr + 255)/256, 1, 1, 256, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            bid_src1 = bid_y16;
        } else if (copy_y16) {
            assert(ggml_metal_op_mul_mat_extra_src1f16(op) != 0);

            ggml_metal_buffer_id bid_y16 = ggml_metal_get_buffer_id(op);
            bid_y16.offs += ggml_nbytes(op);

            auto pipeline_cpy = ggml_metal_library_get_pipeline_cpy(lib, GGML_TYPE_F32, GGML_TYPE_F16);

            ggml_metal_kargs_cpy cargs = {
                /*.nk0  =*/ ne10,
                /*.ne00 =*/ ne10,
                /*.ne01 =*/ ne11,
                /*.ne02 =*/ ne12,
                /*.ne03 =*/ ne13,
                /*.nb00 =*/ nb10,
                /*.nb01 =*/ nb11,
                /*.nb02 =*/ nb12,
                /*.nb03 =*/ nb13,
                /*.ne0  =*/ ne10,
                /*.ne1  =*/ ne11,
                /*.ne2  =*/ ne12,
                /*.ne3  =*/ ne13,
                /*.nb0  =*/ sizeof(ggml_fp16_t),
                /*.nb1  =*/ sizeof(ggml_fp16_t)*ne10,
                /*.nb2  =*/ sizeof(ggml_fp16_t)*ne10*ne11,
                /*.nb3  =*/ sizeof(ggml_fp16_t)*ne10*ne11*ne12,
            };

            const int nth_cpy = std::min<int>(ne10, 256);
            const int nw0     = (ne10 + nth_cpy - 1)/nth_cpy;

            ggml_metal_encoder_set_pipeline(enc, pipeline_cpy);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_y16,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne11, ne12, ne13, nth_cpy, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            bid_src1 = bid_y16;
        }

        auto pipeline = use_iq4xs_soa ? ggml_metal_library_get_pipeline_mul_mv_iq4_xs_soa_y(lib, ne11, iq4xs_soa_variant, y32) :
                        use_kq_soa ? ggml_metal_library_get_pipeline_mul_mv_kq_soa_y(lib, ggml_metal_soa_base_type(op->src[0]->type), ne11, kq_soa_variant, y32) :
                        use_soa_w3 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w3_r4kp(lib) :
                        use_soa_w7 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w7(lib, env_soa_w7) :
                        use_soa_w6 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w6(lib, env_soa_w6, env_soa_w6_hp != 0) :
                        use_soa_skh ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_skh(lib, env_soa_skh) :
                        use_soa_w5_qw ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_qw(lib, env_soa_w5_qw) :
                        use_soa_w5 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_y(lib, soa_w5_rows, soa_w5_hp, y32) :
                        use_soa_w4 && soa_w4_r4kp ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r4kp_y(lib, soa_w4_r4kp, y32) :
                        use_soa_w4 && env_soa_w4_r3 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r3(lib) :
                        use_soa_w4 && env_soa_w4_r2 && env_soa_w4_r2_scalar ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r2_scalar(lib) :
                        use_soa_w4 && env_soa_w4_r2 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r2(lib) :
                        use_soa_w4 && env_soa_w4_k1 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_k1(lib) :
                        use_soa_w4 ? ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4(lib) :
                                     ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg, nr0, use_f16y ? GGML_TYPE_F16 : op->src[1]->type, use_di, variant);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01_eff,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ copy_y16 ? sizeof(ggml_fp16_t)           : nb10,
            /*.nb11  =*/ copy_y16 ? sizeof(ggml_fp16_t)*ne10      : nb11,
            /*.nb12  =*/ copy_y16 ? sizeof(ggml_fp16_t)*ne10*ne11 : nb12,
            /*.nb13  =*/ copy_y16 ? sizeof(ggml_fp16_t)*ne10*ne11*ne12 : nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0,                             1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,                             2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        if (use_soa_skh) {
            const int rpt = env_soa_skh == 1 ? 6 : 8;
            const int nsgtg = env_soa_skh == 1 ? 1 : 2;
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rpt - 1)/rpt, 1, 1, 32, nsgtg, 1);
        } else if (use_soa_w7 || use_soa_w6 || use_soa_w5) {
            const int rows = use_soa_w7 ? env_soa_w7 : use_soa_w6 ? env_soa_w6 : soa_w5_rows;
            const int rpt  = rows == 4 ? 4 : 2;
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rpt - 1)/rpt, 1, 1, 32, 1, 1);
        } else if (use_iq4xs_soa || use_kq_soa) {
            // widths 3/4: 4 rows x 2 simdgroups (K split); width 5: 4 rows x 1 simdgroup (full K);
            // remaining formats: width 2 likewise, 6..8 as column groups of the 4-column body (grid y)
            const int nc = ud_rem ? ud_kq_nc : ne11;
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3)/4, ud_rem ? ud_kq_groups : 1, 1, 32, nc == 5 ? 1 : 2, 1);
        } else if (use_soa_w3) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3)/4, 1, 1, 32, 2, 1);
        } else if (use_soa_w4) {
            const int rpt = soa_w4_r4kp == 4 ? 2 : soa_w4_r4kp     ? 4 :
                            env_soa_w4_r3       ? 3 : env_soa_w4_r2        ? 2 : 4;
            const int nsgk = soa_w4_r4kp ? (soa_w4_r4kp <= 3 ? 2 : 1) :
                             (env_soa_w4_k1 || env_soa_w4_r2 || env_soa_w4_r3) ? 1 : 2;
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rpt - 1)/rpt, 1, 1, 32, nsgk, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + r0ptg - 1)/r0ptg), ((ne11 + r1ptg - 1)/r1ptg), ne12*ne13, 32, nsg, 1);
        }
    } else if (
        !ggml_is_transposed(op->src[0]) &&
        !ggml_is_transposed(op->src[1]) &&
        // for now the matrix-matrix multiplication kernel only works on A14+/M1+ SoCs
        // AMD GPU and older A-chips will reuse matrix-vector multiplication kernel
        props_dev->has_simdgroup_mm && ne00 >= 64 && ne11 > ne11_mm_min) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

                // prefill f16 activations (GGML_MM_F16B=1): cast src1 into the scratch after dst, run the *_f16 tile
        ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
        const bool use_f16b = ggml_metal_mul_mat_use_f16_src1_mm(op);
        if (use_f16b) {
            assert(ggml_metal_op_mul_mat_extra_src1f16(op) != 0);

                        ggml_metal_buffer_id bid_y16 = ggml_metal_get_buffer_id(op);
            bid_y16.offs += ggml_nbytes(op);

            // contiguous vectorized cast (the generic kernel_cpy is one element per thread with 64-bit
            // index divisions - it cost more than the f16 tile saved, +5% prefill wall)
            auto pipeline_cvt = ggml_metal_library_get_pipeline_cvt_f32_f16_cont(lib);

            ggml_metal_kargs_cvt_cont cargs = {
                /*.n =*/ ne10*ne11,
            };

            const int64_t nthr = (ne10*ne11)/8;

            ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_y16,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (nthr + 255)/256, 1, 1, 256, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            bid_src1 = bid_y16;
        }

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op, use_f16b ? GGML_TYPE_F16 : GGML_TYPE_COUNT);

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ use_f16b ? sizeof(ggml_fp16_t)                : nb10,
            /*.nb11 =*/ use_f16b ? sizeof(ggml_fp16_t)*ne10           : nb11,
            /*.nb12 =*/ use_f16b ? sizeof(ggml_fp16_t)*ne10*ne11      : nb12,
            /*.nb13 =*/ use_f16b ? sizeof(ggml_fp16_t)*ne10*ne11*ne12 : nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        const size_t smem = pipeline.smem;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13, 32, nsg, 1);
    } else {
        // weight-repack probe: deinterleaved q4_0 for the batch-1 mv kernel
        ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
        uint64_t nb01_eff = nb01;

        const bool use_di = ggml_metal_op_mul_mat_try_repack_q4_0(ctx, op, bid_src0, nb01_eff);

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op, use_di);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01_eff,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nr0  =*/ nr0,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0,                             1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            op->src[0]->type == GGML_TYPE_Q8_0) {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
        }
    }

    return 1;
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert

    return ggml_type_size(GGML_TYPE_I32)*ne02;
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    return ggml_type_size(GGML_TYPE_I32)*ne02*ne21;
}

int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // src2 = ids
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);

    GGML_ASSERT(!ggml_is_transposed(op->src[0]));
    GGML_ASSERT(!ggml_is_transposed(op->src[1]));

    GGML_ASSERT(ne03 == 1);
    GGML_ASSERT(ne13 == 1);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const uint32_t r2 = 1;
    const uint32_t r3 = 1;

    // find the break-even point where the matrix-matrix kernel becomes more efficient compared
    // to the matrix-vector kernel
    // ne20 = n_used_experts
    // ne21 = n_rows (batch size)
    const int ne21_mm_id_min = 32;

    if (props_dev->has_simdgroup_mm && ne00 >= 64 && (ne21 >= ne21_mm_id_min)) {
        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        // extra buffers for intermediate id mapping
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

        {
            ggml_metal_kargs_mul_mm_id_map0 args = {
                ne02,
                ne10,
                ne11, // n_expert_used (bcast)
                nb11,
                nb12,
                ne21, // n_tokens
                ne20, // n_expert_used
                nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);
        }

        // this barrier is always needed because the next kernel has to wait for the id maps to be computed
        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11, // n_expert_used (bcast)
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne20  =*/ ne20, // n_expert_used
                /*.ne21  =*/ ne21, // n_tokens
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);

            const size_t smem = pipeline.smem;

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne21 + 31)/32, (ne01 + 63)/64, ne02, 128, 1, 1);
        }
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);

        const int64_t _ne1 = 1;
        const int64_t ne123 = ne20*ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            op->src[0]->type == GGML_TYPE_Q8_0) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/(nr0), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0*nsg - 1)/(nr0*nsg), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        }
    }

    return 1;
}

int ggml_metal_op_add_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_kargs_add_id args = {
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb11 =*/ nb11,
        /*.nb21 =*/ nb21,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_ADD_ID);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, nth, 1, 1);

    return 1;
}

bool ggml_metal_op_flash_attn_ext_use_vec(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size

    // use vec kernel if the batch size is small and if the head size is supported
    //
    // GGML_FA_VEC_MAX overrides the cutoff (default 20). The vec kernel runs one query and
    // one head per threadgroup, so it re-streams each kv-head's cache ne01*gqa times; the
    // non-vec kernel batches NQPSG=8 queries per threadgroup and drops the ne01 factor.
    // Lowering this routes speculative-verify batches to the non-vec path -- a probe for how
    // much of the redundancy is query-side.
    static const int64_t vec_max = getenv("GGML_FA_VEC_MAX") ? atoll(getenv("GGML_FA_VEC_MAX")) : 20;

    return (ne01 < vec_max) && (ne00 % 32 == 0);
}

size_t ggml_metal_op_flash_attn_ext_extra_pad(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11*ne12*ne13 +
                nb21*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11*ne12*ne13 +
                nb21*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_blk(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    if (!has_mask) {
        return res;
    }

    const bool is_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // this optimization is not useful for the vector kernels
    // note: always reserve the blk buffer to avoid graph reallocations
    //if (is_vec) {
    //    return res;
    //}

    const int nqptg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPSG : OP_FLASH_ATTN_EXT_NQPSG;
    const int ncpsg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NCPSG : OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ne1 = (ne01 + nqptg - 1)/nqptg;
    const int64_t ne0 = (ne30 + ncpsg - 1)/ncpsg;

    res += GGML_PAD(ggml_type_size(GGML_TYPE_I8)*ne0*ne1*ne32*ne33, 32);

    return res;
}


size_t ggml_metal_op_flash_attn_ext_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    // note: always reserve the temp buffer to avoid graph reallocations
    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (true) {
        const int64_t nwg = ggml_metal_flash_attn_ext_nwg_max();
        const int64_t ne01_max = std::min(ne01, 32);

        // temp buffer for writing the results from each workgroup
        // - ne20: the size of the Value head
        // -  + 2: the S and M values for each intermediate result
        res += ggml_type_size(GGML_TYPE_F32)*(ne01_max*ne02*ne03*nwg*(ne20 + 2));
    }

    return res;
}

int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    // K/V types must match, except for the TurboQuant mixed pairs (q8_0 on one side, turbo on the other)
    {
        const auto is_turbo = [](enum ggml_type t) {
            return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
        };
        GGML_ASSERT(op->src[1]->type == op->src[2]->type ||
                   (is_turbo(op->src[2]->type) && op->src[1]->type == GGML_TYPE_Q8_0) ||
                   (is_turbo(op->src[1]->type) && op->src[2]->type == GGML_TYPE_Q8_0));
    }

    //GGML_ASSERT(ggml_are_same_shape (src1, src2));
    GGML_ASSERT(ne11 == ne21);
    GGML_ASSERT(ne12 == ne22);

    GGML_ASSERT(!op->src[3] || op->src[3]->type == GGML_TYPE_F16);
    GGML_ASSERT(!op->src[3] || op->src[3]->ne[1] >= op->src[0]->ne[1] &&
            "the Flash-Attention Metal kernel requires the mask to be at least n_queries big");

    float scale;
    float max_bias;
    float logit_softcap;

    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const bool has_mask  = op->src[3] != NULL;
    const bool has_sinks = op->src[4] != NULL;
    const bool has_bias  = max_bias != 0.0f;
    const bool has_scap  = logit_softcap != 0.0f;
    // src[5] = the per-stream KV extent (ggml_flash_attn_ext_set_kv_len): each query stream's KV loop stops at
    // kv_len[iq3] instead of ne11 - only meaningful when the cache and the mask are per stream too
    // GGML_FA_KVLEN=0: ignore the extent (the kernels loop to ne11 as before) - the kernel-level kill switch
    static const bool env_fa_kvlen = getenv("GGML_FA_KVLEN") ? atoi(getenv("GGML_FA_KVLEN")) != 0 : true;
    const bool has_kvlen = env_fa_kvlen && op->src[5] != NULL && op->src[5]->ne[0] == ne03 && ne13 == ne03 && (!op->src[3] || ne33 == ne03);
    // src[6] = the per-stream KV cell offset (ggml_flash_attn_ext_set_kv_off): stream s's K/V rows start kv_off[s] rows
    // from the K/V view base instead of s*nb13 (per-slot context sizes: streams of different sizes packed back to back).
    // It is not optional: a graph that sets it has no uniform stride to fall back on
    const bool has_kvoff = op->src[6] != NULL && op->src[6]->ne[0] == ne03 && ne13 == ne03;
    GGML_ASSERT(!has_kvoff || has_kvlen);
    GGML_ASSERT(has_kvoff == (op->src[6] != NULL));

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    GGML_ASSERT(ne01 < 65536);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_src3 = has_mask  ? ggml_metal_get_buffer_id(op->src[3]) : bid_src0;
    ggml_metal_buffer_id bid_src4 = has_sinks ? ggml_metal_get_buffer_id(op->src[4]) : bid_src0;
    ggml_metal_buffer_id bid_src5 = has_kvlen ? ggml_metal_get_buffer_id(op->src[5]) : bid_src0;
    ggml_metal_buffer_id bid_src6 = has_kvoff ? ggml_metal_get_buffer_id(op->src[6]) : bid_src0;

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_pad = bid_dst;
    bid_pad.offs += ggml_nbytes(op);

    ggml_metal_buffer_id bid_blk = bid_pad;
    bid_blk.offs += ggml_metal_op_flash_attn_ext_extra_pad(op);

    ggml_metal_buffer_id bid_tmp = bid_blk;
    bid_tmp.offs += ggml_metal_op_flash_attn_ext_extra_blk(op);

    // Widths three and four normally take the vector route, which scans a GQA-shared
    // KV head once for every (query, head) row.  The Q=8 kernel can instead flatten
    // the query rows and the query heads sharing one KV head into row tiles.  Each
    // decoded Turbo4 K/V chunk is shared across the rows in a tile.  Widths five and
    // six already reach this kernel under the tuned GGML_FA_VEC_MAX=5 route.
    //
    // Keep this probe on the same exact geometry as the measured width-five/six
    // path.  In particular, the no-kvpad restriction avoids mixing the routing
    // experiment with GQA handling of a padded final cache chunk.  The vector-sized
    // block-map reservation is larger than the batched route needs at these widths.
    static const char * env_fa_gqa_heads = getenv("GGML_FA_GQA_HEADS");
    const bool is_turbo4_kv = op->src[1]->type == GGML_TYPE_TURBO4_0 || op->src[2]->type == GGML_TYPE_TURBO4_0;
    const int32_t gqa_ratio = ne12 > 0 && ne02 % ne12 == 0 ? ne02/ne12 : 1;
    const bool gqa_ratio_enabled = env_fa_gqa_heads ? ggml_metal_env_has_i32(env_fa_gqa_heads, gqa_ratio) :
                                                     (!props_dev->has_tensor && gqa_ratio == 6);
    // kernel census 2026-09-06 (perf/kernel-census.md): the f16 decode FA at width 4 was the table's largest
    // per-work outlier (4.5x the class-best instructions per useful GFLOP: a half-empty 8-query tile plus
    // K/V streamed once per 4 rows). The GQA-reuse tile fixes both and was only ever routed for Turbo4 KV.
    static const bool env_fa_gqa_f16 = getenv("GGML_FA_GQA_F16") != nullptr && atoi(getenv("GGML_FA_GQA_F16")) != 0;
    const bool is_f16_kv = op->src[1]->type == GGML_TYPE_F16 && op->src[2]->type == GGML_TYPE_F16;
    // head sizes >= 512 run the batched kernel at nsg 8, whose dispatch instantiates the GQA row tile only for
    // the Turbo4 TR forms (dk 128/256): the flattened grid would run as GQAH = 1 there (wrong output; the f16
    // hsk 512/576 GQA4 width-3 test cases, found 2026-09-16 - no model in use has such heads)
    // GGML_FA_GQA_WMIN_MS: the smallest verify width that takes the GQA tile when the FA call is multi-stream (ne03 > 1;
    // default 3 = the single-stream rule). A multi-slot round under the slot budget verifies at width 1-2, where the
    // 8-row tile streams each KV head once per query head (6x the traffic of the GQA tile at a 96K stream). Single-stream
    // calls keep the width >= 3 rule, so the one-slot lineage is untouched (per-slot context sizes, 2026-09-24)
    // GGML_FA_GQA_WMIN_KVMIN: the multi-stream rule applies only when the call's KV extent (ne11, the ubatch's longest
    // stream) exceeds this many cells; at short extents the per-KV-head tile pass is not cheaper than the per-head
    // 8-row passes (executors alone at 512 cells: -2%), at 96K it is 6x cheaper. 0 = every extent.
    static const int env_fa_gqa_wmin_ms = getenv("GGML_FA_GQA_WMIN_MS") ? atoi(getenv("GGML_FA_GQA_WMIN_MS")) : 3;
    static const int env_fa_gqa_wmin_kvmin = getenv("GGML_FA_GQA_WMIN_KVMIN") ? atoi(getenv("GGML_FA_GQA_WMIN_KVMIN")) : 0;
    // GGML_FA_GQA_WMIN_ALL=1: apply the width minimum to single-stream calls too (a pricing probe: the tile at width 1-2
    // on one sequence, where llama-perplexity -ub W scores it against the 8-row route)
    static const bool env_fa_gqa_wmin_all = getenv("GGML_FA_GQA_WMIN_ALL") && atoi(getenv("GGML_FA_GQA_WMIN_ALL")) != 0;
    // GGML_FA_GQA_WMIN=<w>: the GQA tile from this width up on ANY cache, stream count and extent (default 3 = the
    // rules above). The pick sets 1: the width-1/2 route it replaces is the VEC kernel (GGML_FA_VEC_MAX=3 sends
    // ne01 < 3 there), which streams each KV head once per query head; on Turbo4 it also dequantizes through a
    // half table. One stream, per call, Turbo4: 8K w1 287 -> 74 us, w2 537 -> 125; 100K w1 3752 -> 800, w2 6972 -> 1335
    // (both lines within 10%), and the tile is the closer kernel to exact (2.0e-4 vs 3.7e-4 relRMS per layer).
    // f16 timed the same evening (perf/per-slot-ctx.md, 2026-09-24)
    static const int env_fa_gqa_wmin = getenv("GGML_FA_GQA_WMIN") ? atoi(getenv("GGML_FA_GQA_WMIN")) : 3;
    const int gqa_wmin = env_fa_gqa_wmin < 3 ? env_fa_gqa_wmin :
                         (ne03 > 1 || env_fa_gqa_wmin_all) && ne11 > env_fa_gqa_wmin_kvmin ? env_fa_gqa_wmin_ms : 3;
    // GGML_FA_GQA_WMAX: the largest verify width that takes the GQA tile (default 6 = the rule the 8-row tile was set
    // under: width 8 x 6 heads = six 8-row tiles = six KV passes, no better than the plain route). Above 6 the tile
    // engages only where the 24-row plan would take the rows (ggml_metal_flash_attn_ext_q24 > 0: Turbo4 TR 7/9, dk 256,
    // GGML_FA_Q24_ROWS): 48 rows = two 24-row tiles = two KV passes per KV head against the plain batched kernel's six,
    // one per query head (perf/fa-w8-gqa-tile.md, 2026-09-30). Every other cache/form keeps the width <= 6 rule.
    static const int env_fa_gqa_wmax = getenv("GGML_FA_GQA_WMAX") ? atoi(getenv("GGML_FA_GQA_WMAX")) : 6;
    const bool gqa_wmax_ok = ne01 <= 6 || (ne01 <= env_fa_gqa_wmax && ggml_metal_flash_attn_ext_q24(op, gqa_ratio) > 0);
    const bool use_gqa_reuse = gqa_ratio_enabled && (is_turbo4_kv || (env_fa_gqa_f16 && is_f16_kv)) && ne00 < 512 &&
                               ne01 >= gqa_wmin && gqa_wmax_ok && (gqa_ratio == 4 || gqa_ratio == 6) &&
                               !has_sinks && !has_bias &&
                               ne11 % OP_FLASH_ATTN_EXT_NCPSG == 0;
    const bool use_vec = ggml_metal_op_flash_attn_ext_use_vec(op) && !(use_gqa_reuse && ne01 <= 4);

    // GGML_FA_DEBUG=1: one line per distinct FA call shape, to see what the server actually
    // dispatches (multi-stream caches make ne03/ne13/ne33 > 1).
    {
        static const bool fa_debug = getenv("GGML_FA_DEBUG") != nullptr;
        if (fa_debug) {
            static std::set<std::string> seen;
            char buf[512];
            snprintf(buf, sizeof(buf), "fa: q[%lld,%lld,%lld,%lld] k[%lld,%lld,%lld,%lld] v[%lld,%lld,%lld,%lld] mask[%lld,%lld,%lld,%lld] nb03=%zu nb13=%zu nb23=%zu nb33=%zu types k=%s v=%s vec=%d gqa=%d kvl=%d",
                (long long) ne00, (long long) ne01, (long long) ne02, (long long) ne03,
                (long long) ne10, (long long) ne11, (long long) ne12, (long long) ne13,
                (long long) ne20, (long long) ne21, (long long) ne22, (long long) ne23,
                (long long) (has_mask ? op->src[3]->ne[0] : 0), (long long) (has_mask ? op->src[3]->ne[1] : 0),
                (long long) (has_mask ? op->src[3]->ne[2] : 0), (long long) (has_mask ? op->src[3]->ne[3] : 0),
                (size_t) op->src[0]->nb[3], (size_t) op->src[1]->nb[3], (size_t) op->src[2]->nb[3], (size_t) (has_mask ? op->src[3]->nb[3] : 0),
                ggml_type_name(op->src[1]->type), ggml_type_name(op->src[2]->type), (int) use_vec, (int) use_gqa_reuse, (int) has_kvlen);
            if (seen.insert(buf).second) {
                GGML_LOG_INFO("%s\n", buf);
            }
        }
    }

    if (!use_vec) {
        // half8x8 kernel
        // the 24-row decode tile (GGML_FA_Q24, O register-resident) before the 16-row prefill tile
        const int is_or = ggml_metal_flash_attn_ext_q24(op, use_gqa_reuse ? gqa_ratio : 1) > 0 ? 1 : 0;
        // GGML_FA_Q32 (exp/fa-prefill-200k): the 32-row prefill tile - O resident like the 24-row one (no O scratch), on the plain grid
        const int is_q32 = !is_or && ggml_metal_flash_attn_ext_q32(op, use_gqa_reuse ? gqa_ratio : 1) ? 1 : 0;
        const int nqptg = is_or ? 24 : is_q32 ? 32 : ggml_metal_flash_attn_ext_q16(op, use_gqa_reuse ? gqa_ratio : 1) ? 16 : OP_FLASH_ATTN_EXT_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11 % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11,
                /*.nb12    =*/nb12,
                /*.nb13    =*/nb13,
                /*.nb21    =*/nb21,
                /*.nb22    =*/nb22,
                /*.nb23    =*/nb23,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, has_kvoff, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_src6, 5);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        // The GQA kernel addresses each query row's broadcast mask directly.  Its
        // flattened (query, head) grid cannot consume the per-Q-tile classification
        // map, so do not scan the entire mask to produce a buffer it will ignore.
        if (has_mask && !use_gqa_reuse) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, has_kvlen, nqptg, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_src5, 3);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // the Turbo4 TR form dequantizes into registers and needs no K scratch; at the 16-row tile the
        // rest of the layout is exactly the 32 KB threadgroup budget (perf/ud-model.md step 16)
        const int is_q = ggml_is_quantized(op->src[1]->type) && !((nqptg == 16 || nqptg == 32) && ggml_metal_flash_attn_ext_tr(op) > 0) ? 1 : 0;

        // 2*(2*ncpsg)
        // ncpsg soft_max values + ncpsg mask values
        //
        // 16*32*(nsg)
        // the shared memory needed for the simdgroups to load the KV cache
        // each thread loads (dequantizes) 16 head elements, there are 32 threads in th SG
        //
        // the OR form keeps O in registers: no O scratch; its K scratch (is_q) holds the staged pair table and
        // the per-row softmax factors (24 x (256 + 4 x 64) halves + 16 x 32 x 8 = exactly 32 KB at nsg 8)
// the O scratch width follows the kernel: 64-padded for the 16-row tile and 64-multiple heads, 32-padded otherwise (dk 72)
#define FATTN_PV(nsg) (ne20 % 64 == 0 ? GGML_PAD(ne20, 64) : nqptg > 8 ? GGML_PAD(ne20, 32*(nsg)) : GGML_PAD(ne20, 8*(nsg)))
#define FATTN_SMEM(nsg) (GGML_PAD((nqptg*(ne00 + ((is_or || is_q32) ? 0 : 2*FATTN_PV(nsg)) + 2*(2*ncpsg)) + is_q*(16*32*(nsg)))*(sizeof(float)/2), 16))

        //int64_t nsgmax = 4;
        //
        //if (is_q) {
        //    nsgmax = 2;
        //    while (true) {
        //        const size_t smem = FATTN_SMEM(nsgmax);
        //        if (smem > props_dev->max_theadgroup_memory_size) {
        //            break;
        //        }
        //        nsgmax *= 2;
        //    }
        //    nsgmax /= 2;
        //}

        // simdgroups per threadgroup (a.k.a. warps)
        //nsg = ne01 <= nqptg ? MAX(4, MIN(nsgmax, MIN(ne11/ncpsg, (int64_t) pipeline.maxTotalThreadsPerThreadgroup/32))) : 4;
        // the 16-row query tile runs 8 simdgroups (one score tile and 4 output tiles per simdgroup: zero
        // spill where 4 simdgroups spill 32 B, perf/fa-long-context.md); GGML_FA_Q16_NSG overrides
        static const int env_fa_q16_nsg = getenv("GGML_FA_Q16_NSG") ? atoi(getenv("GGML_FA_Q16_NSG")) : 8;
        static const int env_fa_q24_nsg = getenv("GGML_FA_Q24_NSG") ? atoi(getenv("GGML_FA_Q24_NSG")) : 8;
        int32_t nsg = ne00 >= 512 ? 8 : (nqptg == 24 ? env_fa_q24_nsg : nqptg == 32 ? 8 : nqptg == 16 ? env_fa_q16_nsg : 4);
        // dk 72: the 16-row tile needs 4 column tiles per simdgroup (PV 128 / 4 simdgroups), GGML_FA_Q16_NSG_DK72 overrides
        static const int env_fa_q16_nsg_dk72 = getenv("GGML_FA_Q16_NSG_DK72") ? atoi(getenv("GGML_FA_Q16_NSG_DK72")) : 4;
        if (nqptg == 16 && ne00 == 72) {
            nsg = env_fa_q16_nsg_dk72;
        }
        // dk 72 at the 8-row tile: 2 simdgroups (PV 80 instead of 96), default; GGML_FA_NSG_DK72=4 = the nsg 4 form; f16 K/V only
        static const int env_fa_nsg_dk72 = getenv("GGML_FA_NSG_DK72") ? atoi(getenv("GGML_FA_NSG_DK72")) : 2;
        // prefill-sized batches only: below 33 queries the split (nwg) and GQA-packed routes need gqah > 1 / nwg > 1
        // instantiations the nsg 2 case does not have (8 decode-shaped eval cases failed without this)
        if (nqptg == 8 && ne00 == 72 && ne20 == 72 && op->src[1]->type == GGML_TYPE_F16 && env_fa_nsg_dk72 == 2 && ne01 > 32) {
            nsg = 2;
        }

        const size_t smem = FATTN_SMEM(nsg);

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ ne11,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ int32_t(nb11/nb10),
            /*.nb11          =*/ nb11,
            /*.nb12          =*/ nb12,
            /*.nb13          =*/ nb13,
            /*.ns20          =*/ int32_t(nb21/nb20),
            /*.nb21          =*/ nb21,
            /*.nb22          =*/ nb22,
            /*.nb23          =*/ nb23,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.iqr_off       =*/ 0,
        };

        // GGML_FA_MM_NWG splits the KV cache across workgroups for this kernel.
        //
        // It already shares every cache chunk across its Q=8 query rows, so unlike the vec
        // kernel it needs no extra traffic to widen the batch -- what it lacks is
        // parallelism: at decode it dispatches only (ne01/Q, ne02, ne03) threadgroups, i.e.
        // 24 for a 24-head model, which is why routing verify batches to it measured no
        // better than the vec kernel. Splitting the cache gives it both.
        //
        // Restricted to ne01 <= 32 because the temp buffer is reserved for
        // min(ne01, 32)*ne02*ne03 rows -- prefill-sized batches would overflow it, and they
        // have plenty of threadgroups already.
        static const int env_fa_mm_nwg = getenv("GGML_FA_MM_NWG") ? atoi(getenv("GGML_FA_MM_NWG")) : 1;
        static const int env_fa_turbo_nwg = getenv("GGML_FA_TURBO_NWG") ? atoi(getenv("GGML_FA_TURBO_NWG")) : 0;
        static const int env_fa_gqa_w3_nwg = getenv("GGML_FA_GQA_W3_NWG") ? atoi(getenv("GGML_FA_GQA_W3_NWG")) : 0;
        static const int env_fa_gqa4_nwg = getenv("GGML_FA_GQA4_NWG") ? atoi(getenv("GGML_FA_GQA4_NWG")) : 0;

        // Width three and GQA4 have different grid shapes from the GQA6 target path and
        // benefit from their own occupancy settings.  Keep them opt-in so untuned GPUs
        // inherit the general setting.
        const int requested_nwg0 = is_turbo4_kv && env_fa_turbo_nwg > 0 ? env_fa_turbo_nwg :
                                  use_gqa_reuse && gqa_ratio == 4 && env_fa_gqa4_nwg > 0 ? env_fa_gqa4_nwg :
                                  use_gqa_reuse && ne01 == 3 && env_fa_gqa_w3_nwg > 0 ? env_fa_gqa_w3_nwg :
                                  env_fa_mm_nwg;

        // the 24-row tile's grid is one threadgroup per KV head per split; GGML_FA_Q24_NWG gives it its own split
        // width (capped by GGML_FA_NWG_MAX, 64 max: two partials per reduce lane), default 0 = the route's width
        // (the pick's 20): byte-identical end to end; 40 is -1.5% per call at 96K and worse at 8K/24K, and a
        // lineage move (perf/fa-decode-tile24.md)
        static const int env_fa_q24_nwg = getenv("GGML_FA_Q24_NWG") ? atoi(getenv("GGML_FA_Q24_NWG")) : 0;
        const int requested_nwg = is_or && env_fa_q24_nwg > 0 ? env_fa_q24_nwg : requested_nwg0;

        int32_t nwg = 1;
        if (requested_nwg > 1 && ne01 <= 32) {
            nwg = std::min<int32_t>(requested_nwg, ggml_metal_flash_attn_ext_nwg_max());

            // never launch more workgroups than there are cache chunks
            nwg = std::min<int32_t>(nwg, (ne11 + ncpsg - 1)/ncpsg);
            nwg = std::max<int32_t>(nwg, 1);
        }

        // Flatten the query heads sharing a KV head into the existing Q=8 row tile so
        // each Turbo4 K/V chunk is dequantized once for up to eight (query, head) rows.
        // This is transient tile reuse: no expanded cache is allocated.  Restrict the
        // path to the measured Qwen target (GQA6) and DFlash drafter (GQA4) geometries,
        // and to widths where it reduces the number of cache passes.
        // Pre-M5 benefits from the reuse by default; keep newer tensor hardware on the
        // established path until it is measured there.  GGML_FA_GQA_HEADS=1/4/6/4,6
        // is the per-process A/B override.
        const int32_t gqa_heads = use_gqa_reuse ? gqa_ratio : 1;

        if (gqa_heads > 1) {
            static bool logged_gqa4 = false;
            static bool logged_gqa6 = false;
            bool & logged = gqa_heads == 4 ? logged_gqa4 : logged_gqa6;
            if (!logged) {
                GGML_LOG_INFO("%s: Turbo4 FA sharing each decoded KV tile across %d GQA heads\n", __func__, gqa_heads);
                logged = true;
            }
        }

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext(
                lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, has_kvlen, has_kvoff, nsg, nwg, gqa_heads, nqptg);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, nwg == 1 ? bid_dst : bid_tmp, 8);
        ggml_metal_encoder_set_buffer  (enc, bid_src5, 9);
        ggml_metal_encoder_set_buffer  (enc, bid_src6, 10);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        // the 24-row tile with a remainder (GGML_FA_Q24_ROWS: width 5 = 30 GQA rows, width 6 = 36): the full tiles go
        // to the 24-row kernel and the remainder rows to a smaller tile of the same op at the same split width, all
        // partials into the one reduce. A padded 24-row tile costs a full one (24 + 6 rows measured +16% over four
        // 8-row tiles at 96K), an 18-row remainder (width 3) is one 24-row tile (-17%). perf/fa-decode-tile24.md
        //   GGML_FA_Q24_TILE (24 default, 16): the main tile;  GGML_FA_Q24_REM (8 default, 16): the remainder tile
        //   above 8 rows (the 16-row O-resident tile, qtl4w16o / qtnw16o)
        if (!is_or) {
            ggml_metal_encoder_dispatch_threadgroups(enc,
                    (ne01*gqa_heads + nqptg - 1)/nqptg, (ne02 + gqa_heads - 1)/gqa_heads, ne03*nwg,
                    32, nsg, 1);
        } else {
            // the plan (measured per tile at 96K, one threadgroup per core: 24-row 1.0, 16-row 0.66, a lone 8-row grid
            // 0.55 of the 24-row tile's time): greedy 24-row tiles; a remainder above 16 rows is another 24 (18 = width
            // 3: 1.0 vs 16 + 8 = 1.21), above 8 a 16-row tile (36 = width 6: 24 + 16 = 1.66 vs 16 + 16 + 8 = 1.87), of
            // 1-8 rows the last 24 + 8 becomes 16 + 16 (30 = width 5: 1.31 vs 1.55). GGML_FA_Q24_REM=8 keeps the 8-row
            // remainder, GGML_FA_Q24_TILE=16 makes every tile 16-row (the probe arms of the widths section).
            static const int env_fa_q24_tile = getenv("GGML_FA_Q24_TILE") ? atoi(getenv("GGML_FA_Q24_TILE")) : 24;
            static const int env_fa_q24_rem  = getenv("GGML_FA_Q24_REM")  ? atoi(getenv("GGML_FA_Q24_REM"))  : 0;
            const int32_t rows = ne01*gqa_heads;
            int32_t n24 = 0, n16 = 0, n8 = 0, rem = rows;
            if (env_fa_q24_tile == 16) {
                n16 = rows/16; rem = rows%16;
                if (rem > 8) { n16++; rem = 0; }
            } else {
                n24 = rows/24; rem = rows%24;
                if (rem > 16) { n24++; rem = 0; }
                if (env_fa_q24_rem != 8) {
                    if (rem > 8) { n16 = 1; rem = 0; }
                    else if (rem > 0 && n24 >= 1) { n24--; n16 = 2; rem = 0; }
                }
            }
            n8 = (rem + OP_FLASH_ATTN_EXT_NQPSG - 1)/OP_FLASH_ATTN_EXT_NQPSG;

            const int32_t kinds[3] = { 24, 16, OP_FLASH_ATTN_EXT_NQPSG };
            const int32_t counts[3] = { n24, n16, n8 };
            int32_t row0 = 0;
            for (int t = 0; t < 3; ++t) {
                if (counts[t] == 0) {
                    continue;
                }
                const int32_t q_t   = kinds[t];
                const int32_t nsg_t = q_t == 24 ? nsg : q_t == 16 ? 8 : 4;
                const int     or_t  = q_t != OP_FLASH_ATTN_EXT_NQPSG ? 1 : 0;
                const size_t smem_t = GGML_PAD((q_t*(ne00 + (or_t ? 0 : 2*GGML_PAD(ne20, 64)) + 2*(2*ncpsg)) + is_q*(16*32*nsg_t))*(sizeof(float)/2), 16);

                args.iqr_off = row0;

                auto pipeline_t = ggml_metal_library_get_pipeline_flash_attn_ext(
                        lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, has_kvlen, has_kvoff, nsg_t, nwg, gqa_heads, q_t);

                ggml_metal_encoder_set_pipeline(enc, pipeline_t);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_t, 0);

                ggml_metal_encoder_dispatch_threadgroups(enc,
                        counts[t], (ne02 + gqa_heads - 1)/gqa_heads, ne03*nwg,
                        32, nsg_t, 1);

                row0 += counts[t]*q_t;
            }
        }

        if (nwg > 1) {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            // the partials use the same layout as the vec kernel, so the same reduction applies
            const int32_t nrows = ne1*ne2*ne3;

            ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
                nrows,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*std::min<int32_t>(nwg, 32), 1, 1);
        }
#undef FATTN_SMEM
    } else {
        // half4x4 kernel
        //
        // GGML_FA_NQ sets the query rows per threadgroup (default 1 = upstream behaviour).
        // The vec kernel otherwise runs one query per threadgroup, so each kv-head's cache
        // is re-streamed ne01 times per layer; batching the rows lets one threadgroup fetch
        // a chunk once and score it against all of them. Only exact divisors of ne01 are
        // used, so no padded query rows are ever scored.
        static const int env_fa_nq = getenv("GGML_FA_NQ") ? atoi(getenv("GGML_FA_NQ")) : 1;

        int nqptg = OP_FLASH_ATTN_EXT_VEC_NQPSG;       // queries per threadgroup
        if (env_fa_nq > 1) {
            for (int c = std::min<int>(env_fa_nq, OP_FLASH_ATTN_EXT_VEC_MAX_NQ); c > 1; --c) {
                if (ne01 % c == 0) {
                    nqptg = c;
                    break;
                }
            }
        }

        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!
        const int nhptg = 1;                           // heads per threadgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 1  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11 % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11,
                /*.nb12    =*/nb12,
                /*.nb13    =*/nb13,
                /*.nb21    =*/nb21,
                /*.nb22    =*/nb22,
                /*.nb23    =*/nb23,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, has_kvoff, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_src6, 5);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // note: for simplicity assume the K is larger or equal than V
        GGML_ASSERT(ne10 >= ne20);

        // ne00 + 2*ncpsg*(nsg)
        // for each query, we load it as f16 in shared memory (ne00)
        // and store the soft_max values and the mask
        //
        // ne20*(nsg)
        // each simdgroup has a full f32 head vector in shared mem to accumulate results
        //
        // with nqptg > 1 the shared memory is NQ-strided: nqptg query vectors, then
        // nsg*nqptg scratch blocks and nsg*nqptg result blocks
#define FATTN_SMEM(nsg) (GGML_PAD((((int64_t) GGML_PAD(ne00, 128) + (4*ncpsg + 2*GGML_PAD(ne20, 128))*(nsg))*(nqptg))*(sizeof(float)/2), 16))

        int64_t nsg = 1;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (false) {
            // for small KV caches, we could launch a single workgroup and write the results directly to dst/
            // however, this does not lead to significant improvement, so disabled
            nwg = 1;
            nsg = 4;
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*ncpsg < ne11 && nsg < 4) {
                nsg *= 2;
            }
        }

        // GGML_FA_NSG pins simdgroups per threadgroup. With nqptg > 1 each simdgroup keeps
        // its own K/V chunk in flight, so nsg copies compete for L1 and the per-query
        // re-reads miss; pinning nsg=1 tests whether the re-reads can be served locally.
        static const int env_fa_nsg = getenv("GGML_FA_NSG") ? atoi(getenv("GGML_FA_NSG")) : 0;
        if (env_fa_nsg > 0) {
            nsg = env_fa_nsg;
        }

        // batching query rows multiplies the shared-memory footprint -- give back
        // simdgroups rather than overflow the threadgroup budget
        while (nsg > 1 && FATTN_SMEM(nsg) > (int64_t) props_dev->max_theadgroup_memory_size) {
            nsg /= 2;
        }

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ ne11,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ int32_t(nb11/nb10),
            /*.nb11          =*/ nb11,
            /*.nb12          =*/ nb12,
            /*.nb13          =*/ nb13,
            /*.ns20          =*/ int32_t(nb21/nb20),
            /*.nb21          =*/ nb21,
            /*.nb22          =*/ nb22,
            /*.nb23          =*/ nb23,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, has_kvlen, has_kvoff, nsg, nwg, nqptg);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_src5, 8);
        ggml_metal_encoder_set_buffer  (enc, bid_src6, 9);

        const size_t smem = FATTN_SMEM(nsg);

        //printf("smem: %zu, max: %zu, nsg = %d, nsgmax = %d\n", smem, props_dev->max_theadgroup_memory_size, (int) nsg, (int) nsgmax);
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) == 0);

            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_dst, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);
        } else {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_tmp, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            // reduce the results from the workgroups
            {
                const int32_t nrows = ne1*ne2*ne3;

                ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
                    nrows,
                };

                auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

                ggml_metal_encoder_set_pipeline(enc, pipeline0);
                ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

                ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*nwg, 1, 1);
            }
        }
#undef FATTN_SMEM
    }

    return 1;
}

// Snake activation autofuse: mul -> sin -> sqr -> mul -> add
static bool ggml_metal_op_can_fuse_snake(ggml_metal_op_t ctx, int idx) {
    static constexpr ggml_op snake_ops[5] = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

    if (ctx->node(idx)->op != GGML_OP_MUL || !ctx->can_fuse(idx, snake_ops, 5)) {
        return false;
    }

    const ggml_tensor * mul0     = ctx->node(idx + 0);
    const ggml_tensor * sin_node = ctx->node(idx + 1);
    const ggml_tensor * sqr      = ctx->node(idx + 2);
    const ggml_tensor * mul1     = ctx->node(idx + 3);
    const ggml_tensor * add      = ctx->node(idx + 4);

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b    = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);
    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);
    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

static int ggml_metal_op_add_rms_norm(ggml_metal_op_t ctx, int idx);

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion && ggml_metal_op_can_fuse_snake(ctx, idx)) {
        return ggml_metal_op_snake_fused(ctx, idx);
    }

    // small-op fusion (GGML_FUSE_SMALL bit 8): residual add + rms_norm + mul(w) in one kernel
    if (ctx->node(idx)->op == GGML_OP_ADD && ggml_metal_addnorm_match(ctx, idx)) {
        return ggml_metal_op_add_rms_norm(ctx, idx);
    }

    ggml_tensor * op = ctx->node(idx);

    // the rewritten gated norm's MUL that its norm did not fuse (encoder boundary, or the alias guard):
    // silu(z) over z (its only use - the rewrite checks that), then dst = wmul * z - the two dispatches
    // the graph had. Not silu into dst: dst is wmul's block in place, and staging there wiped wmul.
    if (op->op == GGML_OP_MUL && ggml_get_op_params_i32(op, 0) == GGML_METAL_FUSE_SMALL_GS_MARK) {
        ggml_metal_library_t lib = ctx->lib;
        ggml_metal_encoder_t enc = ctx->enc;
        const ggml_tensor * z = op->src[1];
        ggml_tensor tmp = *op;
        tmp.op = GGML_OP_UNARY;
        ggml_set_op_params_i32(&tmp, 0, GGML_UNARY_OP_SILU);
        tmp.src[0] = (ggml_tensor *) z;
        auto pipeline_silu = ggml_metal_library_get_pipeline_unary(lib, &tmp);
        ggml_metal_kargs_unary uargs = {
            /*.ne00  =*/ (int32_t) z->ne[0], /*.ne01 =*/ (int32_t) z->ne[1], /*.ne02 =*/ (int32_t) z->ne[2], /*.ne03 =*/ (int32_t) z->ne[3],
            /*.nb00  =*/ z->nb[0], /*.nb01 =*/ z->nb[1], /*.nb02 =*/ z->nb[2], /*.nb03 =*/ z->nb[3],
            /*.ne0   =*/ (int32_t) op->ne[0], /*.ne1 =*/ (int32_t) op->ne[1], /*.ne2 =*/ (int32_t) op->ne[2], /*.ne3 =*/ (int32_t) op->ne[3],
            /*.nb0   =*/ op->nb[0], /*.nb1 =*/ op->nb[1], /*.nb2 =*/ op->nb[2], /*.nb3 =*/ op->nb[3],
            /*.slope =*/ 0.0f, /*.scale =*/ 0.0f, /*.bias =*/ 0.0f, /*.val =*/ 0.0f, /*.min =*/ 0.0f, /*.max =*/ 0.0f,
        };
        if (pipeline_silu.c4) {
            uargs.ne00 /= 4;
            uargs.ne0  /= 4;
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline_silu);
        ggml_metal_encoder_set_bytes   (enc, &uargs, sizeof(uargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z),  1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z),  2);
        if (pipeline_silu.cnt) {
            ggml_metal_encoder_dispatch_threadgroups(enc, pipeline_silu.c4 ? ggml_nelements(op)/4 : ggml_nelements(op), 1, 1, 1, 1, 1);
        } else {
            const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_silu));
            const int nth = MIN(uargs.ne00, nth_max);
            const int nk0 = (uargs.ne00 + nth - 1)/nth;
            ggml_metal_encoder_dispatch_threadgroups(enc, nk0*uargs.ne01, uargs.ne02, uargs.ne03, nth, 1, 1);
        }
        ggml_metal_op_concurrency_reset(ctx);
        ggml_tensor mul = *op;
        ggml_set_op_params_i32(&mul, 0, 0);
        // src1 stays z (silu(z) now); dst may be src0's block (in place): the bin kernel reads and writes each element once
        ggml_metal_library_t lib2 = lib;
        GGML_TENSOR_LOCALS( int32_t, mne0, mul.src[0], ne);
        GGML_TENSOR_LOCALS(uint64_t, mnb0, mul.src[0], nb);
        GGML_TENSOR_LOCALS( int32_t, mne,  &mul,        ne);
        GGML_TENSOR_LOCALS(uint64_t, mnb,  &mul,        nb);
        ggml_metal_buffer_id mb_src0 = ggml_metal_get_buffer_id(mul.src[0]);
        ggml_metal_buffer_id mb_dst  = ggml_metal_get_buffer_id(op);
        ggml_metal_kargs_bin margs = {
            /*.ne00 =*/ mne00, /*.ne01 =*/ mne01, /*.ne02 =*/ mne02, /*.ne03 =*/ mne03,
            /*.nb00 =*/ mnb00, /*.nb01 =*/ mnb01, /*.nb02 =*/ mnb02, /*.nb03 =*/ mnb03,
            /*.ne10 =*/ mne0,  /*.ne11 =*/ mne1,  /*.ne12 =*/ mne2,  /*.ne13 =*/ mne3,
            /*.nb10 =*/ mnb0,  /*.nb11 =*/ mnb1,  /*.nb12 =*/ mnb2,  /*.nb13 =*/ mnb3,
            /*.ne0  =*/ mne0,  /*.ne1  =*/ mne1,  /*.ne2  =*/ mne2,  /*.ne3  =*/ mne3,
            /*.nb0  =*/ mnb0,  /*.nb1  =*/ mnb1,  /*.nb2  =*/ mnb2,  /*.nb3  =*/ mnb3,
            /*.offs =*/ 0,
            /*.o1   =*/ { 0 },
        };
        auto pipeline_mul = ggml_metal_library_get_pipeline_bin(lib2, &mul, 1);
        if (pipeline_mul.c4) {
            margs.ne00 /= 4;
            margs.ne10 /= 4;
            margs.ne0  /= 4;
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline_mul);
        ggml_metal_encoder_set_bytes   (enc, &margs, sizeof(margs), 0);
        ggml_metal_encoder_set_buffer  (enc, mb_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z), 2);
        ggml_metal_encoder_set_buffer  (enc, mb_dst,  3);
        if (pipeline_mul.cnt) {
            ggml_metal_encoder_dispatch_threadgroups(enc, margs.ne0, ggml_nrows(op), 1, 1, 1, 1);
        } else {
            const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_mul));
            int nth = 1;
            while (2*nth < margs.ne0 && nth < nth_max) {
                nth *= 2;
            }
            ggml_metal_encoder_dispatch_threadgroups(enc, mne01, mne02, mne03, nth, 1, 1);
        }
        // the twin, if this output carries one
        if (ggml_metal_op_extra_f16_twin(op) > 0) {
            ggml_metal_op_concurrency_reset(ctx);
            ggml_metal_buffer_id bid_twin = mb_dst;
            bid_twin.offs += ggml_nbytes(op);
            auto pipeline_cvt = ggml_metal_library_get_pipeline_cvt_f32_f16_cont(lib);
            ggml_metal_kargs_cvt_cont cargs = { /*.n =*/ ggml_nelements(op) };
            const int64_t nthr = ggml_nelements(op)/8;
            ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, mb_dst,   1);
            ggml_metal_encoder_set_buffer  (enc, bid_twin, 2);
            ggml_metal_encoder_dispatch_threadgroups(enc, (nthr + 255)/256, 1, 1, 256, 1, 1);
        }
        return 1;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion;

    const int debug_fusion = ctx->debug_fusion;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { bid_src1.offs },
    };

    ggml_op fops[8];

    int n_fuse = 1;

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion) {
        fops[0] = GGML_OP_ADD;
        fops[1] = GGML_OP_ADD;
        fops[2] = GGML_OP_ADD;
        fops[3] = GGML_OP_ADD;
        fops[4] = GGML_OP_ADD;
        fops[5] = GGML_OP_ADD;
        fops[6] = GGML_OP_ADD;
        fops[7] = GGML_OP_ADD;

        // note: in metal, we sometimes encode the graph in parallel so we have to avoid fusing ops
        //       across splits. idx_end indicates the last node in the current split
        for (n_fuse = 0; n_fuse <= 6; ++n_fuse) {
            if (!ctx->can_fuse(idx + n_fuse, fops + n_fuse, 2)) {
                break;
            }

            ggml_tensor * f0 = ctx->node(idx + n_fuse);
            ggml_tensor * f1 = ctx->node(idx + n_fuse + 1);

            if (f0 != f1->src[0]) {
                break;
            }

            // b[0] === b[1] === ...
            if (!ggml_are_same_layout(f0->src[1], f1->src[1])) {
                break;
            }

            // only fuse ops if src1 is in the same Metal buffer
            ggml_metal_buffer_id bid_fuse = ggml_metal_get_buffer_id(f1->src[1]);
            if (bid_fuse.metal != bid_src1.metal) {
                break;
            }

            //ctx->fuse_cnt[ops[n_fuse + 1]->op]++;

            args.o1[n_fuse + 1] = bid_fuse.offs;
        }

        ++n_fuse;

        if (debug_fusion > 1 && n_fuse > 1) {
            GGML_LOG_DEBUG("%s: fuse: ADD x %d\n", __func__, n_fuse);
        }
    }

    // the offsets of src1 and all fused buffers are relative to the start of the src1 buffer
    bid_src1.offs = 0;

    struct ggml_metal_pipeline_with_params pipeline;

    pipeline = ggml_metal_library_get_pipeline_bin(lib, op, n_fuse);

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

    if (pipeline.cnt) {
        ggml_metal_encoder_dispatch_threadgroups(enc, args.ne0, ggml_nrows(op), 1, 1, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;

        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    // small-op fusion: a twin-bearing MUL the norm op did not fuse still owes its f16 twin
    if (n_fuse == 1 && op->op == GGML_OP_MUL && ggml_metal_op_extra_f16_twin(op) > 0) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_buffer_id bid_twin = bid_dst;
        bid_twin.offs += ggml_nbytes(op);

        auto pipeline_cvt = ggml_metal_library_get_pipeline_cvt_f32_f16_cont(lib);

        ggml_metal_kargs_cvt_cont cargs = {
            /*.n =*/ ggml_nelements(op),
        };
        const int64_t nthr = ggml_nelements(op)/8;

        ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  1);
        ggml_metal_encoder_set_buffer  (enc, bid_twin, 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nthr + 255)/256, 1, 1, 256, 1, 1);
    }

    return n_fuse;
}

// small-op fusion (GGML_FUSE_SMALL bit 8): nodes[idx] = ADD(a, b), nodes[idx + 1] = RMS_NORM(add),
// nodes[idx + 2] = MUL(norm, w). One kernel writes the sum (the next residual reads it) and the normed
// output (plus its f16 twin), with the norm kernel's geometry: one dispatch and one barrier for three.
static int ggml_metal_op_add_rms_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * add  = ctx->node(idx);
    ggml_tensor * norm = ctx->node(idx + 1);
    ggml_tensor * wmul = ctx->node(idx + 2);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, add->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, add->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  wmul,        ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  wmul,        nb);

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = wmul->src[1];

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00/4,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01, (int32_t) w->ne[1], (int32_t) b->ne[1] },
        /*.nef2   =*/ { ne02, (int32_t) w->ne[2], (int32_t) b->ne[2] },
        /*.nef3   =*/ { ne03, (int32_t) w->ne[3], (int32_t) b->ne[3] },
        /*.nbf1   =*/ { nb01, w->nb[1], b->nb[1] },
        /*.nbf2   =*/ { nb02, w->nb[2], b->nb[2] },
        /*.nbf3   =*/ { nb03, w->nb[3], b->nb[3] },
    };

    const size_t twin_owed = ggml_metal_op_extra_f16_twin(wmul);
    // GGML_FUSE_SMALL_ADDNORM_NOTW=1 (diagnostic): the plain fused kernel, the twin written by a cast after it
    static const bool notw = getenv("GGML_FUSE_SMALL_ADDNORM_NOTW") != nullptr;
    const size_t twin = notw ? 0 : twin_owed;

    for (int i = 1; i < 3; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
            break;
        }
    }

    char kname[128];
    snprintf(kname, sizeof(kname), "kernel_add_rms_norm_mul%s_f32_4", twin ? "_tw" : "");
    auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
    }
    auto pipeline_plain = ggml_metal_library_get_pipeline_norm(lib, norm, 2);
    int nth = 32;
    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_plain)) {
        nth *= 2;
    }
    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_plain));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);
    GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) && "fused add+norm kernel cannot run the plain kernel's geometry");

    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(wmul);
    ggml_metal_buffer_id bid_twin = bid_dst;
    if (twin) {
        bid_twin.offs += ggml_nbytes(wmul);
    }

    if (ctx->debug_fusion > 1) {
        GGML_LOG_DEBUG("%s: fuse: ADD + RMS_NORM + MUL%s\n", __func__, twin ? " (+ f16 twin)" : "");
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),           2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),           3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,                               4);
    ggml_metal_encoder_set_buffer  (enc, bid_twin,                              5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),         6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    if (notw && twin_owed) {
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_buffer_id bid_tw = bid_dst;
        bid_tw.offs += ggml_nbytes(wmul);
        auto pipeline_cvt = ggml_metal_library_get_pipeline_cvt_f32_f16_cont(lib);
        ggml_metal_kargs_cvt_cont cargs = { /*.n =*/ ggml_nelements(wmul) };
        const int64_t nthr = ggml_nelements(wmul)/8;
        ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tw,  2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (nthr + 255)/256, 1, 1, 256, 1, 1);
    }

    return 3;
}

int ggml_metal_op_silu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_silu_back(lib, op);

    const int64_t ne = ggml_nelements(op);

    ggml_metal_kargs_silu_back args = {
        /*.ne =*/ ne,
    };

    int arg_idx{0};

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), arg_idx++);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne);
    const int64_t n = (ne + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.eps   =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_group_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t ngrp = ((const int32_t *) op->op_params)[0];

    float eps;
    memcpy(&eps, op->op_params + 1, sizeof(float));

    ggml_metal_kargs_group_norm args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ngrp =*/ ngrp,
        /*.eps  =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_group_norm(lib, op);

    int nth = 32; // SIMD width
    //while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
    //    nth *= 2;
    //}

    //nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    //nth = std::min(nth, ne00/4);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion;

    const int debug_fusion = ctx->debug_fusion;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01 },
        /*.nef2   =*/ { ne02 },
        /*.nef3   =*/ { ne03 },
        /*.nbf1   =*/ { nb01 },
        /*.nbf2   =*/ { nb02 },
        /*.nbf3   =*/ { nb03 },
    };

    ggml_op fops[8];

    int n_fuse = 1;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // d[0] = norm(a)
    // d[1] = mul(d[0], b)
    // d[2] = add(d[1], c)
    if (use_fusion) {
        fops[0] = op->op;
        fops[1] = GGML_OP_MUL;
        fops[2] = GGML_OP_ADD;

        for (n_fuse = 0; n_fuse <= 1; ++n_fuse) {
            if (!ctx->can_fuse(idx + n_fuse, fops + n_fuse, 2)) {
                break;
            }

            ggml_tensor * f0 = ctx->node(idx + n_fuse);
            ggml_tensor * f1 = ctx->node(idx + n_fuse + 1);

            if (f0 != f1->src[0]) {
                break;
            }

            if (f1->src[1]->ne[0] != op->ne[0]) {
                break;
            }

            if (!ggml_is_contiguous_rows(f1->src[1])) {
                break;
            }

            if (f1->type != GGML_TYPE_F32) {
                break;
            }

            //ctx->fuse_cnt[f1->op]++;

            bid_fuse[n_fuse] = ggml_metal_get_buffer_id(f1->src[1]);

            args.nef1[n_fuse + 1] = f1->src[1]->ne[1];
            args.nef2[n_fuse + 1] = f1->src[1]->ne[2];
            args.nef3[n_fuse + 1] = f1->src[1]->ne[3];

            args.nbf1[n_fuse + 1] = f1->src[1]->nb[1];
            args.nbf2[n_fuse + 1] = f1->src[1]->nb[2];
            args.nbf3[n_fuse + 1] = f1->src[1]->nb[3];
        }

        ++n_fuse;

        if (debug_fusion > 1 && n_fuse > 1) {
            if (n_fuse == 2) {
                GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
            }
            if (n_fuse == 3) {
                GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
            }
        }
    }

    // small-op fusion (GGML_FUSE_SMALL): the gated norm (bit 4) and the f16 twin of the output (bit 1)
    const ggml_tensor * gs_silu = nullptr; // the rewritten gate MUL (src1 = z, silu applied here)
    if (n_fuse == 2 && op->op == GGML_OP_RMS_NORM && idx + 2 < ctx->n_nodes()) {
        const ggml_tensor * gmul = ctx->node(idx + 2);
        if (gmul->op == GGML_OP_MUL && ggml_get_op_params_i32(gmul, 0) == GGML_METAL_FUSE_SMALL_GS_MARK && gmul->src[0] == ctx->node(idx + 1) &&
            ggml_are_same_shape(gmul, op) && ggml_is_contiguous(gmul) && ggml_is_contiguous(gmul->src[1])) {
            gs_silu = gmul;
        }
    }
    if (gs_silu) {
        n_fuse = 3;
        const ggml_tensor * z = gs_silu->src[1];
        bid_fuse[1] = ggml_metal_get_buffer_id(z);
        args.nef1[2] = z->ne[1]; args.nef2[2] = z->ne[2]; args.nef3[2] = z->ne[3];
        args.nbf1[2] = z->nb[1]; args.nbf2[2] = z->nb[2]; args.nbf3[2] = z->nb[3];
        if (debug_fusion > 1) {
            GGML_LOG_DEBUG("%s: fuse: RMS_NORM + MUL + MUL(SILU) (gated norm)\n", __func__);
        }
    }
    size_t twin = (n_fuse == 2 || gs_silu) && op->op == GGML_OP_RMS_NORM && ne00 % 4 == 0 && ggml_is_contiguous(ctx->node(idx + n_fuse - 1))
                ? ggml_metal_op_extra_f16_twin(ctx->node(idx + n_fuse - 1)) : 0;
    if (gs_silu || twin) {
        const ggml_tensor * ins[2]  = { op->src[0], gs_silu ? gs_silu->src[1] : nullptr };
        const ggml_tensor * outs[1] = { ctx->node(idx + n_fuse - 1) };
        if (!ggml_metal_fuse_small_alias_ok(gs_silu ? "gated norm" : "norm+twin", ins, 2, outs, 1)) {
            // unfused: the plain norm writes its output; the MULs run in the bin op (the twin by its
            // cast, the gated MUL by its silu + multiply)
            n_fuse  = 1;
            gs_silu = nullptr;
            twin    = 0;
        }
    }

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (gs_silu || twin) {
        char kname[128];
        snprintf(kname, sizeof(kname), "kernel_rms_norm_mul%s%s_f32_4", gs_silu ? "_gs" : "", twin ? "_tw" : "");
        auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
        }
        // the reduction geometry of the unfused kernel (its nth comes from its own pipeline)
        auto pipeline_plain = ggml_metal_library_get_pipeline_norm(lib, op, 2);
        int nth = 32;
        while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_plain)) {
            nth *= 2;
        }
        nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_plain));
        nth = std::min(nth, (args.ne00_t + 31)/32*32);
        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) && "fused norm kernel cannot run the plain kernel's geometry");

        ggml_metal_buffer_id bid_twin = bid_dst;
        if (twin) {
            bid_twin.offs += ggml_nbytes(ctx->node(idx + n_fuse - 1));
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
        ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
        ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);
        ggml_metal_encoder_set_buffer  (enc, bid_twin,    5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,     6);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        return n_fuse;
    }

    auto pipeline = ggml_metal_library_get_pipeline_norm(lib, op, n_fuse);

    int nth = 32; // SIMD width

    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_rope(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // make sure we have one or more position id(ne10) per token(ne02)
    GGML_ASSERT(ne10 % ne02 == 0);
    GGML_ASSERT(ne10 >= ne02);

    const int nth = std::min(1024, ne00);

    const int n_past     = ((const int32_t *) op->op_params)[0];
    const int n_dims     = ((const int32_t *) op->op_params)[1];
  //const int mode       = ((const int32_t *) op->op_params)[2];
    // skip 3, n_ctx, used in GLM RoPE, unimplemented in metal
    const int n_ctx_orig = ((const int32_t *) op->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) op->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) op->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) op->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) op->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) op->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) op->op_params + 10, sizeof(float));

    // mrope
    const int sect_0 = ((const int32_t *) op->op_params)[11];
    const int sect_1 = ((const int32_t *) op->op_params)[12];
    const int sect_2 = ((const int32_t *) op->op_params)[13];
    const int sect_3 = ((const int32_t *) op->op_params)[14];

    ggml_metal_kargs_rope args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.ne03        =*/ ne03,
        /*.nb00        =*/ nb00,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne0         =*/ ne0,
        /*.ne1         =*/ ne1,
        /*.ne2         =*/ ne2,
        /*.ne3         =*/ ne3,
        /*.nb0         =*/ nb0,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.n_past      =*/ n_past,
        /*.n_dims      =*/ n_dims,
        /*.n_ctx_orig  =*/ n_ctx_orig,
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /* sect_0      =*/ sect_0,
        /* sect_1      =*/ sect_1,
        /* sect_2      =*/ sect_2,
        /* sect_3      =*/ sect_3,
        /* src2        =*/ op->src[2] != nullptr,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_im2col(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];
    const int32_t p1 = ((const int32_t *)(op->op_params))[3];
    const int32_t d0 = ((const int32_t *)(op->op_params))[4];
    const int32_t d1 = ((const int32_t *)(op->op_params))[5];

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;

    const int32_t N  = op->src[1]->ne[is_2D ? 3 : 2];
    const int32_t IC = op->src[1]->ne[is_2D ? 2 : 1];
    const int32_t IH = is_2D ? op->src[1]->ne[1] : 1;
    const int32_t IW =         op->src[1]->ne[0];

    const int32_t KH = is_2D ? op->src[0]->ne[1] : 1;
    const int32_t KW =         op->src[0]->ne[0];

    const int32_t OH = is_2D ? op->ne[2] : 1;
    const int32_t OW =         op->ne[1];

    const int32_t CHW = IC * KH * KW;

    const uint64_t ofs0 = op->src[1]->nb[is_2D ? 3 : 2] / 4;
    const uint64_t ofs1 = op->src[1]->nb[is_2D ? 2 : 1] / 4;

    ggml_metal_kargs_im2col args = {
        /*.ofs0 =*/ ofs0,
        /*.ofs1 =*/ ofs1,
        /*.IW   =*/ IW,
        /*.IH   =*/ IH,
        /*.CHW  =*/ CHW,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.N    =*/ N,
        /*.KH   =*/ KH,
        /*.KW   =*/ KW,
        /*.KHW  =*/ KH * KW,
    };

    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);

    if (KH*KW <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        const uint64_t ntptg0 = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)/(KH*KW), N);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, IC, OH, OW, ntptg0, KH, KW);
    } else {
        const uint64_t n_threads = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), N);
        const int64_t  quotient  = N / n_threads + (N % n_threads > 0 ? 1 : 0);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, quotient * CHW, OH, OW, n_threads, 1, 1);
    }

    return 1;
}

int ggml_metal_op_conv_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.IC   =*/ ne02,
        /*.OC   =*/ ne03,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d(lib, op);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const uint64_t n_out = ggml_nelements(op);

    uint64_t tg = (n_out + nth - 1)/nth;
    tg = std::max<uint64_t>(tg, 1);
    tg = std::min<uint64_t>(tg, (uint64_t) std::numeric_limits<int>::max());

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d_dw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d_dw args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.C    =*/ ne12,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne13,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const bool use_tiled = (nb12 < nb10);

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d_dw(lib, op, use_tiled);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const int32_t OW = ne0;
    const int32_t OH = ne1;
    const int32_t C  = ne12;
    const int32_t N  = ne13;

    const int tg_x = use_tiled ? (C + nth - 1) / nth : (OW + nth - 1) / nth;
    const int tg_y = OH;
    const int tg_z = use_tiled ? OW * N : C * N;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg_x, tg_y, tg_z, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 1. Extract standard dimensions and byte strides
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // 2. Extract hyperparams from op_params
    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t s2 = ((const int32_t *)(op->op_params))[2];
    const int32_t p0 = ((const int32_t *)(op->op_params))[3];
    const int32_t p1 = ((const int32_t *)(op->op_params))[4];
    const int32_t p2 = ((const int32_t *)(op->op_params))[5];
    const int32_t d0 = ((const int32_t *)(op->op_params))[6];
    const int32_t d1 = ((const int32_t *)(op->op_params))[7];
    const int32_t d2 = ((const int32_t *)(op->op_params))[8];
    const int32_t IC = ((const int32_t *)(op->op_params))[9];
    const int32_t N  = ((const int32_t *)(op->op_params))[10];
    const int32_t OC = ((const int32_t *)(op->op_params))[11];

    // 3. Build the parameter struct using the macro-generated variables
    ggml_metal_kargs_conv_3d args = {
        /*.IW =*/ (int32_t)op->src[1]->ne[0],
        /*.IH =*/ (int32_t)op->src[1]->ne[1],
        /*.ID =*/ (int32_t)op->src[1]->ne[2],
        /*.OW =*/ (int32_t)op->ne[0],
        /*.OH =*/ (int32_t)op->ne[1],
        /*.OD =*/ (int32_t)op->ne[2],
        /*.KW =*/ (int32_t)op->src[0]->ne[0],
        /*.KH =*/ (int32_t)op->src[0]->ne[1],
        /*.KD =*/ (int32_t)op->src[0]->ne[2],
        s0, s1, s2,
        p0, p1, p2,
        d0, d1, d2,
        IC, N, OC,
        nb00, nb01, nb02, nb03, // Weight strides
        nb10, nb11, nb12, nb13, // Input strides
        nb0,  nb1,  nb2,  nb3   // Output strides
    };

    // 4. Fetch the JIT pipeline
    auto pipeline = ggml_metal_library_get_pipeline_conv_3d(lib, op);

    // 5. Grid mapping
    int nth0 = 32; // Standard SIMD width for Apple Silicon
    int nth1 = 1;
    int nth2 = 1;

    int64_t spatial_volume = args.OW * args.OH * args.OD;

    int ntg0 = (spatial_volume + nth0 - 1) / nth0;
    int ntg1 = args.OC;
    int ntg2 = args.N;

    // 6. Bind and Dispatch via the ggml C wrapper
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ntg1, ntg2, nth0, nth1, nth2);

    return 1;
}

int ggml_metal_op_conv_transpose_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[1];
    const int32_t IL = op->src[1]->ne[0];

    const int32_t K  = op->src[0]->ne[0];

    const int32_t OL = op->ne[0];
    const int32_t OC = op->ne[1];

    ggml_metal_kargs_conv_transpose_1d args = {
        /*.IC  =*/ IC,
        /*.IL  =*/ IL,
        /*.K   =*/ K,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_1d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, OL, OC, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_col2im_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t OC = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];

    const int32_t K_OC  = (int32_t) op->src[0]->ne[0];
    const int32_t T_in  = (int32_t) op->src[0]->ne[1];
    const int32_t K     = K_OC / OC;
    const int32_t T_out = (int32_t) op->ne[0];

    ggml_metal_kargs_col2im_1d args = {
        /*.T_in  =*/ T_in,
        /*.T_out =*/ T_out,
        /*.OC    =*/ OC,
        /*.K     =*/ K,
        /*.K_OC  =*/ K_OC,
        /*.s0    =*/ s0,
        /*.p0    =*/ p0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_col2im_1d(lib, op);

    const int total = T_out * OC;
    const int nth   = 256;
    const int ntg   = (total + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// Dispatch the fused snake kernel from the matched mul -> sin -> sqr -> mul -> add chain.
// idx points at the leading mul. The caller has validated the chain.
int ggml_metal_op_snake_fused(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mul0 = ctx->node(idx + 0);
    const ggml_tensor * sqr  = ctx->node(idx + 2);
    const ggml_tensor * mul1 = ctx->node(idx + 3);
    ggml_tensor *       add  = ctx->node(idx + 4);

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    const int T     = (int) x->ne[0];
    const int C     = (int) x->ne[1];
    const int total = T * C;

    // the encode loop pre-checked the leading mul only, check the rest of the chain
    for (int i = 1; i < 5; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);

            break;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, x->type);

    ggml_metal_kargs_snake args = {
        /*.T =*/ T,
        /*.C =*/ C,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inv_b), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),   4);

    const int nth = 256;
    const int ntg = (total + nth - 1) / nth;
    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 5;
}

int ggml_metal_op_conv_transpose_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[2];
    const int32_t IH = op->src[1]->ne[1];
    const int32_t IW = op->src[1]->ne[0];

    const int32_t KH = op->src[0]->ne[1];
    const int32_t KW = op->src[0]->ne[0];

    const int32_t OW = op->ne[0];
    const int32_t OH = op->ne[1];
    const int32_t OC = op->ne[2];

    ggml_metal_kargs_conv_transpose_2d args = {
        /*.IC  =*/ IC,
        /*.IH  =*/ IH,
        /*.IW  =*/ IW,
        /*.KH  =*/ KH,
        /*.KW  =*/ KW,
        /*.OC  =*/ OC,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_2d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // Metal requires buffer size to be multiple of 16 bytes
    const size_t smem = GGML_PAD(KW * KH * sizeof(float), 16);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC, KW, KH, 1);

    return 1;
}

int ggml_metal_op_upscale(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float sf0 = (float)ne0/op->src[0]->ne[0];
    float sf1 = (float)ne1/op->src[0]->ne[1];
    float sf2 = (float)ne2/op->src[0]->ne[2];
    float sf3 = (float)ne3/op->src[0]->ne[3];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);

    float poffs = 0.5f;

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        poffs = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    ggml_metal_kargs_upscale args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.sf0   =*/ sf0,
        /*.sf1   =*/ sf1,
        /*.sf2   =*/ sf2,
        /*.sf3   =*/ sf3,
        /*.poffs =*/ poffs,
    };

    auto pipeline = ggml_metal_library_get_pipeline_upscale(lib, op);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_roll(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t s2 = ggml_get_op_params_i32(op, 2);
    const int32_t s3 = ggml_get_op_params_i32(op, 3);

    ggml_metal_kargs_roll args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.s2   =*/ s2,
        /*.s3   =*/ s3
    };

    auto pipeline = ggml_metal_library_get_pipeline_roll(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_turbo_wht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t direction = ggml_get_op_params_i32(op, 0);

    const int64_t n_elements = ggml_nelements(op->src[0]);
    const int64_t n_groups   = n_elements/128;

    auto pipeline = ggml_metal_library_get_pipeline_turbo_wht(lib, op);

    ggml_metal_kargs_turbo_wht args = {
        /*.n_elements =*/ n_elements,
        /*.direction  =*/ direction,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = 256;
    const int ntg = (n_groups + nth - 1)/nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    const int nth_max = MIN(64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth = MIN(args.ne0, nth_max);
    const int nk0 = (args.ne0 + 1024 - 1)/1024; // note: 1024 is hardcoded in the kernel!

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_reflect_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad_reflect_1d args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.p0 =*/ ((const int32_t *)(op->op_params))[0],
        /*.p1 =*/ ((const int32_t *)(op->op_params))[1]
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_reflect_1d(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_arange(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float start;
    float step;

    memcpy(&start, ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&step,  ((const int32_t *) op->op_params) + 2, sizeof(float));

    ggml_metal_kargs_arange args = {
        /*.ne0   =*/ ne0,
        /*.start =*/ start,
        /*.step  =*/ step
    };

    const int nth = std::min(1024, ne0);

    auto pipeline = ggml_metal_library_get_pipeline_arange(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int dim        = op->op_params[0];
    const int max_period = op->op_params[1];

    ggml_metal_kargs_timestep_embedding args = {
        /*.nb1 =*/ nb1,
        /*.dim =*/ dim,
        /*.max_period =*/ max_period,
    };

    auto pipeline = ggml_metal_library_get_pipeline_timestep_embedding(lib, op);

    const int nth = std::max(1, std::min(1024, dim/2));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne00, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_argmax args = {
        /*.ne00 = */ ne00,
        /*.nb01 = */ nb01,
    };

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    const int64_t nrows = ggml_nrows(op->src[0]);

    int nth = 32; // SIMD width
    while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
        nth *= 2;
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_argsort(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_argsort(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const int npr = (ne00 + nth - 1)/nth;

    // Metal kernels require the buffer size to be multiple of 16 bytes
    // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443142-setthreadgroupmemorylength
    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ nth,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_argsort_merge(lib, op);

    int len = nth;

    while (len < ne00) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ ne00,
            /*.len   =*/ len,
        };

        // merges per row
        const int nm = (ne00 + 2*len - 1) / (2*len);

        const int nth = std::min(512, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

// fork: streaming top-k (GGML_TOPK_STREAM=1): strip scan with per-thread register lists + one merge
// dispatch, in place of the block-bitonic + 8-deep serialized merge ladder. Exact; order = value
// desc, index asc on ties. GGML_TOPK_NB = strips per row (default 32, max 256).
static int ggml_metal_op_top_k_stream_kmax(const ggml_tensor * op) {
    static const int mode = getenv("GGML_TOPK_STREAM") ? atoi(getenv("GGML_TOPK_STREAM")) : 0;
    if (mode == 0 || op->src[0]->type != GGML_TYPE_F32) {
        return 0;
    }
    const int top_k = op->ne[0];
    if (top_k <= 16) return 16;
    if (top_k <= 32) return 32;
    return 0;
}

static int ggml_metal_op_top_k_stream(ggml_metal_op_t ctx, int idx, int kmax) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    static const int nb_env = getenv("GGML_TOPK_NB") ? atoi(getenv("GGML_TOPK_NB")) : 32;

    const int top_k = ne0;
    const int nrows = ne01*ne02*ne03;

    // strips per row: the tmp lists (nblk*kmax per row) must fit the op's scratch (nelements(src0) i32 + f32)
    int nblk = std::max(1, std::min(std::min(nb_env, 256), ne00/(2*kmax))); // i32 + f32 lists must fit 2x nelements(src0) i32 minus the output
    if (nblk < 2) {
        nblk = 1;
    }
    const int nstrip = (ne00 + nblk - 1)/nblk;

    ggml_metal_kargs_top_k_stream args = {
        /*.ne00   =*/ ne00,
        /*.ne01   =*/ ne01,
        /*.ne02   =*/ ne02,
        /*.ne03   =*/ ne03,
        /*.nb01   =*/ nb01,
        /*.nb02   =*/ nb02,
        /*.nb03   =*/ nb03,
        /*.top_k  =*/ top_k,
        /*.nblk   =*/ nblk,
        /*.nstrip =*/ nstrip,
    };

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp_i = bid_dst;
    bid_tmp_i.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);
    ggml_metal_buffer_id bid_tmp_v = bid_tmp_i;
    bid_tmp_v.offs += sizeof(int32_t)*(size_t) nrows*nblk*kmax;
    GGML_ASSERT(nblk == 1 || (size_t) 2*nrows*nblk*kmax <= (size_t) ggml_nelements(op->src[0]));

    const size_t smem = 8*kmax*(sizeof(float) + sizeof(int32_t));

    {
        auto pipeline = ggml_metal_library_get_pipeline_top_k_stream(lib, op, kmax, false);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0,  1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp_i, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp_v, 4);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, nblk*ne01, ne02, ne03, 256, 1, 1);
    }

    if (nblk > 1) {
        ggml_metal_op_concurrency_reset(ctx);

        auto pipeline = ggml_metal_library_get_pipeline_top_k_stream(lib, op, kmax, true);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp_i, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp_v, 3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, 256, 1, 1);
    }

    return 1;
}

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
    if (const int kmax = ggml_metal_op_top_k_stream_kmax(ctx->node(idx))) {
        return ggml_metal_op_top_k_stream(ctx, idx, kmax);
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    // blocks per row
    const int npr = (ne00 + nth - 1)/nth;

    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    const int top_k = ne0;

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ std::min(nth, top_k), // for each block, keep just the top_k indices
    };

    if (npr > 1) {
        args.ne0 = (npr - 1)*args.top_k + std::min(ne00 - (npr - 1)*nth, args.top_k);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_merge(lib, op);

    int len = args.top_k;

    while (len < args.ne0) {
        ggml_metal_op_concurrency_reset(ctx);

        // merges per row
        const int nm = (args.ne0 + 2*len - 1) / (2*len);

        const int nth = std::min(512, std::min(len, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge)));

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ args.ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ nm == 1 ? top_k : args.ne0, // the final merge outputs top_k elements
            /*.len   =*/ len,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

int ggml_metal_op_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_tri args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tri(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, ne00);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_adamw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_adamw(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_adamw args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_sgd(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_sgd(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_sgd args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);

    {
        ggml_metal_kargs_memset args = { /*.val =*/ 0 };

        auto pipeline = ggml_metal_library_get_pipeline_memset(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_count_equal args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };

        auto pipeline = ggml_metal_library_get_pipeline_count_equal(lib, op);

        const size_t smem = pipeline.smem;

        const int nth = 32*pipeline.nsg;

        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}
