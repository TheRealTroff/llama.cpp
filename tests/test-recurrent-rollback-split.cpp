// A seq with a pending rollback in a batch with a second, shorter seq: the equal split gives it a
// short ubatch and then another one. Its recurrent state and logits must match the same seqs decoded
// one at a time, and a context that never held the rolled back tokens.
// The logits of the test models barely depend on the history, the recurrent state does.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct part {
    llama_seq_id             seq;
    llama_pos                pos0;
    std::vector<llama_token> tokens;
};

static llama_context * make_ctx(const common_params & params, llama_model * model) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx      = 1024;
    cparams.n_seq_max  = 2;
    cparams.kv_unified = false;
    cparams.n_rs_seq   = 7;
    cparams.n_batch    = 2048;
    cparams.n_ubatch   = 512;
    return llama_init_from_model(model, cparams);
}

// decode the parts in one batch, return the logits of the last token of each part
static bool decode_parts(llama_context * ctx, const std::vector<part> & parts, int n_vocab, std::vector<std::vector<float>> & out) {
    size_t n = 0;
    for (const auto & p : parts) {
        n += p.tokens.size();
    }

    llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
    std::vector<int32_t> i_last;
    for (const auto & p : parts) {
        for (size_t i = 0; i < p.tokens.size(); ++i) {
            common_batch_add(batch, p.tokens[i], p.pos0 + (llama_pos) i, { p.seq }, i + 1 == p.tokens.size());
        }
        i_last.push_back(batch.n_tokens - 1);
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    if (!ok) {
        return false;
    }

    out.clear();
    for (const int32_t i : i_last) {
        const float * logits = llama_get_logits_ith(ctx, i);
        if (logits == nullptr) {
            return false;
        }
        out.emplace_back(logits, logits + n_vocab);
    }
    return true;
}

// the recurrent state of a seq
static std::vector<uint8_t> get_rs_state(llama_context * ctx, llama_seq_id seq) {
    constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx, seq, flags));
    data.resize(llama_state_seq_get_data_ext(ctx, data.data(), data.size(), seq, flags));
    return data;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

// largest difference between two saved states, relative to the largest value that differs
// (the words that differ are f32 state data, the metadata is equal)
static float rs_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    float d = 0.0f;
    float v = 0.0f;
    for (size_t i = 0; i + sizeof(float) <= a.size(); i += sizeof(float)) {
        float fa, fb;
        memcpy(&fa, &a[i], sizeof(float));
        memcpy(&fb, &b[i], sizeof(float));
        if (memcmp(&fa, &fb, sizeof(float)) != 0) {
            d = std::max(d, std::fabs(fa - fb));
            v = std::max(v, std::max(std::fabs(fa), std::fabs(fb)));
        }
    }
    return v > 0.0f ? d / v : 0.0f;
}

// n_roll tokens of seq 1 rolled back, then seq 0 x n_other and seq 1 x n_next in one batch
static bool run_case(const common_params & params, llama_model * model, int n_other, int n_roll) {
    constexpr int   n_pre  = 8;
    constexpr int   n_next = 24;
    constexpr float eps    = 1e-3f;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto tok = [&](int i) { return (llama_token) (3 + (i * 7919) % (n_vocab - 3)); };

    part pre = { 1, 0, {} };
    part s1  = { 1, n_pre - n_roll, {} };
    part s0  = { 0, 0, {} };
    for (int i = 0; i < n_pre; ++i) {
        pre.tokens.push_back(tok(i));
    }
    for (int i = 0; i < n_next; ++i) {
        s1.tokens.push_back(tok(100 + i));
    }
    for (int i = 0; i < n_other; ++i) {
        s0.tokens.push_back(tok(500 + i));
    }

    // the same history with no rollback, and with one token before the rollback point changed
    part ref = { 1, 0, {} };
    ref.tokens.assign(pre.tokens.begin(), pre.tokens.begin() + (n_pre - n_roll));
    ref.tokens.insert(ref.tokens.end(), s1.tokens.begin(), s1.tokens.end());
    part bad = ref;
    bad.tokens[n_pre - n_roll - 1] = tok(900);

    llama_context * ctx_mix = make_ctx(params, model);
    llama_context * ctx_one = make_ctx(params, model);
    llama_context * ctx_ref = make_ctx(params, model);
    llama_context * ctx_bad = make_ctx(params, model);

    bool ok = ctx_mix && ctx_one && ctx_ref && ctx_bad;

    std::vector<std::vector<float>> l_tmp, l_mix, l_one1, l_one0, l_ref;
    for (llama_context * ctx : { ctx_mix, ctx_one }) {
        ok = ok && decode_parts(ctx, { pre }, n_vocab, l_tmp);
        if (n_roll > 0) {
            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx), 1, n_pre - n_roll, -1);
        }
    }
    ok = ok && decode_parts(ctx_ref, { ref }, n_vocab, l_ref);
    ok = ok && decode_parts(ctx_bad, { bad }, n_vocab, l_tmp);
    ok = ok && decode_parts(ctx_one, { s1 }, n_vocab, l_one1);
    ok = ok && decode_parts(ctx_one, { s0 }, n_vocab, l_one0);
    ok = ok && decode_parts(ctx_mix, { s0, s1 }, n_vocab, l_mix);

    if (!ok) {
        fprintf(stderr, "%s : n_other = %d, n_roll = %d: decode or rollback failed\n", __func__, n_other, n_roll);
    } else {
        const auto rs_mix = get_rs_state(ctx_mix, 1);
        const auto rs_ref = get_rs_state(ctx_ref, 1);

        // the test models have very small logits: compare relative to their range
        const float scale  = max_diff(l_ref[0], std::vector<float>(n_vocab, 0.0f));
        const float d_one0 = max_diff(l_mix[0], l_one0[0]);
        const float d_one1 = max_diff(l_mix[1], l_one1[0]);
        const float d_ref  = max_diff(l_mix[1], l_ref[0]);
        const float r_one  = rs_diff(rs_mix, get_rs_state(ctx_one, 1));
        const float r_ref  = rs_diff(rs_mix, rs_ref);
        // the state comparison must be able to see one changed token in the history
        const float r_bad  = rs_diff(rs_ref, get_rs_state(ctx_bad, 1));

        ok = d_one0 <= eps*scale && d_one1 <= eps*scale && d_ref <= eps*scale && r_one <= 10*eps && r_ref <= 10*eps && r_bad > 100*eps;
        fprintf(stderr, "%s : n_other = %d, n_roll = %d: state diff vs one at a time %g, vs no rollback %g (one changed token: %g), logit diff %g / %g / %g of %g - %s\n",
                __func__, n_other, n_roll, (double) r_one, (double) r_ref, (double) r_bad,
                (double) d_one0, (double) d_one1, (double) d_ref, (double) scale, ok ? "ok" : "MISMATCH");
    }

    llama_free(ctx_mix);
    llama_free(ctx_one);
    llama_free(ctx_ref);
    llama_free(ctx_bad);
    return ok;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // also cover the recompute-on-rollback scheme of the delta-net models
    setenv("LLAMA_GDN_REPLAY", "1", 0);

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    ggml_backend_load_all();

    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    if (model == nullptr) {
        fprintf(stderr, "%s : failed to init model\n", __func__);
        return 1;
    }

    if (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
        fprintf(stderr, "%s : skipping for non-recurrent model\n", __func__);
        return 0;
    }

    // { tokens of the other seq, rolled back tokens }
    static const int cases[][2] = { { 4, 5 }, { 5, 5 }, { 1, 1 }, { 8, 5 }, { 2, 3 }, { 4, 7 }, { 1, 0 }, { 30, 6 } };

    bool ok = true;
    for (const auto & c : cases) {
        ok = run_case(params, model, c[0], c[1]) && ok;
    }

    fprintf(stderr, "%s : %s\n", __func__, ok ? "all cases match" : "FAILED");
    return ok ? 0 : 1;
}
