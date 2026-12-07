// perf/rs-arms.cpp - the last logits of seq 1 after one 27-token history, reached by different batch shapes
// (one batch, split, with a second seq in the ubatch, with a rollback pending, with seq 1's cell displaced).
// Every arm should land within kernel-route noise of arm A (max logit diff ~0.1, KL ~1e-4 on the ud pick);
// arm X (one wrong token in the history) shows what a wrong recurrent state looks like (KL ~1e-1).
// One context alive at a time: four contexts of the 27B model run the GPU out of memory.
//
//   B=/Users/troff/play/llama.cpp-prod
//   clang++ -std=c++17 -O1 -I$B/include -I$B/common -I$B/ggml/include -I$B/vendor perf/rs-arms.cpp \
//       -L$B/build/bin -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,$B/build/bin -o /tmp/rs-arms
//   (source perf/pick.sh under bash; pick_env ud turbo4; pick_args ud turbo4)
//   env "${PICK_ENV[@]}" T0=5 R=5 ARMS=C,C2,G /tmp/rs-arms -m "$PICK_MODEL" -ngl 99 -fa on -ctk turbo4 -ctv turbo4
//
// Env: T0 = tokens of seq 0 in the mixed batch (4), R = tokens rolled back on seq 1 (5), ARMS = arm tags to run
// besides A (default all). 2026-12-07: arm C (rollback pending on a displaced cell, 2 seqs) was off by KL 1e-2
// with LLAMA_GDN_REPLAY=1 + GGML_GDN_FUSE_WB=1 until the state view was limited to rows of the seq's own cell.
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

struct part { llama_seq_id seq; llama_pos pos0; std::vector<llama_token> tokens; };

static int env_int(const char * n, int d) { const char * v = getenv(n); return v ? atoi(v) : d; }

static bool decode_parts(llama_context * ctx, const std::vector<part> & parts, int n_vocab, std::vector<float> * out_last) {
    size_t n = 0;
    for (const auto & p : parts) n += p.tokens.size();
    llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
    for (const auto & p : parts) {
        for (size_t i = 0; i < p.tokens.size(); ++i) {
            common_batch_add(batch, p.tokens[i], p.pos0 + (llama_pos) i, { p.seq }, i + 1 == p.tokens.size());
        }
    }
    const int32_t i_last = batch.n_tokens - 1;
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) { fprintf(stderr, "arms: llama_decode rc=%d\n", rc); return false; }
    if (out_last) {
        const float * l = llama_get_logits_ith(ctx, i_last);
        if (!l) return false;
        out_last->assign(l, l + n_vocab);
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    llama_model * model = init->model();
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int T0 = env_int("T0", 4), R = env_int("R", 5);
    const int N_KEEP = 3, N1 = 24;

    auto make_ctx = [&]() {
        auto cparams = common_context_params_to_llama(params);
        cparams.n_ctx = 1024; cparams.n_seq_max = 2; cparams.kv_unified = false; cparams.n_rs_seq = 7;
        cparams.n_batch = 2048; cparams.n_ubatch = 512;
        return llama_init_from_model(model, cparams);
    };

    llama_context * ctx0 = make_ctx();
    const std::vector<llama_token> main_t = common_tokenize(ctx0,
        "The harbour was quiet that morning. Fishing boats rocked gently against the pier while gulls circled overhead, "
        "and the old lighthouse keeper walked slowly down the stone steps carrying a lantern he no longer needed.", true);
    const std::vector<llama_token> other_t = common_tokenize(ctx0,
        "In computer science, a hash table is a data structure that implements an associative array, mapping keys to values "
        "with a hash function that computes an index into an array of buckets.", true);
    llama_free(ctx0);
    if ((int) main_t.size() < N_KEEP + N1 || (int) other_t.size() < 20) { fprintf(stderr, "arms: text too short\n"); return 1; }

    auto sub = [](const std::vector<llama_token> & t, int a, int n) { return std::vector<llama_token>(t.begin() + a, t.begin() + a + n); };
    const part keep  = { 1, 0, sub(main_t, 0, N_KEEP) };
    const part rest  = { 1, N_KEEP, sub(main_t, N_KEEP, N1) };
    const part full  = { 1, 0, sub(main_t, 0, N_KEEP + N1) };
    const part junk  = { 1, N_KEEP, sub(other_t, 10, R) };              // the tokens to roll back
    const part s0    = { 0, 0, sub(other_t, 0, T0) };
    const part restA = { 1, N_KEEP, sub(main_t, N_KEEP, T0) };          // the first T0 tokens of rest
    const part restB = { 1, N_KEEP + T0, sub(main_t, N_KEEP + T0, N1 - T0) };

    auto rollback = [&](llama_context * ctx) {
        if (R == 0) return true;
        std::vector<part> v = { keep, junk };
        // keep + junk in one batch, as a verify batch would hold them
        part both = keep; both.tokens.insert(both.tokens.end(), junk.tokens.begin(), junk.tokens.end());
        if (!decode_parts(ctx, { both }, n_vocab, nullptr)) return false;
        return llama_memory_seq_rm(llama_get_memory(ctx), 1, N_KEEP, -1);
    };

    struct arm { const char * name; std::function<bool(llama_context *, std::vector<float> &)> run; };
    const std::vector<arm> arms = {
        { "A  ref: 27 tokens, one batch",                 [&](llama_context * c, std::vector<float> & l) { return decode_parts(c, { full }, n_vocab, &l); } },
        { "A2 ref again",                                 [&](llama_context * c, std::vector<float> & l) { return decode_parts(c, { full }, n_vocab, &l); } },
        { "B  3, then 24 alone",                          [&](llama_context * c, std::vector<float> & l) { return decode_parts(c, { keep }, n_vocab, nullptr) && decode_parts(c, { rest }, n_vocab, &l); } },
        { "E  3, then T0 alone, then the rest alone",     [&](llama_context * c, std::vector<float> & l) { return decode_parts(c, { keep }, n_vocab, nullptr) && decode_parts(c, { restA }, n_vocab, nullptr) && decode_parts(c, { restB }, n_vocab, &l); } },
        { "D  3, then {seq0 x T0, seq1 x 24}",            [&](llama_context * c, std::vector<float> & l) { return decode_parts(c, { keep }, n_vocab, nullptr) && decode_parts(c, { s0, rest }, n_vocab, &l); } },
        { "G  rollback, then 24 alone",                   [&](llama_context * c, std::vector<float> & l) { return rollback(c) && decode_parts(c, { rest }, n_vocab, &l); } },
        { "F  rollback, then T0 alone, then rest alone",  [&](llama_context * c, std::vector<float> & l) { return rollback(c) && decode_parts(c, { restA }, n_vocab, nullptr) && decode_parts(c, { restB }, n_vocab, &l); } },
        { "C  rollback, then {seq0 x T0, seq1 x 24}",     [&](llama_context * c, std::vector<float> & l) { return rollback(c) && decode_parts(c, { s0, rest }, n_vocab, &l); } },
        // seq 0 is used first, so the two cells are already in seq order when seq 1 arrives (no cell swap)
        { "C2 seq0 first; rollback seq1; {seq0 x T0, seq1 x 24}", [&](llama_context * c, std::vector<float> & l) {
            part p0 = { 0, 0, sub(other_t, 0, 6) }; part n0 = { 0, 6, sub(other_t, 6, T0) };
            return decode_parts(c, { p0 }, n_vocab, nullptr) && rollback(c) && decode_parts(c, { n0, rest }, n_vocab, &l); } },
        { "D2 seq0 first; 3; {seq0 x T0, seq1 x 24}", [&](llama_context * c, std::vector<float> & l) {
            part p0 = { 0, 0, sub(other_t, 0, 6) }; part n0 = { 0, 6, sub(other_t, 6, T0) };
            return decode_parts(c, { p0 }, n_vocab, nullptr) && decode_parts(c, { keep }, n_vocab, nullptr) && decode_parts(c, { n0, rest }, n_vocab, &l); } },
        // both seqs with a rollback pending, as two speculating slots
        { "C5 seq0 first; both rolled back; {seq0 x T0, seq1 x 24}", [&](llama_context * c, std::vector<float> & l) {
            part p0 = { 0, 0, sub(other_t, 0, 8) }; part n0 = { 0, 3, sub(other_t, 12, T0) };
            return decode_parts(c, { p0 }, n_vocab, nullptr) && llama_memory_seq_rm(llama_get_memory(c), 0, 3, -1) && rollback(c) && decode_parts(c, { n0, rest }, n_vocab, &l); } },
        // seq 1 used first and rolled back, then seq 0 alone (takes its cell), then seq 1 alone
        { "H  rollback seq1; seq0 x T0 alone; seq1 x 24 alone", [&](llama_context * c, std::vector<float> & l) {
            return rollback(c) && decode_parts(c, { s0 }, n_vocab, nullptr) && decode_parts(c, { rest }, n_vocab, &l); } },
        { "X  wrong: junk kept in the history",           [&](llama_context * c, std::vector<float> & l) { part bad = keep; bad.tokens.push_back(junk.tokens.empty() ? other_t[10] : junk.tokens[0]); part r2 = rest; r2.pos0 += 1; return decode_parts(c, { bad }, n_vocab, nullptr) && decode_parts(c, { r2 }, n_vocab, &l); } },
    };

    std::vector<std::vector<float>> L(arms.size());
    const std::string only = getenv("ARMS") ? std::string(",") + getenv("ARMS") + "," : "";
    for (size_t a = 0; a < arms.size(); ++a) {
        const std::string name = arms[a].name;
        if (a > 0 && !only.empty() && only.find("," + name.substr(0, name.find(' ')) + ",") == std::string::npos) continue;
        llama_context * ctx = make_ctx();
        if (!ctx || !arms[a].run(ctx, L[a])) { fprintf(stderr, "arms: arm %s FAILED\n", arms[a].name); L[a].clear(); }
        if (ctx) llama_free(ctx);
    }

    fprintf(stderr, "arms: T0=%d R=%d; vs arm A: max |dlogit|, top-1 token, KL(A||arm)\n", T0, R);
    auto softmax = [&](const std::vector<float> & l) { std::vector<double> p(l.size()); double m = *std::max_element(l.begin(), l.end()), s = 0; for (size_t i = 0; i < l.size(); ++i) { p[i] = std::exp((double) l[i] - m); s += p[i]; } for (auto & x : p) x /= s; return p; };
    const auto pA = softmax(L[0]);
    for (size_t a = 0; a < arms.size(); ++a) {
        if (L[a].empty()) continue;
        double d = 0; for (int i = 0; i < n_vocab; ++i) d = std::max(d, (double) std::fabs(L[a][i] - L[0][i]));
        const int top = (int) (std::max_element(L[a].begin(), L[a].end()) - L[a].begin());
        const auto p = softmax(L[a]); double kl = 0; for (int i = 0; i < n_vocab; ++i) if (pA[i] > 0 && p[i] > 0) kl += pA[i] * std::log(pA[i] / p[i]);
        fprintf(stderr, "arms: %-58s dmax %8.5f  top1 %6d (%7.3f)  KL %.3e\n", arms[a].name, d, top, (double) L[a][top], kl);
    }
    return 0;
}
