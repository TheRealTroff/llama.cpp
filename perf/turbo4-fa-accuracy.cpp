// Compare the real Metal attention route with FP64 attention on identical Turbo4 bytes.
// This measures arithmetic accuracy, not fidelity to unquantized model weights or KV.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-quants.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int argi(char ** argv, int argc, int i, int fallback) {
    return argc > i ? std::stoi(argv[i]) : fallback;
}

struct errors {
    double sq = 0, ref_sq = 0, max_abs = 0;
    size_t n = 0;
    void add(double got, double ref) {
        if (!std::isfinite(got) || !std::isfinite(ref)) {
            throw std::runtime_error("non-finite output");
        }
        const double e = got - ref;
        sq += e*e;
        ref_sq += ref*ref;
        max_abs = std::max(max_abs, std::abs(e));
        ++n;
    }
    double relative() const { return std::sqrt(sq/std::max(ref_sq, 1e-300)); }
};

struct fixture {
    int d, nk, nq, nh, gqa;
    float scale;
    std::vector<float> q;
    std::vector<block_turbo4_0> k, v;
    std::vector<ggml_fp16_t> mask;
};

static int run_case(ggml_backend_t backend, int argc, char ** argv, const fixture * captured = nullptr) {
    // dim, cache length, query width, seed, regime, half-exact Q, KV heads, GQA ratio
    const int d = captured ? captured->d : argi(argv, argc, 1, 256), nk = captured ? captured->nk : argi(argv, argc, 2, 512);
    const int nq = captured ? captured->nq : argi(argv, argc, 3, 4), seed = captured ? 0 : argi(argv, argc, 4, 1);
    const std::string regime = captured ? "captured" : argc > 5 ? argv[5] : "normal";
    const bool half_q = captured ? false : argi(argv, argc, 6, 1);
    const int nh = captured ? captured->nh : argi(argv, argc, 7, 1), gqa = captured ? captured->gqa : argi(argv, argc, 8, d == 256 ? 6 : 4);
    if ((d != 128 && d != 256) || nk < nq || nq < 1 || nh < 1 || gqa < 1) {
        throw std::runtime_error("invalid shape");
    }
    float qs = 1, ks = 1, vs = 1;
    if      (regime == "peaky")  { qs = 4; }
    else if (regime == "smallk") { ks = 0.001f; qs = 1000; }
    else if (regime == "smallv") { vs = 0.0001f; }
    else if (regime == "largev") { vs = 1000; }
    else if (regime != "normal" && regime != "spread" && regime != "captured") { throw std::runtime_error("unknown regime"); }

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(16, false), nullptr, true}));
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, nq, nh*gqa, 1);
    auto cache_tensor = [&]() {
        if (captured) {
            // Restore the production server's head-interleaved cache layout (ns10/ns20=8),
            // not merely the same values in the synthetic head-major layout (=2).
            auto * storage = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_TURBO4_0, d, nh, nk, 1);
            return ggml_permute(ctx.get(), storage, 0, 2, 1, 3);
        }
        return ggml_new_tensor_4d(ctx.get(), GGML_TYPE_TURBO4_0, d, nk, nh, 1);
    };
    auto * k = cache_tensor();
    auto * v = cache_tensor();
    auto * m = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, nk, nq, 1, 1);
    const float scale = captured ? captured->scale : 1.0f/std::sqrt(float(d));
    auto * out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0, 0);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    ggml_set_name(q, "accuracy_q"); ggml_set_name(k, "accuracy_k");
    ggml_set_name(v, "accuracy_v"); ggml_set_name(out, "accuracy_out");
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf || !ggml_backend_supports_op(backend, out)) { throw std::runtime_error("unsupported op"); }
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, out);

    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0, 1);
    std::uniform_real_distribution<float> exponents(-6, 6);
    std::vector<float> qdata(ggml_nelements(q));
    if (captured) { qdata = captured->q; }
    else for (float & x : qdata) {
        x = qs*normal(rng);
        if (half_q) { x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }
    }
    const int blocks = d/QK_TURBO;
    std::vector<block_turbo4_0> kd(size_t(nh)*nk*blocks), vd(kd.size());
    std::vector<float> row(d);
    if (captured) { kd = captured->k; vd = captured->v; }
    else for (auto * data : {&kd, &vd}) {
        const float stddev = data == &kd ? ks : vs;
        for (int h = 0; h < nh; ++h) {
            for (int j = 0; j < nk; ++j) {
                for (int b = 0; b < blocks; ++b) {
                    const float s = stddev*(regime == "spread" ? std::exp2(exponents(rng)) : 1.0f);
                    for (int i = 0; i < QK_TURBO; ++i) { row[b*QK_TURBO + i] = s*normal(rng); }
                }
                quantize_row_turbo4_0_ref(row.data(), data->data() + (size_t(h)*nk+j)*blocks, d);
            }
        }
    }
    std::vector<ggml_fp16_t> mask(size_t(nk)*nq);
    if (captured) { mask = captured->mask; }
    else for (int i = 0; i < nq; ++i) {
        for (int j = 0; j < nk; ++j) {
            mask[size_t(i)*nk+j] = ggml_fp32_to_fp16(j <= nk-nq+i ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(q, qdata.data(), 0, ggml_nbytes(q));
    auto set_cache = [&](ggml_tensor * dst, const std::vector<block_turbo4_0> & data) {
        if (captured) {
            std::vector<block_turbo4_0> interleaved(data.size());
            for (int h = 0; h < nh; ++h) {
                for (int j = 0; j < nk; ++j) {
                    std::copy_n(data.data() + (size_t(h)*nk+j)*blocks, blocks,
                                interleaved.data() + (size_t(j)*nh+h)*blocks);
                }
            }
            ggml_backend_tensor_set(dst, interleaved.data(), 0, ggml_nbytes(dst));
        } else {
            ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
        }
    };
    set_cache(k, kd);
    set_cache(v, vd);
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) { throw std::runtime_error("compute failed"); }
    std::vector<float> gpu(ggml_nelements(out));
    ggml_backend_tensor_get(out, gpu.data(), 0, ggml_nbytes(out));

    // Read the canonical f32 centroids through a unit-norm block, then multiply in double.
    // No rounded f32 dequantized product or backend attention implementation enters this reference.
    block_turbo4_0 unit = {};
    unit.norm = ggml_fp32_to_fp16(1);
    for (int i = 0; i < QK_TURBO/2; ++i) { unit.qs[i] = (2*i%16) | ((2*i+1)%16 << 4); }
    float centroids[QK_TURBO];
    dequantize_row_turbo4_0(&unit, centroids, QK_TURBO);
    std::vector<int> rows;
    if (nq <= 8) { for (int i = 0; i < nq; ++i) { rows.push_back(i); } }
    else { rows = {0, nq/2, nq-1}; }
    const int nr = int(rows.size());
    std::vector<double> dk(size_t(nk)*d), dv(dk.size()), dq(size_t(nr)*d);
    std::vector<double> scores(size_t(nr)*nk), reference(size_t(nr)*d);
    errors error;
    double entropy = 0;
    for (int h = 0; h < nh; ++h) {
        for (int j = 0; j < nk; ++j) {
            for (int i = 0; i < d; ++i) {
                const auto & kb = kd[(size_t(h)*nk+j)*blocks + i/QK_TURBO];
                const auto & vb = vd[(size_t(h)*nk+j)*blocks + i/QK_TURBO];
                const int qi = i%QK_TURBO;
                dk[size_t(j)*d+i] = double(centroids[(kb.qs[qi/2] >> (4*(qi%2))) & 15])*ggml_fp16_to_fp32(kb.norm);
                dv[size_t(j)*d+i] = double(centroids[(vb.qs[qi/2] >> (4*(qi%2))) & 15])*ggml_fp16_to_fp32(vb.norm);
            }
        }
        for (int gh = 0; gh < gqa; ++gh) {
            const int qh = h*gqa+gh;
            for (int r = 0; r < nr; ++r) {
                for (int i = 0; i < d; ++i) { dq[size_t(r)*d+i] = qdata[(size_t(qh)*nq+rows[r])*d+i]; }
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nr, nk, d, scale,
                        dq.data(), d, dk.data(), d, 0, scores.data(), nk);
            for (int r = 0; r < nr; ++r) {
                double * s = scores.data() + size_t(r)*nk;
                for (int j = 0; j < nk; ++j) { s[j] += ggml_fp16_to_fp32(mask[size_t(rows[r])*nk+j]); }
                const double mx = *std::max_element(s, s+nk);
                if (!std::isfinite(mx)) { throw std::runtime_error("fully masked reference row"); }
                double sum = 0;
                for (int j = 0; j < nk; ++j) { s[j] = std::exp(s[j]-mx); sum += s[j]; }
                for (int j = 0; j < nk; ++j) { s[j] /= sum; if (s[j] > 0) { entropy -= s[j]*std::log(s[j]); } }
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nr, d, nk, 1,
                        scores.data(), nk, dv.data(), d, 0, reference.data(), d);
            for (int r = 0; r < nr; ++r) {
                for (int i = 0; i < d; ++i) {
                    error.add(gpu[(size_t(rows[r])*nh*gqa+qh)*d+i], reference[size_t(r)*d+i]);
                }
            }
        }
    }
    std::printf("ACCURACY tr=%s d=%d kv=%d nq=%d seed=%d regime=%s halfq=%d nh=%d gqa=%d n=%zu rel_l2=%.9g rmse=%.9g max_abs=%.9g ref_rms=%.9g entropy=%.6f layout=%s\n",
                std::getenv("GGML_FA_TR") ? std::getenv("GGML_FA_TR") : "0", d, nk, nq, seed, regime.c_str(), half_q, nh, gqa,
                error.n, error.relative(), std::sqrt(error.sq/error.n), error.max_abs, std::sqrt(error.ref_sq/error.n), entropy/(nh*gqa*nr), captured ? "interleaved" : "head-major");
    if (error.relative() > 0.02) { return 2; }
    return 0;
}

int main(int argc, char ** argv) try {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!backend || std::string(ggml_backend_name(backend.get())).find("MTL") == std::string::npos) {
        throw std::runtime_error("Metal backend unavailable");
    }
    if (argc > 2 && std::string(argv[1]) == "--fixtures") {
        int failed = 0;
        for (int i = 2; i < argc; ++i) {
            std::ifstream f(argv[i], std::ios::binary);
            auto read = [&](void * p, size_t bytes) { if (!f.read((char *) p, bytes)) { throw std::runtime_error("truncated fixture"); } };
            uint32_t h[7]; read(h, sizeof(h));
            if (h[0] != 0x54464131 || h[1] != 1 || h[2] != 256 || h[3] < 1 || h[3] > 102400 ||
                h[4] < 1 || h[4] > 512 || h[3] < h[4] || h[5] < 1 || h[5] > 8 || h[6] < 1 || h[6] > 8) {
                throw std::runtime_error("invalid fixture header");
            }
            fixture c; c.d=h[2]; c.nk=h[3]; c.nq=h[4]; c.nh=h[5]; c.gqa=h[6]; read(&c.scale, sizeof(c.scale));
            if (!std::isfinite(c.scale) || c.scale <= 0) { throw std::runtime_error("invalid fixture scale"); }
            c.q.resize(size_t(c.d)*c.nq*c.nh*c.gqa);
            c.k.resize(size_t(c.d/QK_TURBO)*c.nk*c.nh); c.v.resize(c.k.size()); c.mask.resize(size_t(c.nk)*c.nq);
            read(c.q.data(), c.q.size()*sizeof(float)); read(c.k.data(), c.k.size()*sizeof(block_turbo4_0));
            read(c.v.data(), c.v.size()*sizeof(block_turbo4_0)); read(c.mask.data(), c.mask.size()*sizeof(ggml_fp16_t));
            std::printf("FIXTURE %s\n", argv[i]);
            failed += run_case(backend.get(), argc, argv, &c) != 0;
            std::fflush(stdout);
        }
        std::printf("%d/%d fixture cases passed\n", argc-2-failed, argc-2);
        return failed ? 2 : 0;
    }
    if (argc < 2 || std::string(argv[1]) != "--suite") { return run_case(backend.get(), argc, argv); }
    int count = 0, failed = 0;
    auto run = [&](int d, int nk, int nq, int seed, const std::string & regime, int halfq = 1) {
        std::vector<std::string> args = {argv[0], std::to_string(d), std::to_string(nk), std::to_string(nq),
                                       std::to_string(seed), regime, std::to_string(halfq)};
        std::vector<char *> ptrs;
        for (auto & s : args) { ptrs.push_back(s.data()); }
        failed += run_case(backend.get(), int(ptrs.size()), ptrs.data()) != 0;
        ++count;
        std::fflush(stdout);
    };
    for (int seed : {1, 2, 3}) {
        for (const auto & regime : {"normal", "peaky", "smallk", "smallv", "largev", "spread"}) {
            run(256, 512, 4, seed, regime);
        }
    }
    for (int nq : {3, 5, 6, 7, 8, 32, 512}) {
        for (const auto & regime : {"normal", "peaky"}) { run(256, 512, nq, 1, regime); }
    }
    for (int nk : {8448, 32768, 98304}) {
        for (int nq : {4, 512}) {
            for (const auto & regime : {"normal", "peaky"}) { run(256, nk, nq, 1, regime); }
        }
    }
    for (int nk : {512, 8448}) {
        for (int nq : {4, 5, 512}) { run(128, nk, nq, 1, "normal"); }
    }
    for (const auto & regime : {"normal", "peaky", "spread"}) { run(256, 8448, 4, 4, regime, 0); }
    std::printf("%d/%d accuracy cases passed (relative L2 <= 0.02)\n", count-failed, count);
    return failed ? 2 : 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "accuracy: %s\n", e.what());
    return 1;
}
