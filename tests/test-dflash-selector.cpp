#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_tensor * baseline(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * unary,
        ggml_tensor * hidden, ggml_tensor * prev, ggml_tensor * next, ggml_tensor * first) {
    const int width = ids->ne[1], blocks = ids->ne[2];
    auto * packed = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5120, 1, blocks), 0.0f);
    for (int pos = 1; pos < width; ++pos) {
        auto * id = ggml_cont(ctx, ggml_view_2d(ctx, ids, 16, blocks, width*ids->nb[1], pos*ids->nb[1]));
        ggml_tensor * scores;
        if (pos == 1) {
            scores = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, first, 16, 1, blocks), 16, 16, blocks, 1);
        } else {
            auto * prev_id = ggml_cont(ctx, ggml_view_2d(ctx, ids, 16, blocks, width*ids->nb[1], (pos-1)*ids->nb[1]));
            auto * p = ggml_reshape_3d(ctx, ggml_get_rows(ctx, prev, ggml_reshape_1d(ctx, prev_id, 16*blocks)), 256, 16, blocks);
            auto * n = ggml_reshape_3d(ctx, ggml_get_rows(ctx, next, ggml_reshape_1d(ctx, id, 16*blocks)), 256, 16, blocks);
            auto * h = ggml_cont(ctx, ggml_view_2d(ctx, hidden, 256, blocks, width*hidden->nb[1], pos*hidden->nb[1]));
            h = ggml_reshape_3d(ctx, h, 256, 1, blocks);
            auto * conditioned = ggml_mul(ctx, p, ggml_repeat(ctx, h, p));
            scores = ggml_mul_mat(ctx, n, conditioned);
            auto * u = ggml_cont(ctx, ggml_view_2d(ctx, unary, 16, blocks, width*unary->nb[1], pos*unary->nb[1]));
            u = ggml_reshape_3d(ctx, u, 16, 1, blocks);
            scores = ggml_add(ctx, scores, ggml_repeat(ctx, u, scores));
        }
        auto * row = ggml_concat(ctx, ggml_cast(ctx, id, GGML_TYPE_F32), ggml_reshape_2d(ctx, scores, 256, blocks), 0);
        row = ggml_reshape_3d(ctx, ggml_pad(ctx, row, 5120-272, 0, 0, 0), 5120, 1, blocks);
        packed = ggml_concat(ctx, packed, row, 1);
    }
    return packed;
}

static std::vector<float> read(ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

static bool run(ggml_backend_t gpu, int width, int blocks, int seed, bool ties, const std::string & perf) {
    auto * ctx = ggml_init({32*1024*1024, nullptr, true});
    auto * ids = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 16, width, blocks);
    auto * unary = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, width, blocks);
    auto * hidden = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, width, blocks);
    auto * prev = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 128);
    auto * next = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 128);
    auto * first = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, blocks);
    auto * ref = baseline(ctx, ids, unary, hidden, prev, next, first);
    auto * path = ggml_dflash_select(ctx, ids, unary, hidden, prev, next, first, 5120);
    auto * gb = ggml_new_graph_custom(ctx, 4096, false);
    auto * gp = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gb, ref);
    ggml_build_forward_expand(gp, path);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<int32_t> vi(ggml_nelements(ids));
    for (auto & i : vi) { i = rng()%128; }
    ggml_backend_tensor_set(ids, vi.data(), 0, ggml_nbytes(ids));
    for (auto * t : {unary, hidden, prev, next, first}) {
        std::vector<float> v(ggml_nelements(t));
        for (auto & x : v) { x = ties ? 0.0f : dist(rng); }
        if (t->type == GGML_TYPE_Q4_0) {
            std::vector<uint8_t> q(ggml_nbytes(t));
            ggml_quantize_chunk(GGML_TYPE_Q4_0, v.data(), q.data(), 0, t->ne[1], t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        } else {
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        }
    }
    bool ok = true;
    if (!perf.empty()) {
        auto * graph = perf == "base" ? gb : gp;
        for (int i = 0; i < 10; ++i) { ggml_backend_graph_compute(gpu, graph); }
        const auto t0 = std::chrono::steady_clock::now();
        const int runs = 1000;
        for (int i = 0; i < runs; ++i) { ggml_backend_graph_compute(gpu, graph); }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t0).count()/runs;
        printf("selector perf arm=%s width=%d blocks=%d runs=%d nodes=%d us=%.3f\n", perf.c_str(), width, blocks, runs, ggml_graph_n_nodes(graph), us);
    } else {
        auto * cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 1);
        ok &= ggml_backend_graph_compute(cpu, gp) == GGML_STATUS_SUCCESS;
        auto c = read(path);
        ggml_backend_free(cpu);
        ok &= ggml_backend_graph_compute(gpu, gb) == GGML_STATUS_SUCCESS;
        auto a = read(ref);
        ok &= ggml_backend_graph_compute(gpu, gp) == GGML_STATUS_SUCCESS;
        auto b = read(path);
        int different = 0, cpu_different = 0, selections = 0, padding = 0;
        double max_error = 0.0;
        for (int block = 0; block < blocks; ++block) {
            for (int pos = 0; pos < width; ++pos) {
                for (int i = pos == 0 ? 0 : 272; i < 5120; ++i) {
                    uint32_t word;
                    memcpy(&word, &b[(block*width+pos)*5120+i], sizeof(word));
                    padding += word != 0;
                }
                if (pos > 0) {
                    for (int row = 1; row < 16; ++row) {
                        different += memcmp(&b[(block*width+pos)*5120+16],
                                &b[(block*width+pos)*5120+16+row*16], 16*sizeof(float)) != 0;
                    }
                }
            }
            int previous = 0;
            for (int pos = 1; pos < width; ++pos) {
                const int offset = (block*width+pos)*5120;
                const float * ar = a.data()+offset+16+previous*16;
                const float * br = b.data()+offset+16;
                different += memcmp(a.data()+offset, b.data()+offset, 16*sizeof(float)) != 0;
                for (int j = 0; j < 16; ++j) {
                    different += memcmp(ar+j, br+j, sizeof(float)) != 0;
                    const double error = std::abs(br[j]-c[offset+16+j]);
                    max_error = std::max(max_error, error);
                    cpu_different += error > 3e-5*(1+std::abs(br[j]));
                }
                const int best = std::max_element(ar, ar+16)-ar;
                selections += best != std::max_element(br, br+16)-br;
                float ac = 0.0f, bc = 0.0f;
                for (int j = 0; j < 16; ++j) { ac += std::exp(ar[j]-ar[best]); bc += std::exp(br[j]-br[best]); }
                different += memcmp(&ac, &bc, sizeof(float)) != 0;
                if (ties) { selections += best != 0; }
                previous = best;
            }
        }
        ok &= different == 0 && selections == 0 && cpu_different == 0 && padding == 0;
        printf("selector test width=%d blocks=%d seed=%d ties=%d score_bits=%d selections=%d cpu_fail=%d padding=%d cpu_max=%.9g %s\n", width, blocks, seed, ties, different, selections, cpu_different, padding, max_error, ok ? "PASS" : "FAIL");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char * backend = "MTL0";
    std::string perf;
    int width = 4, blocks = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--perf" && i+1 < argc) { perf = argv[++i]; }
        else if (std::string(argv[i]) == "--width" && i+1 < argc) { width = atoi(argv[++i]); }
        else if (std::string(argv[i]) == "--blocks" && i+1 < argc) { blocks = atoi(argv[++i]); }
        else if (std::string(argv[i]) == "--backend" && i+1 < argc) { backend = argv[++i]; }
        else { return 2; }
    }
    auto * gpu = ggml_backend_init_by_name(backend, nullptr);
    if (!gpu) { fprintf(stderr, "required backend %s unavailable\n", backend); return 2; }
    int passed = 0, total = 0;
    if (!perf.empty()) {
        total = 1;
        passed = run(gpu, width, blocks, 1, false, perf);
    } else {
        for (int w : {4, 8}) for (int b : {1, 3}) for (int s = 0; s < 5; ++s) {
            ++total;
            passed += run(gpu, w, b, s+1, s == 0, "");
        }
        printf("%d/%d tests passed\n", passed, total);
    }
    ggml_backend_free(gpu);
    return passed == total ? 0 : 1;
}
