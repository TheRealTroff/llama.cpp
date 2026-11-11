#include "llama.h"

#include "build-info.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Adds the dspine_head_write table to a DSpine draft GGUF:
//   T[v] = (head[v] * output_norm) @ write_last          [rank, n_vocab], F16
// head is the output projection of the target model, output_norm and write_last (the bridge write of the
// last draft layer) come from the draft. The draft lattice scores a candidate after an exact predecessor
// code with one rank-size dot product on this table (see build_dspine_lattice in src/models/dflash.cpp).
// The table follows the head of one target file. A draft only proposes, so one table can serve
// other quantizations of the same target.

namespace {

constexpr size_t  COPY_CHUNK = 8u << 20;
constexpr int64_t ROW_CHUNK  = 4096;

const char * HEAD_WRITE_NAME = "dspine_head_write.weight";

struct gguf_file {
    std::string    path;
    gguf_context * gguf = nullptr;
    ggml_context * meta = nullptr;

    explicit gguf_file(const std::string & path) : path(path) {
        gguf_init_params init = {
            /* .no_alloc = */ true,
            /* .ctx      = */ &meta,
        };
        gguf = gguf_init_from_file(path.c_str(), init);
        if (!gguf || !meta) {
            throw std::runtime_error("failed to read GGUF: " + path);
        }
    }

    ~gguf_file() {
        gguf_free(gguf);
        ggml_free(meta);
    }

    ggml_tensor * tensor(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (!t) {
            throw std::runtime_error(path + ": missing tensor " + name);
        }
        return t;
    }

    uint64_t offset(const std::string & name) const {
        const int64_t id = gguf_find_tensor(gguf, name.c_str());
        return gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id);
    }
};

// rows of a 2D tensor as F32, nrows starting at row
void read_rows_f32(std::ifstream & in, const gguf_file & f, const std::string & name, int64_t row, int64_t nrows, float * dst, int n_threads) {
    const ggml_tensor * t = f.tensor(name);
    const int64_t ne0      = t->ne[0];
    const size_t  row_size = ggml_row_size(t->type, ne0);

    std::vector<uint8_t> raw(row_size * nrows);
    in.seekg(f.offset(name) + row * row_size);
    in.read(reinterpret_cast<char *>(raw.data()), raw.size());

    if (t->type == GGML_TYPE_F32) {
        memcpy(dst, raw.data(), raw.size());
        return;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(t->type);
    if (!traits->to_float) {
        throw std::runtime_error(name + ": no float conversion for type " + std::string(ggml_type_name(t->type)));
    }

    std::vector<std::thread> workers;
    for (int i = 0; i < n_threads; ++i) {
        workers.emplace_back([&, i]() {
            for (int64_t r = i; r < nrows; r += n_threads) {
                traits->to_float(raw.data() + r * row_size, dst + r * ne0, ne0);
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
}

void copy_bytes(std::ifstream & in, std::ofstream & out, uint64_t offset, uint64_t size, std::vector<uint8_t> & buf) {
    in.seekg(offset);
    while (size > 0) {
        const size_t n = std::min<uint64_t>(size, buf.size());
        in.read(reinterpret_cast<char *>(buf.data()), n);
        out.write(reinterpret_cast<const char *>(buf.data()), n);
        size -= n;
    }
}

void write_zeros(std::ofstream & out, size_t n) {
    static const uint8_t zeros[GGUF_DEFAULT_ALIGNMENT] = {};
    while (n > 0) {
        const size_t chunk = std::min(n, sizeof(zeros));
        out.write(reinterpret_cast<const char *>(zeros), chunk);
        n -= chunk;
    }
}

int run(const std::string & path_target, const std::string & path_draft, const std::string & path_out) {
    if (std::ifstream(path_out, std::ios::binary).good()) {
        throw std::runtime_error("output already exists: " + path_out);
    }

    const gguf_file target(path_target);
    const gguf_file draft(path_draft);

    if (gguf_find_tensor(draft.gguf, HEAD_WRITE_NAME) >= 0) {
        throw std::runtime_error("draft already has " + std::string(HEAD_WRITE_NAME));
    }

    const int64_t key_layers = gguf_find_key(draft.gguf, "dflash.block_count");
    if (key_layers < 0) {
        throw std::runtime_error("draft is not a dflash model");
    }
    const uint32_t n_layer = gguf_get_val_u32(draft.gguf, key_layers);

    const std::string name_write = "blk." + std::to_string(n_layer - 1) + ".dspine_write.weight";
    const ggml_tensor * t_write = draft.tensor(name_write);
    const ggml_tensor * t_norm  = draft.tensor("output_norm.weight");
    const ggml_tensor * t_head  = target.tensor("output.weight");

    const int64_t rank    = t_write->ne[0];
    const int64_t n_embd  = t_write->ne[1];
    const int64_t n_vocab = t_head->ne[1];
    if (t_head->ne[0] != n_embd || t_norm->ne[0] != n_embd || ggml_n_dims(t_head) != 2) {
        throw std::runtime_error("target head and draft bridge shapes do not match");
    }

    const int n_threads = std::max(1u, std::thread::hardware_concurrency());

    std::ifstream in_draft(path_draft, std::ios::binary);
    std::ifstream in_target(path_target, std::ios::binary);
    in_draft.exceptions(std::ifstream::badbit | std::ifstream::failbit);
    in_target.exceptions(std::ifstream::badbit | std::ifstream::failbit);

    std::vector<float> write(rank * n_embd);
    std::vector<float> norm(n_embd);
    read_rows_f32(in_draft, draft, name_write, 0, n_embd, write.data(), n_threads);
    read_rows_f32(in_draft, draft, "output_norm.weight", 0, 1, norm.data(), 1);

    const size_t mem_size = (n_embd * rank + n_embd * ROW_CHUNK + rank * ROW_CHUNK) * sizeof(float) + (64u << 20);
    ggml_init_params ip = {
        /* .mem_size   = */ mem_size,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    ggml_context * ctx = ggml_init(ip);

    // proj[h, r] = output_norm[h] * write[r, h]
    ggml_tensor * proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rank);
    {
        float * d = (float *) proj->data;
        for (int64_t r = 0; r < rank; ++r) {
            for (int64_t h = 0; h < n_embd; ++h) {
                d[r * n_embd + h] = norm[h] * write[h * rank + r];
            }
        }
    }
    ggml_tensor * head  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, ROW_CHUNK);
    ggml_tensor * table = ggml_mul_mat(ctx, proj, head); // [rank, ROW_CHUNK]
    ggml_cgraph * gf    = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, table);

    std::vector<ggml_fp16_t> out_table(rank * n_vocab);
    float  max_abs = 0.0f;
    double sum_sq  = 0.0;
    for (int64_t row = 0; row < n_vocab; row += ROW_CHUNK) {
        const int64_t n = std::min(ROW_CHUNK, n_vocab - row);
        memset(head->data, 0, ggml_nbytes(head));
        read_rows_f32(in_target, target, "output.weight", row, n, (float *) head->data, n_threads);
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);

        const float * d = (const float *) table->data;
        for (int64_t i = 0; i < n * rank; ++i) {
            max_abs = std::max(max_abs, std::fabs(d[i]));
            sum_sq += (double) d[i] * d[i];
        }
        ggml_fp32_to_fp16_row(d, out_table.data() + row * rank, n * rank);
    }
    ggml_free(ctx);

    printf("%s: [%" PRId64 ", %" PRId64 "] from %s head, rms %.4f, max %.3f\n", HEAD_WRITE_NAME, rank, n_vocab,
           ggml_type_name(t_head->type), std::sqrt(sum_sq / double(rank * n_vocab)), max_abs);
    if (!(max_abs < 60000.0f)) {
        throw std::runtime_error("table does not fit F16");
    }

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, draft.gguf);
    for (int64_t i = 0; i < gguf_get_n_tensors(draft.gguf); ++i) {
        gguf_add_tensor(ctx_out, draft.tensor(gguf_get_tensor_name(draft.gguf, i)));
    }

    ggml_init_params ip_meta = {
        /* .mem_size   = */ ggml_tensor_overhead() * 2,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx_new = ggml_init(ip_meta);
    ggml_tensor * t_table = ggml_new_tensor_2d(ctx_new, GGML_TYPE_F16, rank, n_vocab);
    ggml_set_name(t_table, HEAD_WRITE_NAME);
    gguf_add_tensor(ctx_out, t_table);

    const int64_t key_name = gguf_find_key(target.gguf, "general.name");
    gguf_set_val_str(ctx_out, "dspine.head_write.source", key_name >= 0 ? gguf_get_val_str(target.gguf, key_name) : path_target.c_str());
    gguf_set_val_str(ctx_out, "dspine.head_write.source_type", ggml_type_name(t_head->type));
    gguf_set_val_str(ctx_out, "dspine.head_write.tool_commit", llama_commit());

    std::ofstream out(path_out, std::ios::binary);
    out.exceptions(std::ofstream::badbit | std::ofstream::failbit);

    std::vector<uint8_t> meta(gguf_get_meta_size(ctx_out));
    gguf_get_meta_data(ctx_out, meta.data());
    out.write(reinterpret_cast<const char *>(meta.data()), meta.size());

    std::vector<uint8_t> copy_buf(COPY_CHUNK);
    const size_t alignment = gguf_get_alignment(ctx_out);
    for (int64_t i = 0; i < gguf_get_n_tensors(draft.gguf); ++i) {
        const char * name = gguf_get_tensor_name(draft.gguf, i);
        const uint64_t nbytes = ggml_nbytes(draft.tensor(name));
        copy_bytes(in_draft, out, draft.offset(name), nbytes, copy_buf);
        write_zeros(out, GGML_PAD(nbytes, alignment) - nbytes);
    }
    {
        const uint64_t nbytes = out_table.size() * sizeof(ggml_fp16_t);
        out.write(reinterpret_cast<const char *>(out_table.data()), nbytes);
        write_zeros(out, GGML_PAD(nbytes, alignment) - nbytes);
    }
    out.close();

    gguf_free(ctx_out);
    ggml_free(ctx_new);

    printf("wrote %s\n", path_out.c_str());
    return 0;
}

} // namespace

int main(int argc, const char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <target.gguf> <dspine-draft.gguf> <output.gguf>\n", argv[0]);
        return 1;
    }
    try {
        return run(argv[1], argv[2], argv[3]);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
