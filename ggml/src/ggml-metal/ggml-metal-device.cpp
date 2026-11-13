#include "ggml-metal-device.h"

#include "ggml-metal-impl.h"

#include "ggml-impl.h"

#include <cassert>
#include <memory>
#include <string>
#include <set>
#include <unordered_map>

struct ggml_metal_device_deleter {
    void operator()(ggml_metal_device_t ctx) {
        ggml_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<ggml_metal_device, ggml_metal_device_deleter> ggml_metal_device_ptr;

ggml_metal_device_t ggml_metal_device_get(int device) {
    static std::vector<ggml_metal_device_ptr> devs;

    devs.emplace_back(ggml_metal_device_init(device));

    return devs.back().get();
}

struct ggml_metal_pipelines {
    std::unordered_map<std::string, ggml_metal_pipeline_t> data;
};

ggml_metal_pipelines_t ggml_metal_pipelines_init(void) {
    ggml_metal_pipelines_t res = new ggml_metal_pipelines();

    return res;
}

void ggml_metal_pipelines_free(ggml_metal_pipelines_t ppls) {
    if (!ppls) {
        return;
    }

    for (auto it = ppls->data.begin(); it != ppls->data.end(); ++it) {
        ggml_metal_pipeline_free(it->second);
    }

    delete ppls;
}

void ggml_metal_pipelines_add(ggml_metal_pipelines_t ppls, const char * name, ggml_metal_pipeline_t pipeline) {
    ppls->data[name] = pipeline;
}

ggml_metal_pipeline_t ggml_metal_pipelines_get(ggml_metal_pipelines_t ppls, const char * name) {
    if (ppls->data.find(name) == ppls->data.end()) {
        return nullptr;
    }

    return ppls->data[name];
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_base(ggml_metal_library_t lib, ggml_op op) {
    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op) {
        case GGML_OP_ADD_ID: op_str = "add_id"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s", op_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cpy(ggml_metal_library_t lib, ggml_type tsrc, ggml_type tdst) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cpy_%s_%s", ggml_type_name(tsrc), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cvt_f32_f16_cont(ggml_metal_library_t lib) {
    const char * name = "kernel_cvt_f32_f16_cont";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pool_1d(ggml_metal_library_t lib, const ggml_tensor * op, ggml_op_pool op_pool) {
    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case GGML_OP_POOL_AVG: pool_str = "avg"; break;
        case GGML_OP_POOL_MAX: pool_str = "max"; break;
        default: GGML_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_pool_1d_%s_%s", pool_str, ggml_type_name(op->src[0]->type));
    snprintf(name, sizeof(name), "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pool_2d(ggml_metal_library_t lib, const ggml_tensor * op, ggml_op_pool op_pool) {
    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case GGML_OP_POOL_AVG: pool_str = "avg"; break;
        case GGML_OP_POOL_MAX: pool_str = "max"; break;
        default: GGML_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pool_2d_%s_%s", pool_str, ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_get_rows(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_get_rows_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_set_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const auto tsrc = op->src[0]->type;
    const auto tidx = op->src[1]->type;
    const auto tdst = op->type;

    snprintf(base, 256, "kernel_set_rows_%s_%s_%s", ggml_type_name(tsrc), ggml_type_name(tidx), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_diag(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int n = op->src[0]->ne[0];

    snprintf(base, 256, "kernel_diag_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_n=%d", base, n);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nsg  = 1;
    res.smem = 0;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repeat(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_repeat_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_concat(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_concat_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_unary(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_SCALE:      op_num = OP_UNARY_NUM_SCALE;      break;
        case GGML_OP_FILL:       op_num = OP_UNARY_NUM_FILL;       break;
        case GGML_OP_CLAMP:      op_num = OP_UNARY_NUM_CLAMP;      break;
        case GGML_OP_SQR:        op_num = OP_UNARY_NUM_SQR;        break;
        case GGML_OP_SQRT:       op_num = OP_UNARY_NUM_SQRT;       break;
        case GGML_OP_SIN:        op_num = OP_UNARY_NUM_SIN;        break;
        case GGML_OP_COS:        op_num = OP_UNARY_NUM_COS;        break;
        case GGML_OP_LOG:        op_num = OP_UNARY_NUM_LOG;        break;
        case GGML_OP_LEAKY_RELU: op_num = OP_UNARY_NUM_LEAKY_RELU; break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:        op_num = OP_UNARY_NUM_TANH;        break;
                case GGML_UNARY_OP_RELU:        op_num = OP_UNARY_NUM_RELU;        break;
                case GGML_UNARY_OP_SIGMOID:     op_num = OP_UNARY_NUM_SIGMOID;     break;
                case GGML_UNARY_OP_GELU:        op_num = OP_UNARY_NUM_GELU;        break;
                case GGML_UNARY_OP_GELU_ERF:    op_num = OP_UNARY_NUM_GELU_ERF;    break;
                case GGML_UNARY_OP_GELU_QUICK:  op_num = OP_UNARY_NUM_GELU_QUICK;  break;
                case GGML_UNARY_OP_SILU:        op_num = OP_UNARY_NUM_SILU;        break;
                case GGML_UNARY_OP_ELU:         op_num = OP_UNARY_NUM_ELU;         break;
                case GGML_UNARY_OP_NEG:         op_num = OP_UNARY_NUM_NEG;         break;
                case GGML_UNARY_OP_ABS:         op_num = OP_UNARY_NUM_ABS;         break;
                case GGML_UNARY_OP_SGN:         op_num = OP_UNARY_NUM_SGN;         break;
                case GGML_UNARY_OP_STEP:        op_num = OP_UNARY_NUM_STEP;        break;
                case GGML_UNARY_OP_HARDSWISH:   op_num = OP_UNARY_NUM_HARDSWISH;   break;
                case GGML_UNARY_OP_HARDSIGMOID: op_num = OP_UNARY_NUM_HARDSIGMOID; break;
                case GGML_UNARY_OP_EXP:         op_num = OP_UNARY_NUM_EXP;         break;
                case GGML_UNARY_OP_SOFTPLUS:    op_num = OP_UNARY_NUM_SOFTPLUS;    break;
                case GGML_UNARY_OP_EXPM1:       op_num = OP_UNARY_NUM_EXPM1;       break;
                case GGML_UNARY_OP_FLOOR:       op_num = OP_UNARY_NUM_FLOOR;       break;
                case GGML_UNARY_OP_CEIL:        op_num = OP_UNARY_NUM_CEIL;        break;
                case GGML_UNARY_OP_ROUND:       op_num = OP_UNARY_NUM_ROUND;       break;
                case GGML_UNARY_OP_TRUNC:       op_num = OP_UNARY_NUM_TRUNC;       break;
                case GGML_UNARY_OP_XIELU:       op_num = OP_UNARY_NUM_XIELU;       break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;
    const bool is_cnt = ggml_is_contiguous(op->src[0]) && ggml_nelements(op) < 32768;

    snprintf(base, 256, "kernel_unary_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_cnt=%d", base, op_num, is_cnt);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_UNARY + 0);
        ggml_metal_cv_set_bool (cv, is_cnt, FC_UNARY + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_cnt;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_glu(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(ggml_is_contiguous_1(op->src[0]));

    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op->op) {
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:        op_str = "reglu";        break;
                case GGML_GLU_OP_GEGLU:        op_str = "geglu";        break;
                case GGML_GLU_OP_SWIGLU:       op_str = "swiglu";       break;
                case GGML_GLU_OP_SWIGLU_OAI:   op_str = "swiglu_oai";   break;
                case GGML_GLU_OP_GEGLU_ERF:    op_str = "geglu_erf";    break;
                case GGML_GLU_OP_GEGLU_QUICK:  op_str = "geglu_quick";  break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s_%s", op_str, ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sum(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_op_sum_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sum_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_SUM_ROWS: op_num = OP_SUM_ROWS_NUM_SUM_ROWS; break;
        case GGML_OP_MEAN:     op_num = OP_SUM_ROWS_NUM_MEAN;     break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;

    snprintf(base, 256, "kernel_sum_rows_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d", base, op_num);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_SUM_ROWS + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    if (is_c4) {
        res.smem *= 4;
    }

    res.c4  = is_c4;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cumsum_blk(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_blk_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cumsum_add(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_add_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_tri(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TRI);
    GGML_ASSERT(op->src[0]->nb[0] == ggml_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    const char * op_str = "tri";
    const int ttype = op->op_params[0];

    snprintf(base, 256, "kernel_%s_%s_%d", op_str, ggml_type_name(op->src[0]->type), ttype);

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_soft_max(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(!op->src[1] || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const char * suffix = "";

    if (op->src[0]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    const ggml_type tsrc1 = op->src[1] ? op->src[1]->type : GGML_TYPE_F32;

    snprintf(base, 256, "kernel_soft_max_%s%s", ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_lightning_indexer(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    char name[256];

    snprintf(name, 256, "kernel_lightning_indexer_%s", ggml_type_name(op->src[1]->type));

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dsv4_hc(ggml_metal_library_t lib, ggml_op op) {
    const char * name = nullptr;

    switch (op) {
        case GGML_OP_DSV4_HC_COMB: name = "kernel_dsv4_hc_comb_f32"; break;
        case GGML_OP_DSV4_HC_PRE:  name = "kernel_dsv4_hc_pre_f32";  break;
        case GGML_OP_DSV4_HC_POST: name = "kernel_dsv4_hc_post_f32"; break;
        default: GGML_ABORT("fatal error");
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";

    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_batched(ggml_metal_library_t lib, const ggml_tensor * op, int ssm_conv_bs) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s_batched%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s_ssm_conv_bs=%d", base, ssm_conv_bs);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ssm_conv_bs, FC_SSM_CONV + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_scan(ggml_metal_library_t lib, const ggml_tensor * op)  {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);

    char base[256];
    char name[256];

    const int nsg = (ne00 + 31)/32;

    snprintf(base, 256, "kernel_ssm_scan_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // Shared memory layout:
    // - sgptg * NW floats for partial sums (nsg * 32)
    // - sgptg floats for shared_x_dt (nsg)
    // - sgptg floats for shared_dA (nsg)
    // Total: nsg * (32 + 2) floats
    res.smem = (32 + 2)*sizeof(float)*nsg;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rwkv(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    switch (op->op) {
        case GGML_OP_RWKV_WKV6:
            {
                GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
                GGML_ASSERT(C % H == 0);
                GGML_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv6_%s", ggml_type_name(op->src[0]->type));
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                GGML_ASSERT(op->src[6]->type == GGML_TYPE_F32);
                GGML_ASSERT(C % H == 0);
                GGML_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv7_%s", ggml_type_name(op->src[0]->type));
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net(ggml_metal_library_t lib, const ggml_tensor * op, bool wb, bool xk, bool gate) {
    char base[256];
    char name[256];

    // v is src[2], dimensions: S_v = ne[0], H = ne[1]
    const int ne20 = op->src[2]->ne[0]; // S_v
    const int ne21 = op->src[2]->ne[1]; // H
    const int ne30 = op->src[3]->ne[0]; // G
    // state is src[5], 4D [S_v, S_v, H_v, n_seqs] (s0 only); K is op param 0.
    const int K = ggml_get_op_params_i32(op, 0);

    const int nsg = op->src[2]->ne[0]/32;

    GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->ne[0] == ne20 * ne21);
    GGML_ASSERT(ne20 % 32 == 0);

    // GGML_GDN_NR=2|4|8: NR consecutive state rows per simdgroup for batches of at least
    // GGML_GDN_NR_MIN tokens (default 32) - the prefill scan (perf/gdn-prefill-scan.md)
    static const int nr_env  = getenv("GGML_GDN_NR")     ? atoi(getenv("GGML_GDN_NR"))     : 0;
    static const int nr_min  = getenv("GGML_GDN_NR_MIN") ? atoi(getenv("GGML_GDN_NR_MIN")) : 32;
    const int nr = ((nr_env == 2 || nr_env == 4 || nr_env == 8) && (nsg == 2 || nsg == 4) &&
                    op->src[2]->ne[2] >= nr_min && ne20 % (nsg*nr_env) == 0) ? nr_env : 1;

    static const bool nr_pf = getenv("GGML_GDN_NR_PF") ? atoi(getenv("GGML_GDN_NR_PF")) != 0 : false;

    if (nr > 1) {
        snprintf(base, 256, "kernel_gated_delta_net_%s_%d_nr%d%s", ggml_type_name(op->src[0]->type), nsg, nr, (nr_pf && nr >= 4) ? "pf" : "");
    } else {
        snprintf(base, 256, "kernel_gated_delta_net_%s_%d", ggml_type_name(op->src[0]->type), nsg);
    }
    // the fused gate chain (GGML_FUSE_SMALL bit 16) lives in the decode kernel only
    GGML_ASSERT(!(gate && nr > 1) && "fused gate chain requested on the NR prefill kernel");
    snprintf(name, 256, "%s_ne20=%d_ne30=%d_K=%d_wb=%d_xk=%d_gate=%d", base, ne20, ne30, K, wb ? 1 : 0, xk ? 1 : 0, gate ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ne20, FC_GATED_DELTA_NET + 0);
        ggml_metal_cv_set_int16(cv, ne30, FC_GATED_DELTA_NET + 1);
        ggml_metal_cv_set_int16(cv, K,    FC_GATED_DELTA_NET + 2);
        ggml_metal_cv_set_bool (cv, wb,   FC_GATED_DELTA_NET + 3);
        ggml_metal_cv_set_bool (cv, xk,   FC_GATED_DELTA_NET + 4);
        ggml_metal_cv_set_bool (cv, gate, FC_GATED_DELTA_NET + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = nsg;
    res.nr0 = nr;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_solve_tri(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int nsg = 8;
    const int n   = op->src[1]->ne[1];
    const int k   = op->src[1]->ne[0];

    snprintf(base, 256, "kernel_solve_tri_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d_n=%d_k=%d", base, nsg, n, k);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_SOLVE_TRI + 0);
        ggml_metal_cv_set_int16(cv, n,   FC_SOLVE_TRI + 1);
        ggml_metal_cv_set_int16(cv, k,   FC_SOLVE_TRI + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = GGML_PAD(GGML_PAD(n, 32)*nsg*sizeof(float), 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_skinny(ggml_metal_library_t lib, const ggml_tensor * op, bool di, bool halfb, int ks, bool n16) {
    char base[256];
    char name[256];

    const int ne12 = op->src[1]->ne[2];
    const int ne13 = op->src[1]->ne[3];
    const int r2   = ne12 / op->src[0]->ne[2];
    const int r3   = ne13 / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    // stored SoA rows (the generic skinny tile over *_SOA): the base type's kernel with FC_mul_mm_soa
    const bool soa = ggml_metal_is_soa_type(op->src[0]->type);
    // GGML_MM_SKINNY_GEN_FP=1: the float-product form of the generic tile (every base type but q4_0, whose skinny
    // kernels are their own); float A/B tiles: 8192 + 2048 B of threadgroup memory
    static const bool gen_fp = getenv("GGML_MM_SKINNY_GEN_FP") != nullptr && atoi(getenv("GGML_MM_SKINNY_GEN_FP")) != 0;
    const bool fp = gen_fp && ggml_metal_soa_base_type(op->src[0]->type) != GGML_TYPE_Q4_0 && !n16;   // the 16-column tile has the half form only
    // the stored q4_K reader's scale form (FC_MUL_MM + 7): exact d*sc as every pick kernel (the mul_mm bodies, the
    // ext readers, the width-3..5 kernels), or upstream's half d/16 quotient for the high-nibble tiles when the
    // constant is left unset - which is what the tile did until 2026-09-16 (perf/w6-verify-cliff.md: the
    // deterministic 1e-5-median deviation). GGML_MM_SKINNY_GEN_EXACT=0 reproduces the unset form for the A/B.
    static const bool gen_exact = !getenv("GGML_MM_SKINNY_GEN_EXACT") || atoi(getenv("GGML_MM_SKINNY_GEN_EXACT")) != 0;
    // GGML_MM_SKINNY_BSPLIT=1|2: B stage over all 64 threads (2 = float4 loads), the same constant as the q4_0 SoA
    // skinny kernel; the generic tile ignored it until 2026-09-18 (perf/w8-decomp-sep18.md)
    static const int env_bsplit = getenv("GGML_MM_SKINNY_BSPLIT") ? atoi(getenv("GGML_MM_SKINNY_BSPLIT")) : 0;
    // GGML_MM_SKINNY_IQ4LUT=1|2: the stored iq4_xs tile's table in threadgroup memory | as arithmetic (FC_MUL_MM + 9,
    // perf/w8-decomp-sep18.md lever 2); the constant is set only for the IQ4_XS_SOA pipeline
    static const int env_iq4lut = getenv("GGML_MM_SKINNY_IQ4LUT") ? atoi(getenv("GGML_MM_SKINNY_IQ4LUT")) : 0;
    const int iq4lut = (soa && op->src[0]->type == GGML_TYPE_IQ4_XS_SOA && !n16) ? env_iq4lut : 0;   // the 16-column tile stages no table
    // GGML_MM_SKINNY_Q5K=1: the stored q5_K tile's folded high-bit plane (FC_MUL_MM + 10, lever 3 of the same note)
    static const int env_q5k = getenv("GGML_MM_SKINNY_Q5K") ? atoi(getenv("GGML_MM_SKINNY_Q5K")) : 0;
    const int q5k = (soa && op->src[0]->type == GGML_TYPE_Q5_K_SOA) ? env_q5k : 0;
    // GGML_MM_SKINNY_KQ2=1: the stored q4_K/q5_K tiles' header decoded once per K-step (FC_MUL_MM + 11, lever 4)
    static const int env_kq2 = getenv("GGML_MM_SKINNY_KQ2") ? atoi(getenv("GGML_MM_SKINNY_KQ2")) : 0;
    // GGML_MM_SKINNY_IQ4XS_HDR=1: the same header-once pair reader for the stored iq4_xs tile (its 6-bit scale decoded once
    // for the two tiles of a K-step, the plain-table form; perf/skinny-iq4xs-hdr.md, 2026-09-30) - the same constant, its
    // own switch so the K-quant pick flag does not move the iq4_xs route
    static const int env_iq4hdr = getenv("GGML_MM_SKINNY_IQ4XS_HDR") ? atoi(getenv("GGML_MM_SKINNY_IQ4XS_HDR")) : 0;
    const int kq2 = (soa && (op->src[0]->type == GGML_TYPE_Q5_K_SOA || op->src[0]->type == GGML_TYPE_Q4_K_SOA)) ? env_kq2 :
                    (soa && op->src[0]->type == GGML_TYPE_IQ4_XS_SOA) ? env_iq4hdr : 0;
    // GGML_MM_SKINNY_Q6K=1: the q6_K tiles (block = the UD lm_head, and stored SoA) read as pairs with wide loads
    // (FC_MUL_MM + 12, perf/w8-decomp-sep18.md the q6_K head item); the constant is set for q6_K pipelines only
    static const int env_q6k = getenv("GGML_MM_SKINNY_Q6K") ? atoi(getenv("GGML_MM_SKINNY_Q6K")) : 0;
    const int q6k = (ggml_metal_soa_base_type(op->src[0]->type) == GGML_TYPE_Q6_K) ? env_q6k : 0;
    // n16: the 16-column tile for 9..16 columns (GGML_MM_SKINNY_GEN_N16, perf/ud-skinny-n16.md); half form only, no split-K
    GGML_ASSERT(!n16 || (!di && ks <= 1));
    snprintf(base, 256, "kernel_mul_mm_skinny_%s%s%s_%s%s", n16 ? "n16_" : "", ggml_type_name(ggml_metal_soa_base_type(op->src[0]->type)), di ? "_di" : "", ggml_type_name(op->src[1]->type), fp ? "_fp" : "");
    // GGML_MM_SKINNY_PROBE=2 on the generic tile: cached weights (every slice re-reads blocks 0/1; perf/kernel-perf-model.md
    // 2026-10-30, garbage output). PROBE=1 is q4_0-SoA-only; the constant is always set (the kernel reads it).
    static const int env_gen_probe = getenv("GGML_MM_SKINNY_PROBE") ? atoi(getenv("GGML_MM_SKINNY_PROBE")) : 0;
    const int gen_probe = (env_gen_probe >= 2 && env_gen_probe <= 11) ? env_gen_probe : 0;   // 9-11 = lever probes (half B copy / half accumulators / bit-trick q3_K dequant)   // 2 = cached weights, 3 = no per-k-step barriers, 4-8 = deletion arms (no MMA / no tile loads / no dequant / no A stores / no B staging)
    snprintf(name, 256, "%s%s%s_ne12=%d_r2=%d_r3=%d_bsp=%d%s%s%s_probe=%d%s", base, soa ? "_soa" : "", soa && gen_exact ? "_ex" : "", ne12, r2, r3, env_bsplit, iq4lut == 1 ? "_iq4lut=1" : iq4lut == 2 ? "_iq4lut=2" : iq4lut == 3 ? "_iq4lut=3" : iq4lut == 4 ? "_iq4lut=4" : iq4lut == 5 ? "_iq4lut=5" : iq4lut == 6 ? "_iq4lut=6" : q5k == 1 ? "_q5k=1" : "", kq2 == 1 ? "_kq2=1" : "", q6k == 1 ? "_q6k=1" : "", gen_probe, halfb ? "_hb=1" : "");
    if (ks > 1) {
        // GGML_MM_SKINNY_KS: the slice as a grid coordinate (FC_MUL_MM + 17, perf/splitk-single-op.md); unset = the unsplit tile
        snprintf(name + strlen(name), 256 - strlen(name), "_ks=%d", ks);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        if (ks > 1) {
            ggml_metal_cv_set_int16(cv, (int16_t) ks, FC_MUL_MM + 17);
        }
        ggml_metal_cv_set_bool (cv, soa, FC_MUL_MM + 6);
        ggml_metal_cv_set_int16(cv, (int16_t) gen_probe, FC_MUL_MM + 13);
        ggml_metal_cv_set_bool (cv, halfb, FC_MUL_MM + 15);   // GGML_MM_SKINNY_HALFB: B from the half activation copy
        if (soa && gen_exact) {
            ggml_metal_cv_set_bool(cv, true, FC_MUL_MM + 7);
        }
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) ne13, FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MM + 5);
        ggml_metal_cv_set_int16(cv, (int16_t) env_bsplit, FC_MUL_MM + 8);
        if (iq4lut) {
            ggml_metal_cv_set_int16(cv, (int16_t) iq4lut, FC_MUL_MM + 9);
        }
        if (q5k) {
            ggml_metal_cv_set_int16(cv, (int16_t) q5k, FC_MUL_MM + 10);
        }
        if (kq2) {
            ggml_metal_cv_set_int16(cv, (int16_t) kq2, FC_MUL_MM + 11);
        }
        if (q6k) {
            ggml_metal_cv_set_int16(cv, (int16_t) q6k, FC_MUL_MM + 12);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = 32;
    res.nr1  = n16 ? 16 : 8;
    res.nsg  = 2;
    res.smem = n16 ? 4096 + 2048 :
               (fp ? 8192 + 2048 : 4096 + 1024) + (iq4lut == 4 ? 2048 : 64);   // + the staged iq4_nl table (GGML_MM_SKINNY_IQ4LUT=1|4)

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_skinny_soa(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int ne12 = op->src[1]->ne[2];
    const int ne13 = op->src[1]->ne[3];
    const int r2   = ne12 / op->src[0]->ne[2];
    const int r3   = ne13 / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const char * src0_name = op->src[0]->type == GGML_TYPE_Q4_0_SOA ? "q4_0" : ggml_type_name(op->src[0]->type);
    // GGML_MM_SKINNY_BSPLIT=1|2: B stage over all 64 threads (2 = float4 loads); perf/skinny-tpr-bsplit.md
    static const int env_bsplit = getenv("GGML_MM_SKINNY_BSPLIT") ? atoi(getenv("GGML_MM_SKINNY_BSPLIT")) : 0;

    // GGML_MM_SKINNY_PROBE=1|2: no-dequant | cached-weights probe forms of the q4_0 SoA tile (exp/issue-probes; garbage output)
    static const int env_sk_probe = getenv("GGML_MM_SKINNY_PROBE") ? atoi(getenv("GGML_MM_SKINNY_PROBE")) : 0;

    snprintf(base, 256, "kernel_mul_mm_skinny_%s_soa_%s", src0_name, ggml_type_name(op->src[1]->type));
    static const int env_regpad = getenv("GGML_MM_REGPAD") ? atoi(getenv("GGML_MM_REGPAD")) : 0;   // register ladder (exp/issue-probes)
    snprintf(name, 256, "%s_ne12=%d_r2=%d_r3=%d_bsp=%d_probe=%d_rp=%d", base, ne12, r2, r3, env_bsplit, env_sk_probe, env_regpad);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) ne13, FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MM + 5);
        ggml_metal_cv_set_int16(cv, (int16_t) env_bsplit, FC_MUL_MM + 8);
        ggml_metal_cv_set_int16(cv, (int16_t) env_sk_probe, FC_MUL_MM + 13);
        ggml_metal_cv_set_int16(cv, (int16_t) env_regpad, FC_MUL_MM + 14);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    res.nr0  = 32;
    res.nr1  = 8;
    res.nsg  = 2;
    res.smem = 4096 + 1024;

    return res;
}

// Split-K forms of the q4_0 SoA skinny tile (GGML_MM_SKINNY_KS, perf/splitk-single-op.md): mode 1 = KS pairs of simdgroups in
// one threadgroup, mode 2 = the slice is a grid coordinate and kernel_mul_mm_splitk_combine sums the partials
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_skinny_soa_ks(ggml_metal_library_t lib, const ggml_tensor * op, int ks, int mode) {
    char base[256];
    char name[256];

    static const int env_bsplit = getenv("GGML_MM_SKINNY_BSPLIT") ? atoi(getenv("GGML_MM_SKINNY_BSPLIT")) : 0;

    snprintf(base, 256, "kernel_mul_mm_skinny_q4_0_soa_ks_%s", ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s_bsp=%d_ks=%d_ksm=%d", base, env_bsplit, ks, mode);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) env_bsplit, FC_MUL_MM + 8);
        ggml_metal_cv_set_int16(cv, (int16_t) ks,         FC_MUL_MM + 17);
        ggml_metal_cv_set_int16(cv, (int16_t) mode,       FC_MUL_MM + 18);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    res.nr0  = 32;
    res.nr1  = 8;
    res.nsg  = mode == 1 ? 2*ks : 2;
    res.smem = (4096 + 1024)*(mode == 1 ? ks : 1);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_splitk_combine(ggml_metal_library_t lib, int ks) {
    const char * base = "kernel_mul_mm_splitk_combine";
    char name[256];

    snprintf(name, 256, "%s_ks=%d", base, ks);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) ks, FC_MUL_MM + 17);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_skinny_soa_n16(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int ne12 = op->src[1]->ne[2];
    const int ne13 = op->src[1]->ne[3];
    const int r2   = ne12 / op->src[0]->ne[2];
    const int r3   = ne13 / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const char * src0_name = op->src[0]->type == GGML_TYPE_Q4_0_SOA ? "q4_0" : ggml_type_name(op->src[0]->type);
    snprintf(base, 256, "kernel_mul_mm_skinny_%s_soa_n16_%s", src0_name, ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s_ne12=%d_r2=%d_r3=%d", base, ne12, r2, r3);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) ne13, FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MM + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    res.nr0  = 32;
    res.nr1  = 16;
    res.nsg  = 2;
    res.smem = 4096 + 2048;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_nc(ggml_metal_library_t lib, const ggml_tensor * op, int nc) {
    char base[256];
    char name[256];

    const int ne12 = op->src[1]->ne[2];
    const int r2   = ne12 / op->src[0]->ne[2];
    const int r3   = op->src[1]->ne[3] / op->src[0]->ne[3];

    // diagnostic: simdgroups per threadgroup (fewer -> more TGs, better spread at small ne01)
    static const int env_nsg = getenv("GGML_MV_NC_NSG") ? atoi(getenv("GGML_MV_NC_NSG")) : 0;
    const int nsg = env_nsg > 0 ? env_nsg : 2;

    // v2 = base-pointer addressing, no live ax[]/yb[] arrays (no spill at nc3)
    static const int env_v2 = getenv("GGML_MV_NC_V2") ? atoi(getenv("GGML_MV_NC_V2")) : 0;

    // GGML_MV_NC_NR0=<n>: rows per simdgroup. Default 4 spills 80 B/thread at nc4; NR0=3 is
    // spill-free there (12 outputs/SG), measured offline with perf/agx-spill-probe.py against
    // the v2 map in toolchain-isa-probe.md. Only instantiated for nc4 (_nr1/_nr2/_nr3).
    static const int env_nr0 = getenv("GGML_MV_NC_NR0") ? atoi(getenv("GGML_MV_NC_NR0")) : 0;
    const int nr0 = (env_v2 && nc == 4 && env_nr0 >= 1 && env_nr0 <= 3) ? env_nr0 : 4;

    char nrsuf[16] = "";
    if (nr0 != 4) {
        snprintf(nrsuf, sizeof(nrsuf), "_nr%d", nr0);
    }
    snprintf(base, 256, "kernel_mul_mv_%s_%s_nc%d%s%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), nc, env_v2 ? "_v2" : "", nrsuf);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, ne12, r2, r3);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nc;
    res.nsg  = nsg;
    res.smem = 0;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repack_q4_0_di(ggml_metal_library_t lib) {
    const char * name = "kernel_repack_q4_0_di";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repack_q4_0_soa(ggml_metal_library_t lib) {
    const char * name = "kernel_repack_q4_0_soa";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w1(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w1";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w2(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w2";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w4_k2";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_k1(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w4_k1";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r2(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w4_r2";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r3(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w4_r3";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r2_scalar(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w4_r2_scalar";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r4kp(ggml_metal_library_t lib, int variant) {
    return ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r4kp_y(lib, variant, false);
}

// y32: the f32-activation twin (kernel *_y32, no per-op f32->f16 copy; perf/agx-backend-access.md) - v3 only
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w4_r4kp_y(ggml_metal_library_t lib, int variant, bool y32) {
    if (y32 && variant == 3) {
        const char * name = "kernel_mul_mv_q4_0_soa_w4_r4kp_v3_y32";
        auto res = ggml_metal_library_get_pipeline(lib, name);
        return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }
    // GGML_MV_SOA_W4_PROBE=ld|dq: the v3 kernel with the compute / the FMAs deleted (WRONG RESULTS,
    // perf-only ceiling probes, perf/agx-backend-access.md)
    static const char * env_probe = getenv("GGML_MV_SOA_W4_PROBE");
    const char * name = (variant == 3 && env_probe && env_probe[0] == 'l') ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v3_ldonly" :
                        (variant == 3 && env_probe && env_probe[0] == 'd') ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v3_dqonly" :
                        (variant == 3 && env_probe && env_probe[0] == 'w') ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v3_wtonly" :
                        variant == 5 ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v5" :
                        variant == 4 ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v4" :
                        variant == 3 ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v3" :
                        variant == 2 ? "kernel_mul_mv_q4_0_soa_w4_r4kp_v2" :
                                       "kernel_mul_mv_q4_0_soa_w4_r4kp";
    // GGML_MM_REGPAD=N: the register ladder on the width-4 kernel (FC_MUL_MM + 14, exp/issue-probes); every w4 pipeline sets it
    static const int env_regpad = getenv("GGML_MM_REGPAD") ? atoi(getenv("GGML_MM_REGPAD")) : 0;
    char pname[256]; snprintf(pname, 256, "%s_rp=%d", name, env_regpad);
    auto res = ggml_metal_library_get_pipeline(lib, pname);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) env_regpad, FC_MUL_MM + 14);
        res = ggml_metal_library_compile_pipeline(lib, name, pname, cv);
        ggml_metal_cv_free(cv);
    }
    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w3_r4kp(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mv_q4_0_soa_w3_r4kp_v3";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_ud_soa(ggml_metal_library_t lib, enum ggml_type type, int width, bool kq_form) {
    GGML_ASSERT(ggml_metal_is_ud_remaining_soa_type(type) && width == 1);
    char name[96];
    // GGML_MV_UD_W1_NA=2|4|8: the width-1 ILP probe (kernel *_soa_w1_na<N>, perf/agx-backend-access.md):
    // the kq body with N independent accumulator chains per row; f32 sum order changes, not byte-identical
    static const int env_na = getenv("GGML_MV_UD_W1_NA") ? atoi(getenv("GGML_MV_UD_W1_NA")) : 0;
    const enum ggml_type base = ggml_metal_soa_base_type(type);
    if (kq_form && (env_na == 2 || env_na == 4 || (env_na == 8 && base == GGML_TYPE_Q6_K))) {
        snprintf(name, sizeof(name), "kernel_mul_mv_%s_soa_w1_na%d", ggml_type_name(base), env_na);
    } else if (kq_form) {
        // the kq-SoA body at NC = 1 with f32 activations (perf/ud-remaining-quants.md width-1 A/B)
        snprintf(name, sizeof(name), "kernel_mul_mv_%s_soa_w1_v1", ggml_type_name(base));
    } else {
        snprintf(name, sizeof(name), "kernel_mul_mv_ud_%s_w%d", ggml_type_name(type), width);
    }
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repack_iq4_xs_soa(ggml_metal_library_t lib, bool halfs) {
    const char * name = halfs ? "kernel_repack_iq4_xs_soah" : "kernel_repack_iq4_xs_soa";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

// UD line (perf/ud-model.md step 6): iq4_xs width-4 SoA kernels, variant = GGML_MV_SOA_IQ4XS
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_iq4_xs_soa(ggml_metal_library_t lib, int width, int variant) {
    return ggml_metal_library_get_pipeline_mul_mv_iq4_xs_soa_y(lib, width, variant, false);
}

// y32: f32-activation twins exist for v5 at widths 3..5 (kernel *_y32)
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_iq4_xs_soa_y(ggml_metal_library_t lib, int width, int variant, bool y32) {
    char name[64];
    // widths 3 and 5 exist only for the two constant-table half-product forms (v2 exact, v5 half planar)
    const int v = width == 4 ? (variant < 1 ? 1 : variant > 6 ? 6 : variant) : (variant >= 5 ? 5 : 2);
    snprintf(name, sizeof(name), "kernel_mul_mv_iq4_xs_soa_w%d_v%d%s", width, v, (y32 && v == 5 && width >= 3 && width <= 5) ? "_y32" : "");
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repack_kq_soa(ggml_metal_library_t lib, enum ggml_type type, bool halfs) {
    char name[64];
    snprintf(name, sizeof(name), "kernel_repack_%s_soa%s", ggml_type_name(type), halfs ? "h" : "");
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

// width-1 readers for the stored SoA rows (IQ4_XS_SOA / Q4_K_SOA / Q5_K_SOA): 4 rows x 2 simdgroups, f32 y
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_kq_soa_w1(ggml_metal_library_t lib, enum ggml_type type, int width) {
    // GGML_MV_KQ_SOA_W1=0: the first (4-row, NC=1) q4_K width-1 body, kept for the A/B (step 14)
    static const int env_v = getenv("GGML_MV_KQ_SOA_W1") ? atoi(getenv("GGML_MV_KQ_SOA_W1")) : 1;
    char name[64];
    snprintf(name, sizeof(name), "kernel_mul_mv_%s_soa_w%d%s", ggml_type_name(ggml_metal_soa_base_type(type)), width,
             (type == GGML_TYPE_Q4_K_SOA && width == 1 && env_v == 0) ? "_v0" : "");
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_kq_soa(ggml_metal_library_t lib, enum ggml_type type, int width, int variant) {
    return ggml_metal_library_get_pipeline_mul_mv_kq_soa_y(lib, type, width, variant, false);
}

// y32: f32-activation twins (kernel *_y32) exist for the remaining formats at widths 2..8 and for q4_K/q5_K v2 at 3..5
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_kq_soa_y(ggml_metal_library_t lib, enum ggml_type type, int width, int variant, bool y32) {
    char name[64];
    // the remaining UD formats (iq4_nl/q3_K/q6_K/iq3_s) exist in one form: exact scale -> half, half product
    const bool ud_rem = type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ3_S;
    const int  v = ud_rem ? 1 : variant < 1 ? 1 : variant > 2 ? 2 : variant;
    const bool has_y32 = ud_rem ? (width >= 2 && width <= 8) : (v == 2 && width >= 3 && width <= 5);
    // width > 5 on a remaining format = column groups of the 4-column body (kernel *_w4cg_v1)
    if (ud_rem && width > 5) {
        snprintf(name, sizeof(name), "kernel_mul_mv_%s_soa_w4cg_v1%s", ggml_type_name(type), y32 ? "_y32" : "");
    } else {
        snprintf(name, sizeof(name), "kernel_mul_mv_%s_soa_w%d_v%d%s", ggml_type_name(type), width, v, (y32 && has_y32) ? "_y32" : "");
    }
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w7(ggml_metal_library_t lib, int rows) {
    const char * name = rows == 4 ? "kernel_mul_mv_q4_0_soa_w7_r4" :
                                    "kernel_mul_mv_q4_0_soa_w7_r2";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5(ggml_metal_library_t lib, int rows, bool hp) {
    return ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_y(lib, rows, hp, false);
}

// y32: the f32-activation twin of the pick's r4h form (kernel *_y32)
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_y(ggml_metal_library_t lib, int rows, bool hp, bool y32) {
    const char * name = (y32 && rows == 4 && hp) ? "kernel_mul_mv_q4_0_soa_w5_r4h_y32" :
                        rows == 4 ? (hp ? "kernel_mul_mv_q4_0_soa_w5_r4h" : "kernel_mul_mv_q4_0_soa_w5_r4") :
                                    (hp ? "kernel_mul_mv_q4_0_soa_w5_r2h" : "kernel_mul_mv_q4_0_soa_w5_r2");
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_qw(ggml_metal_library_t lib, int qw) {
    const char * name = qw == 4 ? "kernel_mul_mv_q4_0_soa_w5_r4hq4" :
                                  "kernel_mul_mv_q4_0_soa_w5_r4hq2";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w5_skh(ggml_metal_library_t lib, int variant) {
    const char * name = variant == 3 ? "kernel_mul_mv_q4_0_soa_w5_skh_r8cs" :
                        variant == 2 ? "kernel_mul_mv_q4_0_soa_w5_skh_r8rs" :
                                       "kernel_mul_mv_q4_0_soa_w5_skh_r6";
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q4_0_soa_w6(ggml_metal_library_t lib, int rows, bool hp) {
    const char * name = rows == 4 ? (hp ? "kernel_mul_mv_q4_0_soa_w6_r4h" : "kernel_mul_mv_q4_0_soa_w6_r4") :
                                    (hp ? "kernel_mul_mv_q4_0_soa_w6_r2h" : "kernel_mul_mv_q4_0_soa_w6_r2");
    auto res = ggml_metal_library_get_pipeline(lib, name);
    return res.pipeline ? res : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_ext(ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nxpsg, int r1ptg, int nr0, ggml_type tsrc1, bool di, int variant) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const int       ne12  = op->src[1]->ne[2];
    const int       r2    = ne12 / op->src[0]->ne[2];
    const int       r3    = op->src[1]->ne[3] / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    // stored q4_K tile scale: exact f32 d*sc by default (owner, 2026-09-06: "I want the exact version",
    // KLD-priced in weight-quant-kld.md); GGML_KQ_SOA_EXACT=0 reproduces upstream's half d/16 quotient
    static const bool kq_exact = !getenv("GGML_KQ_SOA_EXACT") || atoi(getenv("GGML_KQ_SOA_EXACT")) != 0;
    const bool kq_exact_here = kq_exact && tsrc0 == GGML_TYPE_Q4_K_SOA;

    snprintf(base, 256, "kernel_mul_mv_ext_%s%s_%s%s_r1_%d", ggml_type_name(tsrc0), di ? "_di" : "", ggml_type_name(tsrc1), variant == 2 ? "_ilp2" : variant == 3 ? "_v2" : variant == 4 ? "_hp" : variant == 5 ? "_w6" : "", r1ptg);
    snprintf(name, 256, "%s_nsg=%d_nxpsg=%d_nr0=%d_ne12=%d_r2=%d_r3=%d%s", base, nsg, nxpsg, nr0, ne12, r2, r3, kq_exact_here ? "_exact" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, nxpsg,          FC_MUL_MV + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);
        ggml_metal_cv_set_int16(cv, (int16_t) nr0,  FC_MUL_MV + 5);
        if (kq_exact_here) {
            ggml_metal_cv_set_bool(cv, true, FC_MUL_MM + 7);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm(ggml_metal_library_t lib, const ggml_tensor * op, ggml_type tsrc1_override) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    // tsrc1_override = GGML_TYPE_F16 when the op casts its activations into the f16 scratch (GGML_MM_F16B)
    const ggml_type tsrc1 = tsrc1_override != GGML_TYPE_COUNT ? tsrc1_override : op->src[1]->type;
    // stored SoA rows: the underlying type's tile with FC_mul_mm_soa (dequantize_soa_mm reads the row layout)
    const bool soa = ggml_metal_is_soa_type(tsrc0);
    const ggml_type tbase = ggml_metal_soa_base_type(tsrc0);

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;

    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;

    const bool has_tensor = ggml_metal_device_get_props(ggml_metal_library_get_device(lib))->has_tensor;

    const bool bc_out = has_tensor
        ? (op->ne[0] % NRA != 0 || op->ne[1] % NRB != 0)
        : (op->ne[0] % 64  != 0 || op->ne[1] % 32  != 0);

    GGML_ASSERT(op->src[1]->ne[2] <= INT16_MAX && op->src[1]->ne[3] <= INT16_MAX);
    const int16_t ne12 = (int16_t) op->src[1]->ne[2];
    const int16_t ne13 = (int16_t) op->src[1]->ne[3];
    const int16_t r2   = (int16_t) (ne12 / op->src[0]->ne[2]);
    const int16_t r3   = (int16_t) (ne13 / op->src[0]->ne[3]);

    // "=0" means off (was presence-based - README trap 2026-09-02); any other value means on
    static const bool acc_half = getenv("GGML_MM_ACC_HALF") != nullptr && atoi(getenv("GGML_MM_ACC_HALF")) != 0;
    static const bool n64_enabled = getenv("GGML_MM_N64") != nullptr && atoi(getenv("GGML_MM_N64")) != 0;
    // n64 K guard: the acch q4_0 tile measured a loss above K=6144 (mm-acch-n64.md); overridable for
    // the f32 K-quant tiles, whose dequant tax is larger (GGML_MM_N64_KMAX, default 6144)
    static const int n64_kmax = getenv("GGML_MM_N64_KMAX") ? atoi(getenv("GGML_MM_N64_KMAX")) : 6144;
    // (!bc_out: the f32 tile's bounds-checked store path would need 16 KiB of threadgroup memory)
    // the stored Q4_0_SOA file takes the same acch / n64 / f16-B tiles as the plain file: the tile body's
    // SoA reader (FC_mul_mm_soa) is dispatched on the block type, which these instantiations share
    // (perf/ud-model.md step 16 F: without this the stored file prefilled +13% on another lineage).
    // GGML_MM_SOA_ACCH=0 restores the old routing for an A/B.
    static const bool soa_acch = !getenv("GGML_MM_SOA_ACCH") || atoi(getenv("GGML_MM_SOA_ACCH")) != 0;
    const bool q40_like = tsrc0 == GGML_TYPE_Q4_0 || (soa_acch && tsrc0 == GGML_TYPE_Q4_0_SOA);
    const bool n64_shape = n64_enabled && (tsrc1 == GGML_TYPE_F32 || tsrc1 == GGML_TYPE_F16) && !has_tensor && !bc_inp && !bc_out && (tsrc0 != GGML_TYPE_Q4_0_SOA || soa_acch) &&
        op->ne[0] >= 4096 && op->ne[1] == 512 && op->src[0]->ne[0] <= n64_kmax &&
        op->ne[0] % 64 == 0;
    const bool n64 = n64_shape && acc_half && q40_like;
    // f32-accumulate 64-column tiles for the UD line's formats (and q4_0 without acch)
    static const bool n64_f32_enabled = !getenv("GGML_MM_N64_F32") || atoi(getenv("GGML_MM_N64_F32")) != 0;  // GGML_MM_N64_F32=0 = A/B off switch
    const bool n64_f32 = n64_f32_enabled && n64_shape && !(acc_half && q40_like) &&
        (tbase == GGML_TYPE_Q4_0 || tbase == GGML_TYPE_Q4_K || tbase == GGML_TYPE_Q5_K ||
         tbase == GGML_TYPE_Q6_K || tbase == GGML_TYPE_Q3_K || tbase == GGML_TYPE_IQ4_XS ||
         tbase == GGML_TYPE_IQ3_S || tbase == GGML_TYPE_IQ4_NL);
    if ((!soa || q40_like) && acc_half && q40_like && (tsrc1 == GGML_TYPE_F32 || tsrc1 == GGML_TYPE_F16) && !has_tensor) {
        snprintf(base, 256, n64 ? "kernel_mul_mm_acch_n64_q4_0_%s" : "kernel_mul_mm_acch_q4_0_%s", ggml_type_name(tsrc1));
        } else if (n64_f32) {
        snprintf(base, 256, "kernel_mul_mm_n64_%s_%s", ggml_type_name(tbase), ggml_type_name(tsrc1));
    } else {
        snprintf(base, 256, "kernel_mul_mm_%s_%s", ggml_type_name(tbase), ggml_type_name(tsrc1));
    }
    static const bool kq_exact = !getenv("GGML_KQ_SOA_EXACT") || atoi(getenv("GGML_KQ_SOA_EXACT")) != 0;   // default on (see the ext builder)
    const bool kq_exact_here = kq_exact && tsrc0 == GGML_TYPE_Q4_K_SOA;
    snprintf(name, 256, "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d_soa=%d%s",
             base, bc_inp, bc_out, ne12, ne13, r2, r3, soa, kq_exact_here ? "_exact" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);
        ggml_metal_cv_set_bool(cv, bc_out, FC_MUL_MM + 1);
        ggml_metal_cv_set_int16(cv, ne12,  FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, ne13,  FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, r2,    FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, r3,    FC_MUL_MM + 5);
        ggml_metal_cv_set_bool (cv, soa,   FC_MUL_MM + 6);
        if (kq_exact_here) {
            ggml_metal_cv_set_bool(cv, true, FC_MUL_MM + 7);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    if (has_tensor) {
        res.nr0 = NRA;
        res.nr1 = NRB;

        const size_t smem_a = NRA * N_MM_NK_TOTAL * sizeof(ggml_fp16_t);
        res.smem = smem_a;
    } else {
        res.nr0 = 64;
        res.nr1 = (n64 || n64_f32) ? 64 : 32;

        res.smem = n64 || n64_f32 || bc_out ? 8192 : (4096 + 2048);
    }

    res.nsg = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(ggml_metal_library_t lib, const ggml_tensor * op, bool di) {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const char * suffix = "";

    // use custom matrix x vector kernel
    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                if (ne00 < 32) {
                    nsg = 1;
                    nr0 = 32;
                    nr1 = 1;
                    suffix = "_short";
                } else {
                    nsg = std::min(4, (ne00 + 127) / 128);
                    nr0 = 2;
                    nr1 = 1;
                    smem = 32*sizeof(float)*nr0;
                    suffix = ne00 % 4 == 0 ? "_4" : "";
                }
            } break;
        case GGML_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case GGML_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
                if (di) {
                    suffix = "_di";
                }
            } break;
        case GGML_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case GGML_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case GGML_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case GGML_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case GGML_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case GGML_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case GGML_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case GGML_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        case GGML_TYPE_Q6_K:
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
            } break;
        case GGML_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;
            } break;
        case GGML_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;
            } break;
        case GGML_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;
            } break;
        case GGML_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;
            } break;
        case GGML_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;
            } break;
        case GGML_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;
            } break;
        case GGML_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;
            } break;
        case GGML_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        default:
            {
                GGML_LOG_ERROR("Asserting on type %d\n", (int) tsrc0);
                GGML_ABORT("not implemented");
            }
    };

    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);
    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, ne12, r2, r3);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_map0(ggml_metal_library_t lib, int ne02, int ne20) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mm_id_map0_ne20_%d", ne20);
    snprintf(name, 256, "%s_ne02=%d", base, ne02);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = (size_t) ne02*ne20*sizeof(uint16_t);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;

    snprintf(base, 256, "kernel_mul_mm_id_%s_%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1));
    snprintf(name, 256, "%s_bci=%d", base, bc_inp);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 8192;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_id(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const char * suffix = "";

        // use custom matrix x vector kernel
    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                nsg = std::min(4, (ne00 + 127) / 128);
                nr0 = 2;
                nr1 = 1;
                smem = 32*sizeof(float)*nr0;
                suffix = ne00 % 4 == 0 ? "_4" : "";
            } break;
        case GGML_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case GGML_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case GGML_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case GGML_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case GGML_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case GGML_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case GGML_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case GGML_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case GGML_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case GGML_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        case GGML_TYPE_Q6_K:
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
            } break;
        case GGML_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;
            } break;
        case GGML_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;
            } break;
        case GGML_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;
            } break;
        case GGML_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;
            } break;
        case GGML_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;
            } break;
        case GGML_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;
            } break;
        case GGML_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;
            } break;
        case GGML_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        default:
            {
                GGML_LOG_ERROR("Asserting on type %d\n", (int)op->src[2]->type);
                GGML_ABORT("not implemented");
            }
    };

    snprintf(base, 256, "kernel_mul_mv_id_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_1(op->src[0]));
    GGML_ASSERT(op->src[0]->nb[0] == ggml_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_argmax_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argsort(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGSORT);

    char base[256];
    char name[256];

    ggml_sort_order order = (ggml_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argsort_merge(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGSORT);

    char base[256];
    char name[256];

    ggml_sort_order order = (ggml_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_fwht(ggml_metal_library_t lib, int n) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_fwht_f32_%d", n);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

// note: reuse the argsort kernel for top_k
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    // note: the top_k kernel is always descending order
    ggml_sort_order order = GGML_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_merge(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    ggml_sort_order order = GGML_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

// fork: streaming top-k pipelines (kmax = 16 or 32 register slots per thread)
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_stream(ggml_metal_library_t lib, const ggml_tensor * op, int kmax, bool merge) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_stream%s_%s_%s_k%d", merge ? "_merge" : "", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), kmax);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_pad(
        ggml_metal_library_t lib,
        const struct ggml_tensor * op,
        bool    has_mask,
        bool    has_kvoff,
        int32_t ncpsg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_pad");

    snprintf(name, 256, "%s_mask=%d_ncpsg=%d%s",
            base,
            has_mask,
            ncpsg, has_kvoff ? "_kvo=1" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_PAD + 0);
        ggml_metal_cv_set_bool(cv, has_kvoff, FC_FLASH_ATTN_EXT_PAD + 6);
        //ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_PAD + 1);
        //ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_PAD + 2);
        //ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_PAD + 3);

        //ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_PAD + 20);
        //ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_PAD + 21);
        //ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_PAD + 22);
        //ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_PAD + 23);
        //ggml_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_PAD + 24);
        ggml_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_PAD + 25);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_blk(
        ggml_metal_library_t lib,
        const struct ggml_tensor * op,
        bool    has_kvlen,
        int32_t nqptg,
        int32_t ncpsg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_blk");

    snprintf(name, 256, "%s_nqptg=%d_ncpsg=%d%s",
            base,
            nqptg,
            ncpsg, has_kvlen ? "_kvl=1" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        //ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_BLK + 0);
        //ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_BLK + 1);
        //ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_BLK + 2);
        //ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_BLK + 3);

        //ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_BLK + 20);
        //ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_BLK + 21);
        //ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_BLK + 22);
        //ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_BLK + 23);
        ggml_metal_cv_set_bool(cv, has_kvlen, FC_FLASH_ATTN_EXT_BLK + 5);

        ggml_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_BLK + 24);
        ggml_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_BLK + 25);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

// GGML_FA_Q16=1: the 16-row query tile of the transposed-Q f16 kernel for prefill-sized query batches
// (perf/fa-long-context.md); "=0" off
// GGML_FA_TR: the TR form of the Turbo4 batched FA kernel (perf/ud-model.md step 16); 0 = off
int ggml_metal_flash_attn_ext_tr(const ggml_tensor * op) {
    static const int fa_tr = getenv("GGML_FA_TR") != nullptr ? atoi(getenv("GGML_FA_TR")) : 0;
    static const bool fa_acc_half = getenv("GGML_FA_ACC_HALF") != nullptr;
    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];
    if (fa_tr > 0 && !fa_acc_half && op->src[1]->type == GGML_TYPE_TURBO4_0 && op->src[2]->type == GGML_TYPE_TURBO4_0 && dk == dv && (dk == 128 || dk == 256)) {
        return fa_tr;
    }
    return 0;
}

bool ggml_metal_flash_attn_ext_q16(const ggml_tensor * op, int32_t gqa_heads) {
    static const bool fa_q16 = getenv("GGML_FA_Q16") != nullptr && atoi(getenv("GGML_FA_Q16")) != 0;
    static const bool fa_qt  = getenv("GGML_FA_QT")  != nullptr && atoi(getenv("GGML_FA_QT"))  != 0;
    static const bool fa_acc_half = getenv("GGML_FA_ACC_HALF") != nullptr; // presence-based, as the FA getter reads it
    if (!fa_q16 || !fa_qt || fa_acc_half) {
        return false;
    }
    // the Turbo4 TR form has the same 16-row tile (perf/ud-model.md step 16)
    const bool tr16 = ggml_metal_flash_attn_ext_tr(op) > 0 && op->src[1]->type == GGML_TYPE_TURBO4_0;
    if (!tr16 && !(op->src[1]->type == GGML_TYPE_F16 && op->src[2]->type == GGML_TYPE_F16)) {
        return false;
    }
    // pays from ~32K cache entries up (-12..-16% at 48K, -21% at 96K), flat at 24K, +7% at 8K: the 16-row
    // tile halves the cache stream per query, which is the bound only at long context
    static const int fa_q16_kvmin = getenv("GGML_FA_Q16_KVMIN") != nullptr ? atoi(getenv("GGML_FA_Q16_KVMIN")) : 32768;
    // dk 72 (the ViT head, perf/vision/vit-fa-dk72.md): GGML_FA_Q16_DK72=1 takes the 16-row tile at every length (prefill only)
    static const bool fa_q16_dk72 = getenv("GGML_FA_Q16_DK72") != nullptr && atoi(getenv("GGML_FA_Q16_DK72")) != 0;
    if (fa_q16_dk72 && op->src[0]->ne[0] == 72 && op->src[2]->ne[0] == 72 && !tr16) {
        return op->src[0]->ne[1] >= 32;
    }
    if (op->src[0]->ne[0] != 256 || op->src[2]->ne[0] != 256 || op->src[1]->ne[1] <= fa_q16_kvmin) {
        return false;
    }
    if (op->src[0]->ne[1] >= 32) {
        return true; // prefill-sized query batches
    }
    // decode: the Turbo4 TR form packs the GQA rows (ne01 x gqa_heads) into 16-row threadgroups when
    // GGML_FA_Q16_DEC=1 - each dequantized K/V tile then feeds two query tiles (perf/ud-model.md step 16 B)
    static const bool fa_q16_dec = getenv("GGML_FA_Q16_DEC") != nullptr && atoi(getenv("GGML_FA_Q16_DEC")) != 0;
    return fa_q16_dec && tr16 && op->src[0]->ne[1]*gqa_heads >= 16;
}

// GGML_FA_Q32 (exp/fa-prefill-200k, perf/fa-prefill-200k.md): the 32-row prefill tile of the Turbo4 TR form - the O-resident
// 16-row tile at Q = 32, each dequantized K/V tile feeding four query tiles. Prefill-sized query batches (gqah 1) above
// GGML_FA_Q32_KVMIN (default 32768), in the line's class (TR 9 -> qt32wo, TR 7 -> qtn32o); needs the Q16 route on
bool ggml_metal_flash_attn_ext_q32(const ggml_tensor * op, int32_t gqa_heads) {
    static const int fa_q32 = getenv("GGML_FA_Q32") != nullptr ? atoi(getenv("GGML_FA_Q32")) : 0;
    if (fa_q32 <= 0 || gqa_heads != 1 || op->src[0]->ne[1] < 32 || op->src[1]->type != GGML_TYPE_TURBO4_0) {
        return false;
    }
    const int fa_tr = ggml_metal_flash_attn_ext_tr(op);
    if (!(fa_tr == 9 || fa_tr == 7) || !ggml_metal_flash_attn_ext_q16(op, gqa_heads)) {
        return false;
    }
    static const int fa_q32_kvmin = getenv("GGML_FA_Q32_KVMIN") != nullptr ? atoi(getenv("GGML_FA_Q32_KVMIN")) : 32768;
    return op->src[1]->ne[1] > fa_q32_kvmin;
}

// GGML_FA_Q24: the 24-row decode tile of the Turbo4 TR form (perf/longctx-inventory-sep15.md): the GQA route's
// query rows x heads (4 x 6) in one threadgroup, each dequantized K/V tile feeding three query tiles, O
// register-resident. 1 = staged pair table (qtl4w24), 2 = constant table (qt24w); "=0" off.
// GGML_FA_Q24_KVMIN gates it to caches of at least that many entries (default 0 = every length).
int ggml_metal_flash_attn_ext_q24(const ggml_tensor * op, int32_t gqa_heads) {
    static const int fa_q24 = getenv("GGML_FA_Q24") != nullptr ? atoi(getenv("GGML_FA_Q24")) : 0;
    static const int fa_q24_kvmin = getenv("GGML_FA_Q24_KVMIN") != nullptr ? atoi(getenv("GGML_FA_Q24_KVMIN")) : 0;
    // the tile exists in two numerics classes and must stay in the line's: TR 9 (qtl4w, the byte-identical staged
    // table: UD line) and TR 7 (qtnw, the TRN folded-norm form: the Q4_0 line); other TR forms keep the 8-row route
    // (2026-09-16: the q4 line's sha moved because the tile answered TR 7 with the TR 9 numerics)
    const int tr = ggml_metal_flash_attn_ext_tr(op);
    if (fa_q24 <= 0 || !(tr == 9 || tr == 7)) {
        return 0;
    }
    if (op->src[0]->ne[0] != 256 || op->src[2]->ne[0] != 256) {
        return 0;
    }
    // GGML_FA_Q24_ROWS: 0 (default) = the width-4 shape only (ne01 x gqa_heads == 24, one full tile); N > 0 = every
    // GQA shape of at least N rows takes 24-row tiles, ceil-divided (width 3 = 18 rows in one tile instead of three
    // 8-row threadgroups streaming the split each; width 5 = 24 + 6, width 6 = 24 + 12 instead of four / five) - the
    // row guards pad the last tile, so a row's arithmetic does not depend on which tile it sits in
    static const int fa_q24_rows = getenv("GGML_FA_Q24_ROWS") != nullptr ? atoi(getenv("GGML_FA_Q24_ROWS")) : 0;
    const int rows = (int) op->src[0]->ne[1]*gqa_heads;
    if (gqa_heads <= 1 || (fa_q24_rows > 0 ? rows < fa_q24_rows : rows != 24) || op->src[1]->ne[1] < fa_q24_kvmin) {
        return 0;
    }
    return fa_q24;
}

// GGML_FA_NWG_MAX: the split-K width cap of the batched FA kernels (default 32 = one partial per reduce lane;
// up to 64, where the reduce sums two partials per lane - the 24-row tile's grid needs it)
int ggml_metal_flash_attn_ext_nwg_max(void) {
    static const int fa_nwg_max = getenv("GGML_FA_NWG_MAX") != nullptr ? std::max(1, std::min(64, atoi(getenv("GGML_FA_NWG_MAX")))) : 32;
    return fa_nwg_max;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_kvlen,
        bool    has_kvoff,
        int32_t nsg,
        int32_t nwg,
        int32_t gqa_heads,
        int32_t nqptg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const int32_t ns10 = op->src[1]->nb[1]/op->src[1]->nb[0];
    const int32_t ns20 = op->src[2]->nb[1]/op->src[2]->nb[0];

    // do bounds checks for the mask?
    const bool bc_mask = op->src[3] && (op->src[3]->ne[1] % 8 != 0);

    if (op->src[1]->type != op->src[2]->type) {
        // mixed K/V types (TurboQuant asymmetric pairs) encode both types in the name
        snprintf(base, 256, "kernel_%s_k%s_v%s_dk%d_dv%d",
                "flash_attn_ext",
                ggml_type_name(op->src[1]->type),
                ggml_type_name(op->src[2]->type),
                dk,
                dv);
    } else {
        snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d",
                "flash_attn_ext",
                ggml_type_name(op->src[1]->type),
                dk,
                dv);
    }

    // decode stays on the vec path (GGML_FA_VEC_MAX), so this reaches prefill/large-batch only
    static const bool fa_acc_half = getenv("GGML_FA_ACC_HALF") != nullptr;
    if (fa_acc_half && op->src[1]->type == GGML_TYPE_F16 && op->src[2]->type == GGML_TYPE_F16 && dk == dv && (dk == 128 || dk == 256)) {
        snprintf(base, 256, "kernel_flash_attn_ext_acch_f16_dk%d_dv%d", dk, dv);
        static bool logged = false;
        if (!logged) {
            GGML_LOG_INFO("%s: FA half-accumulate engaged (dk=%d)\n", __func__, dk);
            logged = true;
        }
    }

    // transposed-Q QK form for the f16 mm kernel (perf/ud-model.md step 9); "=0" means off
    static const bool fa_qt = getenv("GGML_FA_QT") != nullptr && atoi(getenv("GGML_FA_QT")) != 0;
    // dk 72 = the Qwen3-VL vision encoder head (perf/vision/vit-fa-dk72.md); GGML_FA_QT_DK72=0 keeps the generic kernel there
    static const bool fa_qt_dk72 = getenv("GGML_FA_QT_DK72") == nullptr || atoi(getenv("GGML_FA_QT_DK72")) != 0;
    if (fa_qt && !fa_acc_half && op->src[1]->type == GGML_TYPE_F16 && op->src[2]->type == GGML_TYPE_F16 && dk == dv && (dk == 128 || dk == 256 || (dk == 72 && fa_qt_dk72))) {
        snprintf(base, 256, "kernel_flash_attn_ext_qt_f16_dk%d_dv%d", dk, dv);
    }
    if (ggml_metal_flash_attn_ext_q16(op, gqa_heads)) {
        snprintf(base, 256, "kernel_flash_attn_ext_qt16_f16_dk%d_dv%d", dk, dv);
    }
    // TR form for the Turbo4 cache (perf/ud-model.md step 16): the transposed-Q form with the K/V tiles
    // dequantized into the simdgroup matrices by their owning lanes; "=0" off
    // GGML_FA_TR=1: pair table in constant memory (byte-identical); 2: staged in threadgroup memory (qtl, byte-identical);
    // 3: qtl with the V loop unrolled 4; 4: half table = the vec kernel's numerics (qth, NOT byte-identical); 5: qth unroll 4;
    // 6: TRN - norms folded out of the dequant, applied per key tile to the score tile (qtn, NOT byte-identical, step 16 C);
    // 7: TRN + 8-byte loads per two tiles (qtnw, qtnw16 at Q16); 8: TRN + one load per chunk and shuffles (qtns, refuted);
    // 9: the byte-identical qtl4 with the 8-byte loads (qtl4w) (step 16 D); "=0" off
    const int fa_tr = ggml_metal_flash_attn_ext_tr(op);
    if (fa_tr > 0) {
        const char * form = fa_tr == 2 ? "qtl" : fa_tr == 3 ? "qtl4" : fa_tr == 4 ? "qth" : fa_tr == 5 ? "qth4" : fa_tr == 6 ? "qtn" : fa_tr == 7 ? "qtnw" : fa_tr == 8 ? "qtns" : fa_tr == 9 ? "qtl4w" : "qt";
        if (ggml_metal_flash_attn_ext_q16(op, gqa_heads)) {
            form = fa_tr == 7 ? "qtnw16" : (fa_tr == 6 || fa_tr == 8) ? "qtn16" : (fa_tr == 4 || fa_tr == 5) ? "qth16" : fa_tr == 9 ? "qt16w" : "qt16"; // the 16-row tile: constant or half table (no scratch for the staged one)
        }
        // GGML_FA_Q16_OR (exp/fa-prefill-200k, perf/fa-prefill-200k.md): the prefill 16-row tile with the O accumulator
        // register-resident instead of the per-chunk O scratch round trip. 1 = qt16wo (qt16w + OR: constant table, V unroll 2,
        // the pure OR delta), 2 = qtl4w16o (the decode probe's staged-table form, V unroll 4) - TR 9 class; on TR 7 (q4 line)
        // either value takes qtnw16o, that class's O-resident tile. Prefill-sized query batches only; "=0" off
        static const int fa_q16_or = getenv("GGML_FA_Q16_OR") != nullptr ? atoi(getenv("GGML_FA_Q16_OR")) : 0;
        if (fa_q16_or > 0 && (fa_tr == 9 || fa_tr == 7) && op->src[0]->ne[1] >= 32 && ggml_metal_flash_attn_ext_q16(op, gqa_heads)) {
            // TR 7 (the q4 line's folded-norm class): the decode probe's qtnw16o is that class's O-resident 16-row tile
            form = fa_tr == 7 ? "qtnw16o" : fa_q16_or == 2 ? "qtl4w16o" : "qt16wo";
        }
        if (nqptg == 32) {
            // GGML_FA_Q32: the 32-row prefill tile in the line's class (the host sizes its threadgroup memory without O scratch)
            form = fa_tr == 7 ? "qtn32o" : "qt32wo";
        }
        const int q24 = (nqptg == 24 || nqptg == 16) ? ggml_metal_flash_attn_ext_q24(op, gqa_heads) : 0;
        if (q24 > 0 && nqptg == 24) {
            // the 24-row decode tile in the line's numerics class: TR 7 -> qtnw24 (TRN), TR 9 -> qtl4w24 (staged
            // float table) or qt24w (constant table, GGML_FA_Q24=2)
            form = fa_tr == 7 ? "qtnw24" : q24 == 2 ? "qt24w" : "qtl4w24";
        } else if (q24 > 0) {
            // the 16-row O-resident tile of the mixed dispatch (GGML_FA_Q24_REM=16 / GGML_FA_Q24_TILE=16), same classes
            form = fa_tr == 7 ? "qtnw16o" : "qtl4w16o";
        }
        snprintf(base, 256, "kernel_flash_attn_ext_%s_turbo4_dk%d_dv%d", form, dk, dv);
    }
    // QT form only: Q^T tiles held in registers across the KV loop (perf/fa-long-context.md); "=0" off
    static const int fa_qr = getenv("GGML_FA_QR") != nullptr ? atoi(getenv("GGML_FA_QR")) : 0; // Q^T tiles in registers
    // the prefill route (nwg 1) turns K/V-stream-bound above ~64K cache entries and the register head's
    // spill then costs more than the shared loads save (+15% at 96K, -7% at 24K); decode (nwg > 1) gains at
    // every length (perf/fa-long-context.md). GGML_FA_QR_KVMAX overrides the prefill cutoff.
    static const int fa_qr_kvmax = getenv("GGML_FA_QR_KVMAX") != nullptr ? atoi(getenv("GGML_FA_QR_KVMAX")) : 65536;
    const bool qr_len_ok = nwg > 1 || op->src[1]->ne[1] <= fa_qr_kvmax;
    int qr = (fa_qr > 0 && qr_len_ok && strstr(base, "_qt") != nullptr) ? std::min(fa_qr, dk/8) : 0;
    // dk 72 (the ViT head): the register head costs here (qr 8: +4%, qr 9: +1% vs qr 0 per call, perf/vision/vit-fa-dk72.md);
    // GGML_FA_QR_DK72 sets it separately from the LLM's GGML_FA_QR, default 0
    static const int fa_qr_dk72 = getenv("GGML_FA_QR_DK72") != nullptr ? atoi(getenv("GGML_FA_QR_DK72")) : 0;
    if (dk == 72 && strstr(base, "_qt") != nullptr) {
        qr = std::min(fa_qr_dk72, dk/8);
    }
    // the 24-row tile's register head is its own knob (three query tiles per dim tile): GGML_FA_Q24_QR
    static const int fa_q24_qr = getenv("GGML_FA_Q24_QR") != nullptr ? atoi(getenv("GGML_FA_Q24_QR")) : -1;
    if (fa_q24_qr >= 0 && (nqptg == 24 || nqptg == 16) && ggml_metal_flash_attn_ext_q24(op, gqa_heads) > 0) {
        qr = std::min(fa_q24_qr, dk/8);
    }

    // exp/turbo4-plane ceiling probe (perf/kv-layout.md): GGML_FA_T4_PROBE=1 runs the Turbo4 tile kernels with the
    // norm-plane layout's load stream over the stored bytes (garbage output, timing only)
    static const bool fa_t4probe_env = getenv("GGML_FA_T4_PROBE") != nullptr && atoi(getenv("GGML_FA_T4_PROBE")) > 0;
    const bool t4probe = fa_t4probe_env && op->src[1]->type == GGML_TYPE_TURBO4_0 && op->src[2]->type == GGML_TYPE_TURBO4_0;

    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d_kvpad=%d_bcm=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d_gqah=%d%s%s%s%s%s",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            bc_mask,
            ns10,
            ns20,
            nsg, nwg, gqa_heads, qr ? "_qr=" : "", qr ? std::to_string(qr).c_str() : "", has_kvlen ? "_kvl=1" : "", has_kvoff ? "_kvo=1" : "", t4probe ? "_t4p=1" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    {
        static const bool fa_debug = getenv("GGML_FA_DEBUG") != nullptr;
        if (fa_debug) {
            static std::set<std::string> seen;
            if (seen.insert(name).second) fprintf(stderr, "fa-route: %s\n", name);
        }
    }
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, qr, FC_FLASH_ATTN_EXT + 25);
        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT + 3);
        ggml_metal_cv_set_bool(cv, has_kvpad, FC_FLASH_ATTN_EXT + 4);
        ggml_metal_cv_set_bool(cv, has_kvlen, FC_FLASH_ATTN_EXT + 5);
        ggml_metal_cv_set_bool(cv, has_kvoff, FC_FLASH_ATTN_EXT + 6);
        ggml_metal_cv_set_bool(cv, t4probe,   FC_FLASH_ATTN_EXT + 7);

        ggml_metal_cv_set_bool(cv, bc_mask, FC_FLASH_ATTN_EXT + 10);

        ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT + 20);
        ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT + 21);
        ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT + 22);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT + 23);
        ggml_metal_cv_set_int32(cv, gqa_heads, FC_FLASH_ATTN_EXT + 24);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_kvlen,
        bool    has_kvoff,
        int32_t nsg,
        int32_t nwg,
        int32_t nq) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const int32_t ns10 = op->src[1]->nb[1]/op->src[1]->nb[0];
    const int32_t ns20 = op->src[2]->nb[1]/op->src[2]->nb[0];

    if (op->src[1]->type != op->src[2]->type) {
        // mixed K/V types (TurboQuant asymmetric pairs) encode both types in the name
        snprintf(base, 256, "kernel_%s_k%s_v%s_dk%d_dv%d",
                "flash_attn_ext_vec",
                ggml_type_name(op->src[1]->type),
                ggml_type_name(op->src[2]->type),
                dk,
                dv);
    } else {
        snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d",
                "flash_attn_ext_vec",
                ggml_type_name(op->src[1]->type),
                dk,
                dv);
    }

    snprintf(name, 256, "%s_mask=%d_sink=%d_bias=%d_scap=%d_kvpad=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d_nq=%d%s%s",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            ns10,
            ns20,
            nsg, nwg, nq, has_kvlen ? "_kvl=1" : "", has_kvoff ? "_kvo=1" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_VEC + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_VEC + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_VEC + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_VEC + 3);
        ggml_metal_cv_set_bool(cv, has_kvpad, FC_FLASH_ATTN_EXT_VEC + 4);
        ggml_metal_cv_set_bool(cv, has_kvlen, FC_FLASH_ATTN_EXT_VEC + 5);
        ggml_metal_cv_set_bool(cv, has_kvoff, FC_FLASH_ATTN_EXT_VEC + 6);

        ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_VEC + 20);
        ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_VEC + 21);
        ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_VEC + 22);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_VEC + 23);
        ggml_metal_cv_set_int32(cv, nq,   FC_FLASH_ATTN_EXT_VEC + 24);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t dv,
        int32_t nwg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_flash_attn_ext_vec_reduce");
    snprintf(name, 256, "%s_dv=%d_nwg=%d", base, dv, nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, dv,  FC_FLASH_ATTN_EXT_VEC_REDUCE + 0);
        ggml_metal_cv_set_int32(cv, nwg, FC_FLASH_ATTN_EXT_VEC_REDUCE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;

    GGML_UNUSED(op);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin(ggml_metal_library_t lib, const ggml_tensor * op, int32_t n_fuse) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_ADD: op_num = 0; break;
        case GGML_OP_SUB: op_num = 1; break;
        case GGML_OP_MUL: op_num = 2; break;
        case GGML_OP_DIV: op_num = 3; break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t1_str = ggml_type_name(op->src[1]->type);
    const char * t_str  = ggml_type_name(op->type);

    const bool is_c4 = (op->src[0]->ne[0] % 4 == 0) && (op->src[1]->ne[0] % 4 == 0);

    const bool is_cb = op->src[0]->ne[0] != op->src[1]->ne[0];
    const bool is_rb = ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && (ggml_nrows(op->src[1]) == 1) && ggml_nelements(op) < 65536;

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s%s", t0_str, t1_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_nf=%d_rb=%d_cb=%d", base, op_num, n_fuse, is_rb, is_cb);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, n_fuse, FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, is_rb,  FC_BIN + 2);
        ggml_metal_cv_set_bool (cv, is_cb,  FC_BIN + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_rb;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin_one(ggml_metal_library_t lib, ggml_op op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op) {
        case GGML_OP_ADD: op_num = 0; break;
        case GGML_OP_SUB: op_num = 1; break;
        case GGML_OP_MUL: op_num = 2; break;
        case GGML_OP_DIV: op_num = 3; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s", "f32", "f32", "f32");
    snprintf(name, 256, "%s_op=%d_nf=%d", base, op_num, 1);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, 1,      FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, false,  FC_BIN + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_l2_norm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_L2_NORM);

    char base[256];
    char name[256];

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    snprintf(base, 256, "kernel_l2_norm_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.c4   = is_c4;
    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_group_norm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_GROUP_NORM);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_group_norm_f32");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm(ggml_metal_library_t lib, const ggml_tensor * op, int n_fuse) {
    assert(op->op == GGML_OP_NORM || op->op == GGML_OP_RMS_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    switch (op->op) {
        case GGML_OP_NORM:
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_norm_f32%s", suffix);         break;
                case 2: snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
                case 3: snprintf(base, 256, "kernel_norm_mul_add_f32%s", suffix); break;
                default: GGML_ABORT("fatal error");
            } break;
        case GGML_OP_RMS_NORM:
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_rms_norm_f32%s", suffix);         break;
                case 2: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix);     break;
                case 3: snprintf(base, 256, "kernel_rms_norm_mul_add_f32%s", suffix); break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rope(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ROPE || op->op == GGML_OP_ROPE_BACK);

    const bool is_back = op->op == GGML_OP_ROPE_BACK;

    char base[256];
    char name[256];

    const int mode = ((const int32_t *) op->op_params)[2];

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_neox) {
        snprintf(base, 256, "kernel_rope_neox_%s", ggml_type_name(op->src[0]->type));
    } else if ((is_mrope || is_imrope) && !is_vision) {
        GGML_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        snprintf(base, 256, "kernel_rope_multi_%s", ggml_type_name(op->src[0]->type));
    } else if (is_vision) {
        GGML_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        snprintf(base, 256, "kernel_rope_vision_%s", ggml_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_rope_norm_%s", ggml_type_name(op->src[0]->type));
    }

    snprintf(name, 256, "%s_imrope=%d_is_back=%d", base, is_imrope ? 1 : 0, is_back ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, is_imrope, FC_ROPE + 0);
        ggml_metal_cv_set_bool(cv, is_back,   FC_ROPE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_im2col(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_IM2COL);

    GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;
    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    char base[256];
    char name[256];

    if (KH*KW <= 1024) {
        snprintf(base, 256, "kernel_im2col_%s", ggml_type_name(op->type));
    } else {
        snprintf(base, 256, "kernel_im2col_ext_%s", ggml_type_name(op->type));
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_transpose_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_TRANSPOSE_1D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_1d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_col2im_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_COL2IM_1D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_col2im_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_snake(ggml_metal_library_t lib, enum ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_snake_%s", ggml_type_name(type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_transpose_2d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_TRANSPOSE_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_2d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d_dw(ggml_metal_library_t lib, const ggml_tensor * op, bool tiled) {
    assert(op->op == GGML_OP_CONV_2D_DW);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_dw%s_%s_%s",
             tiled ? "_tiled" : "",
             ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_3d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_3D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_3d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_upscale(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_UPSCALE);

    char base[256];
    char name[256];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    const bool antialias = (mode_flags & GGML_SCALE_FLAG_ANTIALIAS);

    if (mode == GGML_SCALE_MODE_BILINEAR) {
        snprintf(base, 256, "kernel_upscale_bilinear_%s", ggml_type_name(op->src[0]->type));
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        snprintf(base, 256, "kernel_upscale_bicubic_%s", ggml_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_upscale_nearest_%s", ggml_type_name(op->src[0]->type));
    }
    snprintf(name, 256, "%s_aa=%d", base, antialias);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, antialias, FC_UPSCALE + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_roll(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ROLL);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_roll_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_turbo_wht(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TURBO_WHT);
    GGML_UNUSED(op);

    const char * name = "kernel_turbo_wht";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (res.pipeline) {
        return res;
    }

    return ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD);

    char base[256];
    char name[256];

    // note: this is slower
    //const bool is_c4 = op->src[0]->ne[0] % 4 == 0 && op->ne[0] % 4 == 0;
    const bool is_c4 = false;

    snprintf(base, 256, "kernel_pad_%s%s", ggml_type_name(op->src[0]->type), is_c4 ? "_4" : "");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (res.pipeline) {
        return res;
    }

    res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);

    res.c4 = is_c4;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad_reflect_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD_REFLECT_1D);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pad_reflect_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_arange(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARANGE);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_arange_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_timestep_embedding(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TIMESTEP_EMBEDDING);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_timestep_embedding_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_opt_step_adamw(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OPT_STEP_ADAMW);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_adamw_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_opt_step_sgd(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OPT_STEP_SGD);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_sgd_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_silu_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SILU_BACK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_silu_back_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_memset(ggml_metal_library_t lib, const ggml_tensor *  op) {
    GGML_ASSERT(op->type == GGML_TYPE_I64);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_memset_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_count_equal(ggml_metal_library_t lib, const ggml_tensor *  op) {
    assert(op->op == GGML_OP_COUNT_EQUAL);

    GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    GGML_ASSERT(op->src[0]->type == op->src[1]->type);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type == GGML_TYPE_I64);

    // note: the kernel only supports i32 output due to metal atomic add only supporting atomic_int
    GGML_ASSERT(ggml_nelements(op->src[0]) < (1LL << 31));

    char base[256];
    char name[256];

    int nsg = 1;
    while (32*nsg < ne00 && nsg < 32) {
        nsg *= 2;
    }

    snprintf(base, 256, "kernel_count_equal_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_COUNT_EQUAL + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32 * sizeof(int32_t);
    res.nsg  = nsg;

    return res;
}
