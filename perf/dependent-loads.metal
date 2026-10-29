#include <metal_stdlib>
using namespace metal;

struct chase_args {
    uint steps;
};

template <uint C, bool MEMORY>
inline void run_chain(device const uint * links, device const uint * starts,
                      device uint * output, constant chase_args & args, uint tid) {
    uint p[C];
    #pragma unroll
    for (uint c = 0; c < C; ++c) {
        p[c] = starts[tid*C + c];
    }
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < args.steps; ++i) {
        #pragma unroll
        for (uint c = 0; c < C; ++c) {
            if (MEMORY) {
                p[c] = links[p[c]];
            } else {
                p[c] = p[c]*1664525u + 1013904223u;
            }
        }
    }
    #pragma unroll
    for (uint c = 0; c < C; ++c) {
        output[tid*C + c] = p[c];
    }
}

#define ENTRY(NAME, C, MEMORY) \
kernel void NAME(device const uint * links [[buffer(0)]], \
                 device const uint * starts [[buffer(1)]], \
                 device uint * output [[buffer(2)]], \
                 constant chase_args & args [[buffer(3)]], \
                 uint tid [[thread_position_in_grid]]) { \
    run_chain<C, MEMORY>(links, starts, output, args, tid); \
}

ENTRY(chase1, 1, true)
ENTRY(chase2, 2, true)
ENTRY(chase4, 4, true)
ENTRY(chase8, 8, true)
ENTRY(alu1, 1, false)
ENTRY(alu2, 2, false)
ENTRY(alu4, 4, false)
ENTRY(alu8, 8, false)
