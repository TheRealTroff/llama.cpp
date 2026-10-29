#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) { fprintf(stderr, "%s\n", what); exit(1); }
}

static void emit(NSDictionary * value) {
    NSError * error = nil;
    NSData * data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:&error];
    check(data != nil, "JSON encoding failed");
    fwrite(data.bytes, 1, data.length, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

struct ring_data {
    id<MTLBuffer> buffer;
    std::vector<uint32_t> order;
    uint32_t stride;
};

static ring_data make_ring(id<MTLDevice> device, uint64_t bytes, uint32_t slot, uint32_t seed) {
    check(slot >= 4 && slot % 4 == 0 && bytes % slot == 0, "Invalid ring geometry");
    check(bytes >= slot && bytes <= 256ULL*1024*1024, "Ring must fit in 256 MiB");
    ring_data ring;
    ring.stride = slot / 4;
    ring.order.resize(bytes / slot);
    std::iota(ring.order.begin(), ring.order.end(), 0u);
    std::mt19937 rng(seed);
    std::shuffle(ring.order.begin(), ring.order.end(), rng);
    ring.buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    check(ring.buffer != nil, "Ring allocation failed");
    memset(ring.buffer.contents, 0, bytes);
    auto * words = (uint32_t *) ring.buffer.contents;
    for (size_t i = 0; i < ring.order.size(); ++i) {
        words[ring.order[i]*ring.stride] = ring.order[(i + 1) % ring.order.size()]*ring.stride;
    }
    return ring;
}

static uint32_t lcg_advance(uint32_t x, uint32_t n) {
    uint32_t m = 1664525u, a = 1013904223u, rm = 1, ra = 0;
    while (n) {
        if (n & 1) { rm *= m; ra = ra*m + a; }
        a *= m + 1;
        m *= m;
        n >>= 1;
    }
    return rm*x + ra;
}

struct times {
    double gpu_ns;
    double cpu_ns;
};

static times dispatch(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                      id<MTLBuffer> ring, id<MTLBuffer> starts, id<MTLBuffer> output,
                      uint32_t steps, uint32_t lanes, uint32_t groups) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:ring offset:0 atIndex:0];
    [enc setBuffer:starts offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:&steps length:sizeof(steps) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    [enc endEncoding];
    auto begin = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    auto end = std::chrono::steady_clock::now();
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "Metal command failed: %s\n", cb.error.description.UTF8String);
        exit(1);
    }
    const double gpu_ns = (cb.GPUEndTime - cb.GPUStartTime)*1e9;
    check(cb.GPUStartTime > 0 && gpu_ns > 0, "Missing GPU timestamps");
    return {gpu_ns, std::chrono::duration<double, std::nano>(end - begin).count()};
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        check(argc == 3, "usage: dependent-loads <metallib> <plan.json>");
        NSError * error = nil;
        NSData * json = [NSData dataWithContentsOfFile:@(argv[2])];
        check(json != nil, "Cannot read plan");
        NSDictionary * plan = [NSJSONSerialization JSONObjectWithData:json options:0 error:&error];
        check([plan isKindOfClass:[NSDictionary class]] && [plan[@"cases"] isKindOfClass:[NSArray class]], "Invalid plan");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        check(device != nil, "No Metal device; the sandbox may hide it");
        check([device.name isEqualToString:@"Apple M4 Pro"], "This experiment is scoped to Apple M4 Pro");
        id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        if (!lib) { fprintf(stderr, "%s\n", error.description.UTF8String); return 1; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        std::map<std::string, ring_data> rings;
        emit(@{@"kind": @"metadata", @"device": device.name,
               @"os": NSProcessInfo.processInfo.operatingSystemVersionString,
               @"timestamp": @([[NSDate date] timeIntervalSince1970]),
               @"max_threadgroup_memory": @(device.maxThreadgroupMemoryLength)});
        for (NSDictionary * item in plan[@"cases"]) {
            @autoreleasepool {
                NSString * name = item[@"kernel"];
                const uint32_t chains = [item[@"chains"] unsignedIntValue];
                check(chains == 1 || chains == 2 || chains == 4 || chains == 8, "Invalid chains");
                const bool memory = [name hasPrefix:@"chase"];
                check([name isEqualToString:[NSString stringWithFormat:@"%s%u", memory ? "chase" : "alu", chains]], "Kernel/chain mismatch");
                const uint32_t steps = [item[@"steps"] unsignedIntValue];
                const uint32_t prime = [item[@"prime_steps"] unsignedIntValue];
                const uint32_t lanes = [item[@"lanes"] unsignedIntValue];
                const uint32_t groups = [item[@"groups"] unsignedIntValue];
                const uint64_t bytes = [item[@"bytes"] unsignedLongLongValue];
                const uint32_t slot = [item[@"slot_bytes"] unsignedIntValue];
                const uint32_t seed = [item[@"seed"] unsignedIntValue];
                check(steps <= 4194304 && prime <= 4194304, "Too many dependent steps");
                check(lanes >= 1 && lanes <= 64 && groups >= 1 && groups <= 2048, "Invalid dispatch");
                check(uint64_t(steps)*lanes*groups*chains <= 1000000000ULL, "Too much work per dispatch");
                const std::string rk = std::to_string(bytes) + ":" + std::to_string(slot) + ":" + std::to_string(seed);
                if (!rings.count(rk)) { rings.emplace(rk, make_ring(device, bytes, slot, seed)); }
                auto & ring = rings.at(rk);
                const std::string pk = name.UTF8String;
                if (!pipelines.count(pk)) {
                    id<MTLFunction> function = [lib newFunctionWithName:name];
                    check(function != nil, "Missing kernel");
                    id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:function error:&error];
                    if (!pipe) { fprintf(stderr, "%s\n", error.description.UTF8String); return 1; }
                    pipelines.emplace(pk, pipe);
                    emit(@{@"kind": @"pipeline", @"kernel": name,
                           @"thread_execution_width": @(pipe.threadExecutionWidth),
                           @"max_threads": @(pipe.maxTotalThreadsPerThreadgroup),
                           @"static_threadgroup_memory": @(pipe.staticThreadgroupMemoryLength)});
                }
                const uint64_t count = uint64_t(lanes)*groups*chains;
                check(count <= ring.order.size(), "More chains than ring slots");
                id<MTLBuffer> starts = [device newBufferWithLength:count*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> output = [device newBufferWithLength:count*4 options:MTLResourceStorageModeShared];
                check(starts && output, "Output allocation failed");
                auto * initial = (uint32_t *) starts.contents;
                std::vector<uint32_t> expected(count);
                for (uint64_t i = 0; i < count; ++i) {
                    // Spread chain starts around the cycle instead of letting them follow adjacent nodes.
                    const uint64_t pos = i*ring.order.size()/count;
                    initial[i] = ring.order[pos]*ring.stride;
                    expected[i] = memory ? ring.order[(pos + steps) % ring.order.size()]*ring.stride : lcg_advance(initial[i], steps);
                }
                const auto pipe = pipelines.at(pk);
                if (prime) { dispatch(queue, pipe, ring.buffer, starts, output, prime, lanes, groups); }
                bool capture = [item[@"capture"] isKindOfClass:[NSString class]];
                if (capture) {
                    MTLCaptureDescriptor * cd = [MTLCaptureDescriptor new];
                    cd.captureObject = queue;
                    cd.destination = MTLCaptureDestinationGPUTraceDocument;
                    cd.outputURL = [NSURL fileURLWithPath:item[@"capture"]];
                    bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:cd error:&error];
                    if (!ok) { fprintf(stderr, "%s\n", error.description.UTF8String); return 1; }
                }
                const times t = dispatch(queue, pipe, ring.buffer, starts, output, steps, lanes, groups);
                if (capture) { [[MTLCaptureManager sharedCaptureManager] stopCapture]; }
                const auto * actual = (uint32_t *) output.contents;
                for (uint64_t i = 0; i < count; ++i) {
                    if (actual[i] != expected[i]) {
                        fprintf(stderr, "%s: output %llu got %u expected %u\n", name.UTF8String, i, actual[i], expected[i]);
                        return 1;
                    }
                }
                NSMutableDictionary * row = [item mutableCopy];
                row[@"kind"] = @"measurement";
                row[@"gpu_ns"] = @(t.gpu_ns);
                row[@"cpu_commit_wait_ns"] = @(t.cpu_ns);
                row[@"validated_outputs"] = @(count);
                row[@"loads"] = @(memory ? count*steps : 0);
                row[@"captured"] = @(capture);
                row[@"unique_slots"] = @(std::min<uint64_t>(ring.order.size(), count*steps));
                row[@"timestamp"] = @([[NSDate date] timeIntervalSince1970]);
                emit(row);
            }
        }
    }
    return 0;
}
