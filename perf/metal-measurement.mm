#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "ggml-metal-impl.h"

static void check(bool ok, const char * message) {
    if (!ok) { fprintf(stderr, "%s\n", message); exit(1); }
}
static void emit(NSDictionary * row) {
    NSData * data = [NSJSONSerialization dataWithJSONObject:row options:NSJSONWritingSortedKeys error:nil];
    fwrite(data.bytes, 1, data.length, stdout); fputc('\n', stdout); fflush(stdout);
}
static uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
struct tensors {
    int m, k, nb;
    id<MTLBuffer> a, b;
    id<MTLBuffer> output[2];
    std::vector<int32_t> block_sums;
};
static tensors make_tensors(id<MTLDevice> d, int m, int k) {
    check(m > 0 && m <= 17408 && m % 32 == 0 && k > 0 && k <= 17408 && k % 64 == 0, "Invalid shape");
    tensors t; t.m=m; t.k=k; t.nb=k/32;
    t.a=[d newBufferWithLength:size_t(m)*t.nb*18 options:MTLResourceStorageModeShared];
    t.b=[d newBufferWithLength:size_t(k)*8*4 options:MTLResourceStorageModeShared];
    for (int i=0;i<2;++i) { t.output[i]=[d newBufferWithLength:size_t(m)*8*4 options:MTLResourceStorageModeShared]; }
    check(t.a && t.b && t.output[0] && t.output[1], "Buffer allocation failed");
    t.block_sums.resize(size_t(m)*t.nb*8);
    for (int row=0; row<m; ++row) {
        char * base=(char *)t.a.contents + size_t(row)*t.nb*18;
        auto * scales=(_Float16 *)base; auto * packs=(uint32_t *)(base+2*t.nb);
        for (int block=0; block<t.nb; ++block) {
            int scale=1+(mix(row*503u+block*103u+17)&3); scales[block]=(_Float16)(scale/16.0f);
            int qs[32];
            for (int word=0; word<4; ++word) {
                uint32_t packed=mix(row*100003u+block*31u+word+271828u); packs[4*block+word]=packed;
                for (int j=0; j<8; ++j) { qs[8*word+j]=int((packed>>(4*j))&15)-8; }
            }
            for (int col=0; col<8; ++col) {
                int sum=0;
                for (int j=0; j<32; ++j) { sum += qs[j]*scale*((j*(col+1)+3*col)%7-3); }
                t.block_sums[(size_t(row)*t.nb+block)*8+col]=sum;
            }
        }
    }
    for (int col=0; col<8; ++col) for (int i=0; i<k; ++i) {
        ((float *)t.b.contents)[size_t(col)*k+i]=((i%32*(col+1)+3*col)%7-3)/8.0f;
    }
    return t;
}
static std::vector<float> expected(const tensors & t, uint32_t mask) {
    std::vector<float> result(size_t(t.m)*8);
    for (int row=0; row<t.m; ++row) for (int col=0; col<8; ++col) {
        int32_t sum=0;
        for (int block=0; block<t.nb; ++block) { sum += t.block_sums[(size_t(row)*t.nb+(block&mask))*8+col]; }
        result[size_t(col)*t.m+row]=sum/128.0f;
    }
    return result;
}

struct arm {
    bool arithmetic, window;
    uint32_t mask, steps;
    int pad, dispatches;
    id<MTLComputePipelineState> pipeline;
    std::vector<float> truth;
};
static uint32_t advance(uint32_t x,uint32_t n) {
    uint32_t m=1664525u,a=1013904223u,rm=1,ra=0;
    while (n) { if (n&1) { rm*=m; ra=ra*m+a; } a*=m+1; m*=m; n>>=1; }
    return rm*x+ra;
}
static arm prepare_arm(id<MTLDevice> device,id<MTLLibrary> lib,const tensors & t,NSDictionary * config) {
    arm a={}; NSError * error=nil;
    NSString * name=config[@"kernel"] ?: @"skinny_window";
    NSString * abi=config[@"abi"];
    if (!abi) {
        if ([name isEqualToString:@"measurement_alu"]) { abi=@"arithmetic"; }
        else if ([name isEqualToString:@"skinny_window"]) { abi=@"window"; }
        else if ([name isEqualToString:@"kernel_mul_mm_skinny_q4_0_soa_f32"]) { abi=@"skinny"; }
    }
    a.arithmetic=[abi isEqualToString:@"arithmetic"];
    a.window=[abi isEqualToString:@"window"];
    check(a.arithmetic || a.window || [abi isEqualToString:@"skinny"],"Unsupported kernel ABI");
    int window=[config[@"window"] intValue];
    check(window==0 || (window>=2 && window<=t.nb && (window&(window-1))==0),"Invalid address window");
    a.mask=window ? window-1 : UINT32_MAX;
    a.pad=[config[@"pad"] intValue]; a.steps=[config[@"steps"] unsignedIntValue];
    a.dispatches=config[@"dispatches"] ? [config[@"dispatches"] intValue] : 1;
    check(a.pad>=0 && a.pad<=24576 && a.pad%256==0 && a.steps<=1000000 && a.dispatches>=1 && a.dispatches<=4,"Invalid arm");
    check(a.window || window==0,"Window is only supported by the diagnostic kernel");
    id<MTLFunction> fn;
    if (a.arithmetic) {
        fn=[lib newFunctionWithName:name];
    } else {
        MTLFunctionConstantValues * cv=[MTLFunctionConstantValues new];
        for (int index : {702,703,704,705,708,713,714}) {
            int16_t value=index==708 ? 2 : (index==713 || index==714) ? 0 : 1;
            [cv setConstantValue:&value type:MTLDataTypeShort atIndex:index];
        }
        fn=[lib newFunctionWithName:name constantValues:cv error:&error];
        a.truth=expected(t,a.mask);
    }
    check(fn!=nil,error ? error.description.UTF8String : "Missing function");
    a.pipeline=[device newComputePipelineStateWithFunction:fn error:&error];
    check(a.pipeline!=nil,error ? error.description.UTF8String : "Pipeline failed");
    emit(@{@"kind":@"pipeline",@"kernel":name,@"config":config,@"execution_width":@(a.pipeline.threadExecutionWidth),@"static_smem":@(a.pipeline.staticThreadgroupMemoryLength)});
    return a;
}
static id<MTLCommandBuffer> encode(id<MTLCommandQueue> queue,const tensors & t,const arm & a,int slot) {
    ggml_metal_kargs_mul_mm args={};
    args.ne00=t.k; args.ne02=1; args.nb01=t.nb*18; args.nb02=args.nb03=args.nb01*t.m;
    args.ne12=1; args.nb10=4; args.nb11=t.k*4; args.nb12=args.nb13=t.k*8*4;
    args.ne0=t.m; args.ne1=8; args.r2=args.r3=1;
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    for (int i=0;i<a.dispatches;++i) {
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:a.pipeline];
        if (a.arithmetic) {
            [enc setBuffer:t.output[slot] offset:0 atIndex:0];
            [enc setBytes:&a.steps length:sizeof(a.steps) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        } else {
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:t.a offset:0 atIndex:1]; [enc setBuffer:t.b offset:0 atIndex:2];
            [enc setBuffer:t.output[slot] offset:0 atIndex:3];
            if (a.window) { [enc setBytes:&a.mask length:sizeof(a.mask) atIndex:4]; }
            [enc setThreadgroupMemoryLength:5120+a.pad atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1,t.m/32,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [enc endEncoding];
    }
    return cb;
}
static void validate(const tensors & t,const arm & a,int slot) {
    if (a.arithmetic) {
        auto * actual=(uint32_t *)t.output[slot].contents;
        for (uint32_t i=0;i<32;++i) { check(actual[i]==advance(i+1,a.steps),"Arithmetic output mismatch"); }
    } else {
        auto * actual=(float *)t.output[slot].contents;
        for (size_t i=0;i<a.truth.size();++i) {
            if (actual[i]!=a.truth[i]) { fprintf(stderr,"Output %zu: got %g expected %g\n",i,actual[i],a.truth[i]); exit(1); }
        }
    }
}
struct observation { int packet,index,label,slot; bool conditioning; double start,end; };
static double packet(id<MTLCommandQueue> queue,const tensors & t,const arm (&arms)[2],
                     NSString * order,int flip,int conditioning,int packet_id,std::vector<observation> * output) {
    const std::string labels=order.UTF8String;
    check(labels.size()>=2 && labels.size()<=64 && labels.size()%2==0,"Invalid packet size");
    check(conditioning>=0 && conditioning*2<(int)labels.size(),"Invalid conditioning prefix");
    std::vector<id<MTLCommandBuffer>> commands; commands.reserve(labels.size());
    for (size_t i=0;i<labels.size();++i) {
        check(labels[i]=='A' || labels[i]=='B',"Invalid arm label");
        if (i%2) { check(labels[i]!=labels[i-1],"Each pair must contain both arms"); }
        int arm_id=labels[i]-'A'; commands.push_back(encode(queue,t,arms[arm_id],flip));
    }
    for (auto cb:commands) { [cb commit]; }
    [commands.back() waitUntilCompleted];
    for (size_t i=0;i<commands.size();++i) {
        auto cb=commands[i];
        check(cb.status==MTLCommandBufferStatusCompleted,cb.error ? cb.error.description.UTF8String : "Dispatch failed");
        check(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime,"Missing GPU timestamps");
        if (output) { output->push_back({packet_id,(int)i,labels[i]-'A',flip,(int)i<2*conditioning,cb.GPUStartTime,cb.GPUEndTime}); }
    }
    validate(t,arms[labels.back()-'A'],flip);
    return (commands.back().GPUEndTime-commands.front().GPUStartTime)*1e9;
}
int main(int argc,char ** argv) {
    @autoreleasepool {
        check(argc==3,"usage: metal-measurement metallib plan.json");
        NSDictionary * plan=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@(argv[2])] options:0 error:nil];
        check([plan[@"arms"] count]==2 && [plan[@"packets"] count]>=1 && [plan[@"packets"] count]<=64,"Invalid plan");
        auto before=std::chrono::steady_clock::now();
        id<MTLDevice> device=MTLCreateSystemDefaultDevice(); check(device && [device.name isEqualToString:@"Apple M4 Pro"],"M4 Pro unavailable");
        NSError * error=nil; id<MTLLibrary> lib=[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        check(lib!=nil,error ? error.description.UTF8String : "Missing library");
        id<MTLCommandQueue> queue=[device newCommandQueue];
        tensors t=make_tensors(device,[plan[@"m"] intValue],[plan[@"k"] intValue]);
        arm arms[2]={prepare_arm(device,lib,t,plan[@"arms"][0]),prepare_arm(device,lib,t,plan[@"arms"][1])};
        t.block_sums.clear(); t.block_sums.shrink_to_fit();
        for (int slot=0;slot<2;++slot) { std::fill_n((uint32_t *)t.output[slot].contents,t.output[slot].length/4,0x7fc00000u); }
        for (int slot=0;slot<2;++slot) for (const auto & a:arms) {
            std::fill_n((uint32_t *)t.output[slot].contents,t.output[slot].length/4,0x7fc00000u);
            auto cb=encode(queue,t,a,slot); [cb commit]; [cb waitUntilCompleted];
            check(cb.status==MTLCommandBufferStatusCompleted,"Preflight dispatch failed"); validate(t,a,slot);
        }
        std::vector<observation> observations; observations.reserve([plan[@"packets"] count]*64);
        double prep=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count();
        emit(@{@"kind":@"prepared",@"device":device.name,@"os":NSProcessInfo.processInfo.operatingSystemVersionString,
               @"preparation_ms":@(prep),@"cpu_reference_builds":@2,@"weight_buffers":@1,@"output_buffers":@2,@"preflight_checks":@4});
        double warm_ms=[plan[@"warm_ms"] doubleValue]; check(warm_ms>=0 && warm_ms<=1000,"Invalid warm duration");
        double warmed=0; int warm_packets=0;
        while (warmed<warm_ms*1e6) { @autoreleasepool {
            warmed+=packet(queue,t,arms,@"ABBAABBAABBAABBAABBAABBAABBAABBA",warm_packets%2,0,-1,nullptr); ++warm_packets;
        }}
        bool capture=[plan[@"capture"] isKindOfClass:[NSString class]];
        if (capture) {
            MTLCaptureDescriptor * cd=[MTLCaptureDescriptor new]; cd.captureObject=queue;
            cd.destination=MTLCaptureDestinationGPUTraceDocument; cd.outputURL=[NSURL fileURLWithPath:plan[@"capture"]];
            check([[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:cd error:&error],error ? error.description.UTF8String : "Capture failed");
        }
        int index=0;
        for (NSDictionary * row in plan[@"packets"]) { @autoreleasepool {
            packet(queue,t,arms,row[@"order"],[row[@"output_flip"] boolValue],[row[@"conditioning_pairs"] intValue],index++,&observations);
        }}
        if (capture) { [[MTLCaptureManager sharedCaptureManager] stopCapture]; }
        double previous=0;
        for (const auto & row:observations) {
            emit(@{@"kind":@"measurement",@"packet":@(row.packet),@"index":@(row.index),@"label":row.label ? @"B" : @"A",@"slot":@(row.slot),
                   @"conditioning":@(row.conditioning),@"gpu_ns":@((row.end-row.start)*1e9),@"gpu_start":@(row.start),@"gpu_end":@(row.end),
                   @"gap_ns":@(previous ? (row.start-previous)*1e9 : 0),@"logical_dispatches":@(arms[row.label].dispatches)});
            previous=row.end;
        }
        emit(@{@"kind":@"complete",@"captured":@(capture),@"measurements":@(observations.size()),@"warm_packets":@(warm_packets),@"warm_gpu_ms":@(warmed/1e6),
               @"validated_packets":@(index),@"validation":@"both arms and slots before warmup; last writer after every packet"});
    }
}
