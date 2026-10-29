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
    id<MTLBuffer> a, other, b, c, scratch;
    std::vector<int32_t> block_sums;
};
static tensors make_tensors(id<MTLDevice> d, int m, int k) {
    check(m > 0 && m <= 17408 && m % 32 == 0 && k > 0 && k <= 17408 && k % 64 == 0, "Invalid shape");
    tensors t; t.m=m; t.k=k; t.nb=k/32;
    t.a=[d newBufferWithLength:size_t(m)*t.nb*18 options:MTLResourceStorageModeShared];
    t.other=[d newBufferWithLength:t.a.length options:MTLResourceStorageModeShared];
    t.b=[d newBufferWithLength:size_t(k)*8*4 options:MTLResourceStorageModeShared];
    t.c=[d newBufferWithLength:size_t(m)*8*4 options:MTLResourceStorageModeShared];
    t.scratch=[d newBufferWithLength:1024*4 options:MTLResourceStorageModeShared];
    check(t.a && t.other && t.b && t.c && t.scratch, "Buffer allocation failed");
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
    memcpy(t.other.contents,t.a.contents,t.a.length);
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
static id<MTLComputePipelineState> pipeline(id<MTLDevice> d,id<MTLLibrary> lib,NSString * name,int probe) {
    NSError * error=nil;
    MTLFunctionConstantValues * cv=[MTLFunctionConstantValues new];
    for (int index : {702,703,704,705,708,713,714}) {
        int16_t value=index==708 ? 2 : index==713 ? probe : index==714 ? 0 : 1;
        [cv setConstantValue:&value type:MTLDataTypeShort atIndex:index];
    }
    id<MTLFunction> fn=[name isEqualToString:@"state_alu"] ? [lib newFunctionWithName:name] : [lib newFunctionWithName:name constantValues:cv error:&error];
    check(fn != nil, error ? error.description.UTF8String : "Missing function");
    MTLComputePipelineDescriptor * desc=[MTLComputePipelineDescriptor new]; desc.computeFunction=fn;
    desc.label=[NSString stringWithFormat:@"%@_probe%d",name,probe];
    id<MTLComputePipelineState> p=[d newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
    check(p != nil,error ? error.description.UTF8String : "Pipeline failed");
    emit(@{@"kind":@"pipeline",@"name":name,@"probe":@(probe),@"execution_width":@(p.threadExecutionWidth),@"static_smem":@(p.staticThreadgroupMemoryLength)});
    return p;
}
static id<MTLCommandBuffer> encode(id<MTLCommandQueue> q,id<MTLComputePipelineState> p,const tensors & t,
                                 uint32_t mask,int pad,bool other,bool alu,bool window) {
    ggml_metal_kargs_mul_mm args={};
    args.ne00=t.k; args.ne02=1; args.nb01=t.nb*18; args.nb02=args.nb03=args.nb01*t.m;
    args.ne12=1; args.nb10=4; args.nb11=t.k*4; args.nb12=args.nb13=t.k*8*4;
    args.ne0=t.m; args.ne1=8; args.r2=args.r3=1;
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    if (alu) {
        [enc setBuffer:t.scratch offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    } else {
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:other ? t.other : t.a offset:0 atIndex:1];
        [enc setBuffer:t.b offset:0 atIndex:2]; [enc setBuffer:t.c offset:0 atIndex:3];
        if (window) { [enc setBytes:&mask length:sizeof(mask) atIndex:4]; }
        [enc setThreadgroupMemoryLength:5120+pad atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,t.m/32,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    }
    [enc endEncoding]; return cb;
}
static double elapsed(id<MTLCommandBuffer> cb) {
    check(cb.status==MTLCommandBufferStatusCompleted,cb.error ? cb.error.description.UTF8String : "Dispatch failed");
    double ns=(cb.GPUEndTime-cb.GPUStartTime)*1e9; check(ns>0 && cb.GPUStartTime>0,"Missing GPU timestamps");
    return ns;
}
static double dispatch(id<MTLCommandQueue> q,id<MTLComputePipelineState> p,const tensors & t,
                       uint32_t mask,int pad,bool other,bool alu,bool window) {
    auto cb=encode(q,p,t,mask,pad,other,alu,window);
    [cb commit]; [cb waitUntilCompleted]; return elapsed(cb);
}
int main(int argc,char ** argv) {
    @autoreleasepool {
        check(argc==3,"usage: skinny-footprint metallib plan.json");
        NSDictionary * plan=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@(argv[2])] options:0 error:nil];
        check([plan[@"cases"] isKindOfClass:[NSArray class]],"Invalid plan");
        id<MTLDevice> d=MTLCreateSystemDefaultDevice(); check(d && [d.name isEqualToString:@"Apple M4 Pro"],"M4 Pro unavailable");
        NSError * error=nil; id<MTLLibrary> lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        check(lib!=nil,error ? error.description.UTF8String : "Library unavailable");
        id<MTLCommandQueue> queue=[d newCommandQueue];
        std::map<std::string,id<MTLComputePipelineState>> pipelines;
        std::map<std::string,tensors> buffers;
        emit(@{@"kind":@"metadata",@"device":d.name,@"os":NSProcessInfo.processInfo.operatingSystemVersionString});
        for (NSDictionary * item in plan[@"cases"]) { @autoreleasepool {
            int m=[item[@"m"] intValue], k=[item[@"k"] intValue], w=[item[@"window"] intValue];
            int pad=[item[@"pad"] intValue], probe=[item[@"probe"] intValue];
            check(pad>=0 && pad<=24576 && pad%256==0,"Invalid padding");
            check(w==0 || (w>=2 && w<=k/32 && (w&(w-1))==0),"Invalid address window");
            NSString * name=item[@"kernel"] ?: @"skinny_window"; bool window=[name isEqualToString:@"skinny_window"];
            check(window || [name isEqualToString:@"kernel_mul_mm_skinny_q4_0_soa_f32"],"Unexpected kernel");
            check(!window || probe==0,"Window diagnostic requires normal dequantization");
            std::string key=std::to_string(m)+":"+std::to_string(k);
            if (!buffers.count(key)) { buffers.emplace(key,make_tensors(d,m,k)); }
            auto & t=buffers.at(key);
            uint32_t mask=w ? w-1 : UINT32_MAX;
            if (!window) { mask=probe==2 ? 1 : UINT32_MAX; check(probe==0 || probe==2,"Unsupported production probe"); }
            auto truth=expected(t,mask);
            std::string pk=std::string(name.UTF8String)+":"+std::to_string(probe);
            if (!pipelines.count(pk)) { pipelines[pk]=pipeline(d,lib,name,probe); }
            auto p=pipelines.at(pk);
            NSString * warm=item[@"warm"] ?: @"other";
            if ([warm isEqualToString:@"alu"] && !pipelines.count("alu")) { pipelines["alu"]=pipeline(d,lib,@"state_alu",0); }
            int idle=[item[@"idle_ms"] intValue]; check(idle>=0 && idle<=1000,"Invalid idle period");
            std::this_thread::sleep_for(std::chrono::milliseconds(idle));
            double warm_ns=[item[@"warm_ms"] doubleValue]*1e6; check(warm_ns>=0 && warm_ns<=500e6,"Invalid warmup");
            double warmed=0;
            while (warmed<warm_ns && ![warm isEqualToString:@"none"]) {
                bool alu=[warm isEqualToString:@"alu"];
                warmed+=dispatch(queue,alu ? pipelines.at("alu") : p,t,mask,0,[warm isEqualToString:@"other"],alu,window);
            }
            int primes=[item[@"prime"] intValue], samples=[item[@"samples"] intValue];
            check(primes>=0 && primes<=64 && samples>=1 && samples<=64,"Invalid repetition counts");
            for (int i=0;i<primes;++i) { dispatch(queue,p,t,mask,pad,false,false,window); }
            bool capture=[item[@"capture"] isKindOfClass:[NSString class]];
            if (capture) {
                MTLCaptureDescriptor * cd=[MTLCaptureDescriptor new]; cd.captureObject=queue;
                cd.destination=MTLCaptureDestinationGPUTraceDocument; cd.outputURL=[NSURL fileURLWithPath:item[@"capture"]];
                check([[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:cd error:&error],error ? error.description.UTF8String : "Capture failed");
            }
            NSMutableArray * values=[NSMutableArray new];
            NSMutableArray * gaps=[NSMutableArray new];
            bool queued=[item[@"queued"] boolValue];
            auto validate=[&]() {
                auto * got=(float *)t.c.contents;
                for (size_t i=0;i<truth.size();++i) {
                    if (got[i]!=truth[i]) { fprintf(stderr,"%s output %zu got %g expected %g\n",[item[@"id"] UTF8String],i,got[i],truth[i]); exit(1); }
                }
            };
            if (queued) {
                std::vector<id<MTLCommandBuffer>> commands;
                for (int i=0;i<samples;++i) { commands.push_back(encode(queue,p,t,mask,pad,false,false,window)); }
                for (auto cb:commands) { [cb commit]; }
                [commands.back() waitUntilCompleted];
                for (int i=0;i<samples;++i) {
                    [values addObject:@(elapsed(commands[i]))];
                    if (i) { [gaps addObject:@((commands[i].GPUStartTime-commands[i-1].GPUEndTime)*1e9)]; }
                }
                validate();
            } else {
                for (int sample=0;sample<samples;++sample) {
                    [values addObject:@(dispatch(queue,p,t,mask,pad,false,false,window))]; validate();
                }
            }
            if (capture) { [[MTLCaptureManager sharedCaptureManager] stopCapture]; }
            NSMutableDictionary * row=[item mutableCopy]; row[@"kind"]=@"measurement";
            row[@"gpu_ns"]=values; row[@"captured"]=@(capture); row[@"validated_output_elements"]=@(truth.size());
            row[@"validation_checks"]=@(queued ? 1 : samples); row[@"inter_command_gaps_ns"]=gaps;
            row[@"logical_weight_bytes"]=@(size_t(m)*t.nb*18);
            row[@"active_weight_bytes"]=@(size_t(m)*(window ? (w ? w : t.nb) : (probe==2 ? 2 : t.nb))*18);
            row[@"timestamp"]=@([[NSDate date] timeIntervalSince1970]); emit(row);
        }}
    }
}
