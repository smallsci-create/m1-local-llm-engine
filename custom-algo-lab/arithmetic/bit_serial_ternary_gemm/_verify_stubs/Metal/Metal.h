// Linux syntax-check stub for <Metal/Metal.h> (minimal; NOT Apple Metal).
#pragma once
#import <Foundation/Foundation.h>

typedef double CFTimeInterval;
typedef NSUInteger MTLResourceOptions;
static const MTLResourceOptions MTLResourceStorageModeShared = 0 << 4;
static const MTLResourceOptions MTLResourceStorageModeManaged = 1 << 4;
static const MTLResourceOptions MTLResourceStorageModePrivate = 2 << 4;

typedef NSInteger MTLCommandBufferStatus;
static const MTLCommandBufferStatus MTLCommandBufferStatusNotEnqueued = 0;
static const MTLCommandBufferStatus MTLCommandBufferStatusCompleted = 4;
static const MTLCommandBufferStatus MTLCommandBufferStatusError = 5;

typedef struct { NSUInteger width, height, depth; } MTLSize;
static inline MTLSize MTLSizeMake(NSUInteger w, NSUInteger h, NSUInteger d) { MTLSize s = {w, h, d}; return s; }

@protocol MTLBuffer;
@protocol MTLLibrary;
@protocol MTLFunction;
@protocol MTLComputePipelineState;
@protocol MTLCommandQueue;
@protocol MTLCommandBuffer;
@protocol MTLComputeCommandEncoder;
@class MTLCompileOptions;

@protocol MTLBuffer
- (void*)contents;
- (NSUInteger)length;
@end

@protocol MTLDevice
- (NSString*)name;
- (BOOL)hasUnifiedMemory;
- (NSUInteger)recommendedMaxWorkingSetSize;
- (NSUInteger)maxThreadgroupMemoryLength;
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)source options:(MTLCompileOptions*)options error:(NSError**)error;
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError**)error;
- (id<MTLCommandQueue>)newCommandQueue;
@end

@protocol MTLLibrary
- (id<MTLFunction>)newFunctionWithName:(NSString*)name;
@end

@protocol MTLFunction
- (NSString*)name;
@end

@protocol MTLComputePipelineState
- (NSUInteger)threadExecutionWidth;
- (NSUInteger)maxTotalThreadsPerThreadgroup;
- (NSUInteger)staticThreadgroupMemoryLength;
@end

@protocol MTLCommandQueue
- (id<MTLCommandBuffer>)commandBuffer;
@end

@protocol MTLCommandBuffer
- (id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (void)commit;
- (void)waitUntilCompleted;
- (MTLCommandBufferStatus)status;
- (NSError*)error;
- (CFTimeInterval)GPUStartTime;
- (CFTimeInterval)GPUEndTime;
@end

@protocol MTLComputeCommandEncoder
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state;
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)endEncoding;
@end

@interface MTLCompileOptions : NSObject
@end

id<MTLDevice> MTLCreateSystemDefaultDevice(void);
