// Linux syntax-check stub for <Foundation/Foundation.h> (minimal; NOT Apple Foundation).
#pragma once
#include <objc/objc.h>
#include <stdint.h>
#include <stddef.h>

typedef unsigned long NSUInteger;
typedef long NSInteger;
typedef double NSTimeInterval;
typedef struct _NSRange { NSUInteger location; NSUInteger length; } NSRange;

@class NSString;
@class NSError;
@interface NSObject
+ (instancetype)alloc;
- (instancetype)init;
@end

@interface NSString : NSObject
+ (instancetype)stringWithUTF8String:(const char*)s;
+ (instancetype)stringWithContentsOfFile:(NSString*)path encoding:(NSUInteger)enc error:(NSError**)err;
- (const char*)UTF8String;
- (NSUInteger)length;
- (BOOL)hasPrefix:(NSString*)p;
@end
static const NSUInteger NSUTF8StringEncoding = 4;

@interface NSError : NSObject
- (NSString*)localizedDescription;
- (NSInteger)code;
@end

@interface NSArray : NSObject
- (NSUInteger)count;
- (id)objectAtIndex:(NSUInteger)i;
@end

@interface NSProcessInfo : NSObject
+ (NSProcessInfo*)processInfo;
- (NSArray*)arguments;
@end
