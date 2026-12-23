# =============================================================================
# Apple7 (M1) Metal + CPU-Parity Decode Engine — Build & Verification Makefile
# =============================================================================

CXX      ?= clang++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Werror

METAL_SRCS := q4_gemv_apple7.metal decode_ops_apple7.metal mla_absorbed_apple7.metal ternary_gemv_apple7.metal mxfp4_gemv_apple7.metal
HEADERS    := q4_types.h cpu_ref_ops.hpp mla_ternary_ops.hpp mxfp4_ops.hpp byte_ledger.hpp

.PHONY: all test run m1 metallib check-metal check-host clean

all: test run

# Linux & macOS: compile and run full FP32 numerical correctness test suite
test: cpu_ref_test
	./cpu_ref_test

# Linux & macOS: compile and run end-to-end decode loop + auditable byte ledger
run: model_runner
	./model_runner

cpu_ref_test: cpu_ref_test.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) cpu_ref_test.cpp -o cpu_ref_test -lm

model_runner: model_runner.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) model_runner.cpp -o model_runner -lm

# macOS Apple Silicon M1: build native Objective-C++ Metal runner
m1: engine_host.mm $(HEADERS) $(METAL_SRCS)
	clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra \
		-framework Metal -framework Foundation \
		engine_host.mm -o engine_host

# macOS Apple Silicon M1: offline compile .metal -> .air -> apple7_engine.metallib
metallib: $(METAL_SRCS) q4_types.h
	xcrun -sdk macosx metal -std=metal3.0 -O2 -c q4_gemv_apple7.metal       -o q4_gemv_apple7.air
	xcrun -sdk macosx metal -std=metal3.0 -O2 -c decode_ops_apple7.metal    -o decode_ops_apple7.air
	xcrun -sdk macosx metal -std=metal3.0 -O2 -c mla_absorbed_apple7.metal  -o mla_absorbed_apple7.air
	xcrun -sdk macosx metal -std=metal3.0 -O2 -c ternary_gemv_apple7.metal  -o ternary_gemv_apple7.air
	xcrun -sdk macosx metal -std=metal3.0 -O2 -c mxfp4_gemv_apple7.metal    -o mxfp4_gemv_apple7.air
	xcrun -sdk macosx metallib q4_gemv_apple7.air decode_ops_apple7.air mla_absorbed_apple7.air ternary_gemv_apple7.air mxfp4_gemv_apple7.air -o apple7_engine.metallib

# Linux static syntax & type check on MSL kernels against minimal Metal stubs
OBJC_STUB_DIR ?= /workspace/mke4_objc_stub
check-metal: $(METAL_SRCS) q4_types.h metal_syntax_stub.h
	@for f in $(METAL_SRCS); do \
		echo "Checking MSL syntax: $$f"; \
		sed -e 's/#include <metal_stdlib>//' -e 's/\[\[[^]]*\]\]//g' "$$f" | \
		$(CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-sometimes-uninitialized -I. -include metal_syntax_stub.h - || exit 1; \
	done
	@echo "MSL static syntax checks PASSED."

clean:
	rm -f cpu_ref_test model_runner engine_host *.air apple7_engine.metallib

# Linux: best-effort Objective-C++ syntax check of engine_host.mm against GNUstep
# Foundation + a minimal Metal API stub (skipped if GNUstep is not installed).
check-host: engine_host.mm $(HEADERS)
	@if [ -d /usr/include/x86_64-linux-gnu/GNUstep ]; then \
		$(CXX) -x objective-c++ -std=c++17 -fsyntax-only -fblocks -Wall -Wextra -Werror -Wno-unused-parameter \
			-I$(OBJC_STUB_DIR) -I/usr/include/x86_64-linux-gnu/GNUstep -I/usr/lib/gcc/x86_64-linux-gnu/14/include \
			-fconstant-string-class=NSConstantString engine_host.mm && echo "engine_host.mm ObjC++ static syntax check PASSED."; \
	else echo "GNUstep not installed: skipping engine_host.mm syntax check"; fi
	@if [ -d /usr/include/x86_64-linux-gnu/GNUstep ]; then 		$(CXX) -x objective-c++ -std=c++17 -fsyntax-only -fblocks -Wall -Wextra -Werror -Wno-unused-parameter 			-I$(OBJC_STUB_DIR) -I/usr/include/x86_64-linux-gnu/GNUstep -I/usr/lib/gcc/x86_64-linux-gnu/14/include 			-fconstant-string-class=NSConstantString engine_host.mm && echo "engine_host.mm ObjC++ static syntax check PASSED."; 	else echo "GNUstep not installed: skipping engine_host.mm syntax check"; fi
