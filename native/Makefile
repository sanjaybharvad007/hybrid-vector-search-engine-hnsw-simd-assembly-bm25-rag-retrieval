# Builds build/libvsearch.so (or .dylib on macOS) and the native test program.
# On x86-64 the hand-written assembly kernel is assembled with nasm and linked in. On any other CPU
# (Apple Silicon, for one) the library is built without it and only the scalar kernel is available.
ARCH := $(shell uname -m)
OS := $(shell uname -s)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -Wall -Wextra
BUILD := ../build
EXT := $(if $(filter Darwin,$(OS)),dylib,so)
OBJS := $(BUILD)/kernels.o $(BUILD)/hnsw.o $(BUILD)/capi.o
ifeq ($(ARCH),x86_64)
ifneq ($(shell command -v nasm),)
OBJS += $(BUILD)/kernels_asm.o
ASMFMT := $(if $(filter Darwin,$(OS)),macho64 --prefix _,elf64)
else
CXXFLAGS += -DVS_NO_X86
endif
endif

all: $(BUILD)/libvsearch.$(EXT) $(BUILD)/test_vsearch

$(BUILD):
	mkdir -p $(BUILD)

# The scalar kernel is the baseline the SIMD kernels are measured against, so the compiler must not vectorise it.
$(BUILD)/kernels.o: kernels.cpp internal.h vsearch.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -fno-tree-vectorize -fno-tree-slp-vectorize -c $< -o $@

$(BUILD)/%.o: %.cpp internal.h vsearch.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/kernels_asm.o: kernels.asm | $(BUILD)
	nasm -f $(ASMFMT) $< -o $@

$(BUILD)/libvsearch.$(EXT): $(OBJS)
	$(CXX) -shared $(OBJS) -o $@

$(BUILD)/test_vsearch: test_vsearch.cpp $(BUILD)/libvsearch.$(EXT)
	$(CXX) $(CXXFLAGS) $< -L$(BUILD) -lvsearch -lpthread -Wl,-rpath,'$$ORIGIN' -o $@

test: all
	$(BUILD)/test_vsearch

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
