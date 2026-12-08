CXX := g++
CPPFLAGS := $(shell pkg-config --cflags opencv4)
LDLIBS := $(shell pkg-config --libs opencv4) -pthread
COMMON_FLAGS := -std=c++17 -Wall -Wextra -Wpedantic -pthread
REF_FLAGS := $(COMMON_FLAGS) -O0
OPT_FLAGS := $(COMMON_FLAGS) -O3 -ftree-vectorize

# A bare `make` builds everything (build_mode.stamp below would otherwise be
# the first target).
.DEFAULT_GOAL := all

HEADERS := image_processing.h input.h versions.h gpu.h
# Every implementation, linked into all three programs.
KERNEL_OBJS := versions.o reference.o optimized.o persistent.o neon.o fused.o common.o

# Optional GPU version: `make GPU=1` adds gpu.o, defines HAVE_GPU (which
# registers version "gpu"), and links EGL/GLES/GBM. Plain `make` never needs
# the GPU libraries. On the Pi, first: sudo apt install libegl-dev libgles-dev libgbm-dev
GPU ?= 0
ifeq ($(GPU),1)
KERNEL_OBJS += gpu.o
GPU_PROGRAMS := gpu_check
CPPFLAGS += -DHAVE_GPU $(shell pkg-config --cflags egl glesv2 gbm 2>/dev/null)
LDLIBS += $(shell pkg-config --libs egl glesv2 gbm 2>/dev/null)
endif

# Rebuild the version registry whenever GPU=0/1 changes.
build_mode.stamp: FORCE
	@echo 'GPU=$(GPU)' | cmp -s - $@ || echo 'GPU=$(GPU)' > $@
versions.o: build_mode.stamp
.PHONY: FORCE

.PHONY: all clean
all: sobel_benchmark validate sobel_video $(GPU_PROGRAMS)

sobel_benchmark: benchmark.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

validate: validate.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

sobel_video: video.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

# GPU transfer diagnostic, only built with GPU=1.
gpu_check: gpu_check.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

# The scalar reference stays at -O0, as in Lab 7.
reference.o: reference.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(REF_FLAGS) -c $< -o $@

# Everything else is built with the optimized flags.
%.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(OPT_FLAGS) -c $< -o $@

clean:
	rm -f *.o build_mode.stamp sobel_benchmark validate sobel_video gpu_check
