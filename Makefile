# Plain `make` builds every program.
.DEFAULT_GOAL := all

CXX := g++
CPPFLAGS := $(shell pkg-config --cflags opencv4)
LDLIBS := $(shell pkg-config --libs opencv4) -pthread
COMMON_FLAGS := -std=c++17 -Wall -Wextra -Wpedantic -pthread
REF_FLAGS := $(COMMON_FLAGS) -O0
OPT_FLAGS := $(COMMON_FLAGS) -O3 -ftree-vectorize

HEADERS := image_processing.h input.h versions.h
# Every implementation, linked into all three programs.
KERNEL_OBJS := versions.o reference.o optimized.o persistent.o neon.o fused.o common.o

# GPU version: built automatically when the EGL/GLES/GBM libraries are installed
# (on the Pi: sudo apt install libegl-dev libgles-dev libgbm-dev). It adds gpu.o
# and defines HAVE_GPU, which registers version "gpu". Override with GPU=0 or GPU=1.
GPU ?= $(shell pkg-config --exists egl glesv2 gbm 2>/dev/null && echo 1 || echo 0)
ifeq ($(GPU),1)
KERNEL_OBJS += gpu.o
CPPFLAGS += -DHAVE_GPU $(shell pkg-config --cflags egl glesv2 gbm 2>/dev/null)
LDLIBS += $(shell pkg-config --libs egl glesv2 gbm 2>/dev/null)
endif
gpu.o gpu_profile.o: gpu_profile.h

# Rebuild the version registry whenever GPU=0/1 changes.
build_mode.stamp: FORCE
	@echo 'GPU=$(GPU)' | cmp -s - $@ || echo 'GPU=$(GPU)' > $@
versions.o: build_mode.stamp
.PHONY: FORCE

.PHONY: all clean
all: sobel_benchmark validate sobel_video

sobel_benchmark: benchmark.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

validate: validate.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

sobel_video: video.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

# GPU phase times and hardware counters (Pi 4 only; needs the GPU build):
# make gpu_profile && ./gpu_profile --iterations 50
gpu_profile: gpu_profile.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

# Memory-bandwidth test (no OpenCV needed): make bandwidth && ./bandwidth 1000 5
bandwidth: bandwidth.cpp
	$(CXX) $(OPT_FLAGS) $< -o $@

# The scalar reference stays at -O0, as in Lab 7.
reference.o: reference.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(REF_FLAGS) -c $< -o $@

# Everything else is built with the optimized flags.
%.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(OPT_FLAGS) -c $< -o $@

clean:
	rm -f *.o build_mode.stamp sobel_benchmark validate sobel_video bandwidth gpu_profile
