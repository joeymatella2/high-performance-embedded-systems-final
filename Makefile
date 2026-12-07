CXX := g++
CPPFLAGS := $(shell pkg-config --cflags opencv4)
LDLIBS := $(shell pkg-config --libs opencv4) -pthread
COMMON_FLAGS := -std=c++17 -Wall -Wextra -Wpedantic -pthread
REF_FLAGS := $(COMMON_FLAGS) -O0
OPT_FLAGS := $(COMMON_FLAGS) -O3 -ftree-vectorize

HEADERS := image_processing.h input.h versions.h
# Every implementation, linked into all three programs.
KERNEL_OBJS := versions.o reference.o optimized.o persistent.o neon.o fused.o common.o

.PHONY: all clean
all: sobel_benchmark validate sobel_video

sobel_benchmark: benchmark.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

validate: validate.o input.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

sobel_video: video.o $(KERNEL_OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

# The scalar reference stays at -O0, as in Lab 7.
reference.o: reference.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(REF_FLAGS) -c $< -o $@

# Everything else is built with the optimized flags.
%.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(OPT_FLAGS) -c $< -o $@

clean:
	rm -f *.o sobel_benchmark validate sobel_video
