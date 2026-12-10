# Experimental fast video player. Uses the NEON kernels and checksum from the
# main project (..). On the Pi: make sobel_player. On the laptop: make sobel_viewer
# (needs: sudo apt install libx11-dev libxext-dev).
CXX := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -Wpedantic -pthread -O3 -ftree-vectorize
CPPFLAGS = -I.. $(shell pkg-config --cflags opencv4)
LDLIBS = $(shell pkg-config --libs opencv4) -pthread
VPATH := ..

sobel_player: player.o yuv_fused.o kms_display.o net_display.o neon.o common.o
	$(CXX) $^ -o $@ $(LDLIBS) $(shell pkg-config --libs libavformat libavcodec libavutil)

test_yuv_fused: test_yuv_fused.o yuv_fused.o neon.o reference.o common.o
	$(CXX) $^ -o $@ $(LDLIBS) $(shell pkg-config --libs libswscale)

sobel_viewer: viewer.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lX11 -lXext

%.o: %.cpp $(wildcard *.h) ../image_processing.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: clean
clean:
	rm -f *.o sobel_player sobel_viewer test_yuv_fused
