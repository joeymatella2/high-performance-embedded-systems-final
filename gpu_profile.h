#pragma once

#include "versions.h"

// The four steps of one GPU frame, exposed so gpu_profile can measure them one
// at a time. process() runs exactly these steps in this order. Call the first
// three in order, with finish() after a step to wait until the GPU has done it.
class GpuSteps : public Processor {
public:
    virtual void upload(const cv::Mat& input) = 0;     // CPU -> GPU copy
    virtual void run_gray() = 0;                       // grayscale shader
    virtual void run_sobel() = 0;                      // Sobel shader
    virtual void read_back(cv::Mat& output) = 0;       // GPU -> CPU copy
    virtual void finish() = 0;                         // wait for the GPU
};

std::unique_ptr<GpuSteps> make_gpu_steps();  // gpu.cpp
