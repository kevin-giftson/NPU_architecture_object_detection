// Frame-based YOLO26 preprocessing for the A733 NPU.
// Same conventions as examples/yolo26/yolov26_6_pre.cpp:
//   BGR -> RGB, aspect-preserving resize, letterbox pad (114,114,114),
//   uint8 HWC written straight into the NPU input buffer.
#ifndef YOLO26_FRAME_PRE_H
#define YOLO26_FRAME_PRE_H

#include <opencv2/core/core.hpp>

struct LetterboxInfo {
    float scale = 1.f;   // resized / original
    int resize_w = 0;
    int resize_h = 0;
    int left = 0;        // padding added on the left
    int top = 0;         // padding added on top
};

class Yolo26Preprocessor {
public:
    Yolo26Preprocessor(int dst_w, int dst_h) : dst_w_(dst_w), dst_h_(dst_h) {}

    // Writes the letterboxed RGB image into buff (must be >= dst_w*dst_h*3 bytes).
    // Returns 0 on success.
    int run(const cv::Mat& bgr, void* buff, unsigned int buff_size, LetterboxInfo* info);

private:
    int dst_w_, dst_h_;
    cv::Mat resized_;           // reused between frames
    cv::Size last_src_{0, 0};
    LetterboxInfo lb_;
};

#endif
