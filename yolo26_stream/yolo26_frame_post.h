// YOLO26 6-output decode + class-aware NMS + drawing, for continuous video.
// Output layout (same as examples/yolo26/yolov26_6_post.cpp):
//   out[0..2]: box distances (l,t,r,b), channel-major [4][N] for strides 8/16/32
//   out[3..5]: class logits, channel-major [CLASS_NUM][N] for strides 8/16/32
#ifndef YOLO26_FRAME_POST_H
#define YOLO26_FRAME_POST_H

#include <opencv2/core/core.hpp>
#include <string>
#include <vector>

#include "yolo26_frame_pre.h"

struct Detection {
    cv::Rect_<float> rect;   // in original frame pixels
    int label;
    float prob;
};

class Yolo26Postprocessor {
public:
    Yolo26Postprocessor(int in_w, int in_h, int num_class, float score_thr, float nms_thr,
                        int max_det, bool agnostic);

    // Expected element count of output i (for validating the NPU outputs once).
    int expected_len(int i) const;

    // Decode, map back to frame coordinates, then NMS. Result in dets (reused).
    void run(float* const* out, const LetterboxInfo& lb, int img_w, int img_h,
             std::vector<Detection>& dets);

    // colors[label] overrides the default palette when present (BGR).
    static void draw(cv::Mat& bgr, const std::vector<Detection>& dets,
                     const std::vector<std::string>& names,
                     const std::vector<cv::Scalar>& colors = std::vector<cv::Scalar>());

private:
    void decode_stride(int stride, const float* grid, const float* cls);

    int in_w_, in_h_, num_class_;
    float score_thr_, logit_thr_, nms_thr_;
    int max_det_;
    bool agnostic_;

    // scratch reused between frames (no per-frame allocation once warmed up)
    std::vector<float> best_logit_;
    std::vector<int>   best_label_;
    std::vector<Detection> proposals_;
    std::vector<int>   order_;
    std::vector<char>  removed_;
};

#endif
