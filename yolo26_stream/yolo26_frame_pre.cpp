#include "yolo26_frame_pre.h"

#include <opencv2/imgproc/imgproc.hpp>
#include <cmath>
#include <cstdio>

int Yolo26Preprocessor::run(const cv::Mat& bgr, void* buff, unsigned int buff_size, LetterboxInfo* info)
{
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        fprintf(stderr, "preprocess: expected non-empty CV_8UC3 frame\n");
        return -1;
    }
    const unsigned int need = (unsigned int)(dst_w_ * dst_h_ * 3);
    if (need > buff_size) {
        fprintf(stderr, "preprocess: data size %u > buff size %u\n", need, buff_size);
        return -1;
    }

    // Geometry is identical to the reference get_input_data(); recompute only on size change.
    if (bgr.size() != last_src_) {
        last_src_ = bgr.size();
        float s;
        if ((dst_h_ * 1.0 / bgr.rows) < (dst_w_ * 1.0 / bgr.cols))
            s = dst_h_ * 1.0 / bgr.rows;
        else
            s = dst_w_ * 1.0 / bgr.cols;
        lb_.scale = s;
        lb_.resize_w = int(std::round(s * bgr.cols));
        lb_.resize_h = int(std::round(s * bgr.rows));
        float dh = (float)(dst_h_ - lb_.resize_h) / 2.0f;
        float dw = (float)(dst_w_ - lb_.resize_w) / 2.0f;
        lb_.top  = (int)std::round(dh - 0.1);
        lb_.left = (int)std::round(dw - 0.1);
        // Reference uses bot = round(dh+0.1), right = round(dw+0.1); with the totals
        // fixed to dst size, that is exactly dst - resize - top/left.
    }
    if (info) *info = lb_;

    cv::Mat dst(dst_h_, dst_w_, CV_8UC3, buff);   // wraps NPU input buffer, no copy
    cv::Rect roi(lb_.left, lb_.top, lb_.resize_w, lb_.resize_h);

    // Border fill (114). Only the padding strips are touched.
    const cv::Scalar pad(114, 114, 114);
    if (lb_.top > 0)  dst.rowRange(0, lb_.top).setTo(pad);
    if (roi.br().y < dst_h_) dst.rowRange(roi.br().y, dst_h_).setTo(pad);
    if (lb_.left > 0) dst(cv::Rect(0, roi.y, lb_.left, roi.height)).setTo(pad);
    if (roi.br().x < dst_w_) dst(cv::Rect(roi.br().x, roi.y, dst_w_ - roi.br().x, roi.height)).setTo(pad);

    // BGR->RGB is a pure channel permutation, so resize-then-convert gives the same
    // pixels as the reference convert-then-resize, with less work.
    cv::Mat roi_mat = dst(roi);
    if (bgr.cols == lb_.resize_w && bgr.rows == lb_.resize_h) {
        cv::cvtColor(bgr, roi_mat, cv::COLOR_BGR2RGB);
    } else {
        cv::resize(bgr, resized_, cv::Size(lb_.resize_w, lb_.resize_h));
        cv::cvtColor(resized_, roi_mat, cv::COLOR_BGR2RGB);
    }

    if (roi_mat.data != dst(roi).data) {   // should never happen: cvtColor reallocated
        fprintf(stderr, "preprocess: unexpected reallocation of NPU input view\n");
        return -1;
    }
    return 0;
}
