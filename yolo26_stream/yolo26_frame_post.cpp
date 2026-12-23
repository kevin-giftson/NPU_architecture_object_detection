#include "yolo26_frame_post.h"

#include <opencv2/imgproc/imgproc.hpp>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>

static const int kStrides[3] = {8, 16, 32};
static const int kMaxPreNms = 300;   // keep the top-K candidates before NMS

Yolo26Postprocessor::Yolo26Postprocessor(int in_w, int in_h, int num_class, float score_thr,
                                         float nms_thr, int max_det, bool agnostic)
    : in_w_(in_w), in_h_(in_h), num_class_(num_class), score_thr_(score_thr),
      nms_thr_(nms_thr), max_det_(max_det), agnostic_(agnostic)
{
    // sigmoid(x) >= t  <=>  x >= log(t / (1 - t)); lets us threshold raw logits.
    float t = std::min(std::max(score_thr_, 1e-6f), 1.f - 1e-6f);
    logit_thr_ = std::log(t / (1.f - t));
    const int n8 = (in_w_ / 8) * (in_h_ / 8);
    best_logit_.resize(n8);
    best_label_.resize(n8);
    proposals_.reserve(1024);
    order_.reserve(1024);
    removed_.reserve(1024);
}

int Yolo26Postprocessor::expected_len(int i) const
{
    int s = kStrides[i % 3];
    int n = (in_w_ / s) * (in_h_ / s);
    return i < 3 ? n * 4 : n * num_class_;
}

void Yolo26Postprocessor::decode_stride(int stride, const float* grid, const float* cls)
{
    const int gw = in_w_ / stride;
    const int gh = in_h_ / stride;
    const int n = gw * gh;

    float* best = best_logit_.data();
    int* lab = best_label_.data();
    std::fill(best, best + n, -FLT_MAX);
    std::fill(lab, lab + n, -1);

    // Class-major sweep: sequential memory access over the [C][N] tensor.
    for (int k = 0; k < num_class_; k++) {
        const float* c = cls + (size_t)k * n;
        for (int i = 0; i < n; i++) {
            if (c[i] > best[i]) { best[i] = c[i]; lab[i] = k; }
        }
    }

    const float* gl = grid;
    const float* gt = grid + n;
    const float* gr = grid + 2 * n;
    const float* gb = grid + 3 * n;
    for (int i = 0; i < n; i++) {
        if (best[i] < logit_thr_) continue;
        const float cx = (float)(i % gw) + 0.5f;
        const float cy = (float)(i / gw) + 0.5f;
        const float x0 = (cx - gl[i]) * stride;
        const float y0 = (cy - gt[i]) * stride;
        const float x1 = (cx + gr[i]) * stride;
        const float y1 = (cy + gb[i]) * stride;
        Detection d;
        d.rect = cv::Rect_<float>(x0, y0, x1 - x0, y1 - y0);
        d.label = lab[i];
        d.prob = 1.f / (1.f + std::exp(-best[i]));
        proposals_.push_back(d);
    }
}

static inline float iou(const cv::Rect_<float>& a, const cv::Rect_<float>& b)
{
    const float ix0 = std::max(a.x, b.x), iy0 = std::max(a.y, b.y);
    const float ix1 = std::min(a.x + a.width, b.x + b.width);
    const float iy1 = std::min(a.y + a.height, b.y + b.height);
    const float iw = std::max(0.f, ix1 - ix0), ih = std::max(0.f, iy1 - iy0);
    const float inter = iw * ih;
    const float uni = a.width * a.height + b.width * b.height - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

void Yolo26Postprocessor::run(float* const* out, const LetterboxInfo& lb, int img_w, int img_h,
                              std::vector<Detection>& dets)
{
    proposals_.clear();
    for (int s = 0; s < 3; s++)
        decode_stride(kStrides[s], out[s], out[s + 3]);

    // Letterbox -> original frame coordinates (same mapping as the reference post).
    const float ratio_x = (float)img_w / lb.resize_w;
    const float ratio_y = (float)img_h / lb.resize_h;
    for (Detection& d : proposals_) {
        float x0 = (d.rect.x - lb.left) * ratio_x;
        float y0 = (d.rect.y - lb.top) * ratio_y;
        float x1 = (d.rect.x + d.rect.width - lb.left) * ratio_x;
        float y1 = (d.rect.y + d.rect.height - lb.top) * ratio_y;
        x0 = std::max(std::min(x0, (float)(img_w - 1)), 0.f);
        y0 = std::max(std::min(y0, (float)(img_h - 1)), 0.f);
        x1 = std::max(std::min(x1, (float)(img_w - 1)), 0.f);
        y1 = std::max(std::min(y1, (float)(img_h - 1)), 0.f);
        d.rect = cv::Rect_<float>(x0, y0, x1 - x0, y1 - y0);
    }

    // Sort candidate indices by score (top-K only).
    const int cnt = (int)proposals_.size();
    order_.resize(cnt);
    for (int i = 0; i < cnt; i++) order_[i] = i;
    const int k = std::min(cnt, kMaxPreNms);
    auto by_score = [this](int a, int b) { return proposals_[a].prob > proposals_[b].prob; };
    std::partial_sort(order_.begin(), order_.begin() + k, order_.end(), by_score);
    order_.resize(k);

    // Greedy NMS, class-aware unless agnostic_.
    removed_.assign(k, 0);
    dets.clear();
    for (int i = 0; i < k && (int)dets.size() < max_det_; i++) {
        if (removed_[i]) continue;
        const Detection& a = proposals_[order_[i]];
        if (a.rect.width <= 0.f || a.rect.height <= 0.f) continue;
        dets.push_back(a);
        for (int j = i + 1; j < k; j++) {
            if (removed_[j]) continue;
            const Detection& b = proposals_[order_[j]];
            if (!agnostic_ && b.label != a.label) continue;
            if (iou(a.rect, b.rect) > nms_thr_) removed_[j] = 1;
        }
    }
}

static cv::Scalar class_color(int label)
{
    static const cv::Scalar palette[] = {
        {56, 56, 255}, {151, 157, 255}, {31, 112, 255}, {29, 178, 255}, {49, 210, 207},
        {10, 249, 72}, {23, 204, 146}, {134, 219, 61}, {52, 147, 26}, {187, 212, 0},
        {168, 153, 44}, {255, 194, 0}, {147, 69, 52}, {255, 115, 100}, {236, 24, 0},
        {255, 56, 132}, {133, 0, 82}, {255, 56, 203}, {200, 149, 255}, {199, 55, 255}};
    return palette[label % (int)(sizeof(palette) / sizeof(palette[0]))];
}

void Yolo26Postprocessor::draw(cv::Mat& bgr, const std::vector<Detection>& dets,
                               const std::vector<std::string>& names,
                               const std::vector<cv::Scalar>& colors)
{
    for (const Detection& d : dets) {
        const cv::Scalar col = (d.label >= 0 && d.label < (int)colors.size() && colors[d.label][0] >= 0)
                                   ? colors[d.label] : class_color(d.label);
        cv::rectangle(bgr, d.rect, col, 2);

        char text[96];
        const char* name = (d.label >= 0 && d.label < (int)names.size()) ? names[d.label].c_str() : "?";
        snprintf(text, sizeof(text), "%s %.0f%%", name, d.prob * 100.f);

        int base = 0;
        cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
        int x = (int)d.rect.x;
        int y = (int)d.rect.y - ts.height - base;
        if (y < 0) y = (int)d.rect.y;
        if (x + ts.width > bgr.cols) x = bgr.cols - ts.width;
        if (x < 0) x = 0;
        cv::rectangle(bgr, cv::Rect(x, y, ts.width, ts.height + base), col, cv::FILLED);
        cv::putText(bgr, text, cv::Point(x, y + ts.height), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}
