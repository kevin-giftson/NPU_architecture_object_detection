// yolo26_stream: USB webcam -> YOLO26 on the Allwinner A733 NPU -> NMS -> MJPEG over HTTP.
// Separate from the reference yolo26_demo_a733, which is left untouched.
//
// Threads:
//   capture  : reads frames from V4L2 and keeps only the newest one (no backlog latency)
//   main     : preprocess -> NPU run -> decode/NMS -> draw -> JPEG -> publish
//   http     : accept loop + one thread per viewer (see mjpeg_server.cpp)

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "model_config.h"
#include "mjpeg_server.h"
#include "npulib.h"
#include "yolo26_frame_post.h"
#include "yolo26_frame_pre.h"

using Clock = std::chrono::steady_clock;

static std::atomic<bool> g_stop{false};
static void on_signal(int) { g_stop = true; }

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Options {
    std::string model;
    std::string labels;           // class names file; default: COCO names from model_config.h
    std::string device = "/dev/video0";
    std::string image;            // if set, loop on a still image instead of the camera
    int width = 640, height = 480, fps = 30;
    std::string fourcc = "MJPG";
    std::string bind = "127.0.0.1";
    int port = 8080;
    std::string token;
    int max_clients = 4;
    int jpeg_quality = 75;
    float score = SCORE_THRESHOLD;
    float nms = NMS_THRESHOLD;
    bool agnostic = false;
    int max_det = 100;
    long frames = 0;              // 0 = run until Ctrl+C
    std::string save;             // save last annotated frame here on exit
    bool stream = true;
    bool verbose = false;
};

static void usage(const char* argv0) {
    printf(
        "usage: %s -nb model.nb [options]\n"
        "  -labels FILE  class names, one per line, optional colour: 'no_helmet #FF0000'\n"
        "                (class count is read from the model; default names: COCO)\n"
        "  -d DEV        camera device or index (default /dev/video0)\n"
        "  -i IMAGE      use a still image instead of the camera (pipeline test)\n"
        "  -W/-H N       requested camera width/height (default 640x480)\n"
        "  -fps N        requested camera fps (default 30)\n"
        "  -fourcc CODE  camera pixel format, e.g. MJPG or YUYV (default MJPG; 'any' to skip)\n"
        "  -bind ADDR    HTTP bind address (default 127.0.0.1; use the Tailscale IP)\n"
        "  -p PORT       HTTP port (default 8080)\n"
        "  -token TOK    require ?token=TOK on every request ([A-Za-z0-9_-])\n"
        "  -q N          JPEG quality (default 75)\n"
        "  -s F          score threshold (default %.2f)\n"
        "  -nms F        NMS IoU threshold (default %.2f)\n"
        "  -agnostic     class-agnostic NMS\n"
        "  -n N          stop after N frames (default: run until Ctrl+C)\n"
        "  -save FILE    write the last annotated frame to FILE on exit\n"
        "  -nostream     do not start the HTTP server\n"
        "  -v            print detections every frame\n",
        argv0, SCORE_THRESHOLD, NMS_THRESHOLD);
}

static bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); exit(2); }
            return argv[++i];
        };
        if (a == "-nb") o.model = next("-nb");
        else if (a == "-labels") o.labels = next("-labels");
        else if (a == "-d") o.device = next("-d");
        else if (a == "-i") o.image = next("-i");
        else if (a == "-W") o.width = atoi(next("-W"));
        else if (a == "-H") o.height = atoi(next("-H"));
        else if (a == "-fps") o.fps = atoi(next("-fps"));
        else if (a == "-fourcc") o.fourcc = next("-fourcc");
        else if (a == "-bind") o.bind = next("-bind");
        else if (a == "-p") o.port = atoi(next("-p"));
        else if (a == "-token") o.token = next("-token");
        else if (a == "-q") o.jpeg_quality = atoi(next("-q"));
        else if (a == "-s") o.score = (float)atof(next("-s"));
        else if (a == "-nms") o.nms = (float)atof(next("-nms"));
        else if (a == "-agnostic") o.agnostic = true;
        else if (a == "-n") o.frames = atol(next("-n"));
        else if (a == "-save") o.save = next("-save");
        else if (a == "-nostream") o.stream = false;
        else if (a == "-v") o.verbose = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); exit(0); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); return false; }
    }
    if (o.model.empty()) { usage(argv[0]); return false; }
    for (char c : o.token) {
        if (!(isalnum((unsigned char)c) || c == '-' || c == '_')) {
            fprintf(stderr, "token may only contain [A-Za-z0-9_-]\n");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- capture
struct LatestFrame {
    std::mutex m;
    std::condition_variable cv;
    cv::Mat frame;
    Clock::time_point stamp;
    unsigned long long seq = 0;
    bool failed = false;
};

static bool open_camera(cv::VideoCapture& cap, const Options& o) {
    bool numeric = !o.device.empty() && strspn(o.device.c_str(), "0123456789") == o.device.size();
    // Resolve symlinks (e.g. /dev/v4l/by-id/...) on every open: after a USB re-enumeration
    // the camera can come back as a different /dev/videoN.
    std::string path = o.device;
    if (!numeric) {
        char* rp = realpath(o.device.c_str(), nullptr);
        if (!rp) return false;   // device not present (yet)
        path = rp;
        free(rp);
    }
    bool ok = numeric ? cap.open(atoi(o.device.c_str()), cv::CAP_V4L2) : cap.open(path, cv::CAP_V4L2);
    if (!ok || !cap.isOpened()) return false;
    if (o.fourcc != "any" && o.fourcc.size() == 4)
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc(o.fourcc[0], o.fourcc[1], o.fourcc[2], o.fourcc[3]));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, o.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, o.height);
    cap.set(cv::CAP_PROP_FPS, o.fps);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    int f = (int)cap.get(cv::CAP_PROP_FOURCC);
    char fc[5] = {(char)(f & 255), (char)((f >> 8) & 255), (char)((f >> 16) & 255), (char)((f >> 24) & 255), 0};
    printf("[cam] %s (%s) opened: %dx%d @ %.1f fps, fourcc '%s'\n", o.device.c_str(), path.c_str(),
           (int)cap.get(cv::CAP_PROP_FRAME_WIDTH), (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT),
           cap.get(cv::CAP_PROP_FPS), fc);
    return true;
}

static void capture_loop(const Options& o, cv::VideoCapture& cap, LatestFrame& lf, std::atomic<double>& cam_fps) {
    cv::Mat local;
    int consecutive_fail = 0;
    unsigned long long n = 0;
    auto window = Clock::now();
    while (!g_stop) {
        if (!cap.isOpened()) {
            // camera gone (USB dropout): retry every 2 s until it comes back
            std::this_thread::sleep_for(std::chrono::seconds(2));
            if (open_camera(cap, o)) fprintf(stderr, "[cam] reconnected\n");
            continue;
        }
        if (!cap.read(local) || local.empty()) {
            if (++consecutive_fail == 30) {
                fprintf(stderr, "[cam] 30 consecutive read failures, closing %s and retrying\n", o.device.c_str());
                cap.release();
                consecutive_fail = 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        consecutive_fail = 0;
        if (local.type() != CV_8UC3) {
            cv::Mat tmp;
            if (local.channels() == 1) cv::cvtColor(local, tmp, cv::COLOR_GRAY2BGR);
            else if (local.channels() == 4) cv::cvtColor(local, tmp, cv::COLOR_BGRA2BGR);
            else { fprintf(stderr, "[cam] unsupported frame type %d\n", local.type()); continue; }
            local = tmp;
        }
        {
            std::lock_guard<std::mutex> lk(lf.m);
            std::swap(local, lf.frame);   // newest frame replaces any unconsumed one
            lf.stamp = Clock::now();
            lf.seq++;
        }
        lf.cv.notify_one();

        n++;
        double el = ms_since(window);
        if (el >= 2000.0) { cam_fps = n * 1000.0 / el; n = 0; window = Clock::now(); }
    }
    std::lock_guard<std::mutex> lk(lf.m);
    lf.failed = true;
    lf.cv.notify_all();
}

// ---------------------------------------------------------------- labels
// One class per line, in model order. Optional colour after the name: "no_helmet #FF0000".
// Blank lines and lines starting with '#' are skipped.
static bool load_labels(const std::string& path, std::vector<std::string>& names, std::vector<cv::Scalar>& colors) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "cannot open labels file %s\n", path.c_str()); return false; }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
        size_t b = s.find_first_not_of(" \t");
        if (b == std::string::npos || s[b] == '#') continue;
        s = s.substr(b);
        cv::Scalar col(-1, -1, -1);
        size_t h = s.find(" #");
        if (h != std::string::npos) {
            unsigned int rgb = 0;
            if (sscanf(s.c_str() + h + 2, "%6x", &rgb) == 1)
                col = cv::Scalar(rgb & 255, (rgb >> 8) & 255, (rgb >> 16) & 255);   // BGR
            s = s.substr(0, h);
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
        }
        names.push_back(s);
        colors.push_back(col);
    }
    fclose(f);
    return true;
}

// ---------------------------------------------------------------- stats
struct Ema {
    double v = 0; bool init = false;
    void add(double x) { v = init ? 0.9 * v + 0.1 * x : x; init = true; }
};

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, o)) return 2;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    // ---------------- NPU: init once, reuse the network and its buffers for every frame
    NpuUint npu;
    if (npu.npu_init() != 0) { fprintf(stderr, "npu_init failed\n"); return 1; }

    NetworkItem net;
    std::vector<char> model_path(o.model.begin(), o.model.end());
    model_path.push_back('\0');
    if (net.network_create(model_path.data(), 0) != 0) { fprintf(stderr, "network_create failed\n"); return 1; }
    if (net.network_prepare() != 0) { fprintf(stderr, "network_prepare failed\n"); return 1; }

    void* in_ptr = nullptr;
    unsigned int in_size = 0;
    net.get_network_input_buff_info(0, &in_ptr, &in_size);
    const int out_cnt = net.get_output_cnt();
    printf("[npu] input buffer %p (%u bytes), %d outputs\n", in_ptr, in_size, out_cnt);
    if (!in_ptr || out_cnt != 6) { fprintf(stderr, "unexpected network I/O (need 1 input, 6 outputs)\n"); return 1; }

    // Class count comes from the model: output 3 is [num_class][N] for stride 8.
    const int n8 = (LETTERBOX_COLS / 8) * (LETTERBOX_ROWS / 8);
    if (net.m_output_data_len[3] == 0 || net.m_output_data_len[3] % n8 != 0) {
        fprintf(stderr, "cannot infer class count from output 3 (%u floats)\n", net.m_output_data_len[3]);
        return 1;
    }
    const int num_class = (int)(net.m_output_data_len[3] / n8);

    std::vector<std::string> names;
    std::vector<cv::Scalar> colors;
    if (!o.labels.empty()) {
        if (!load_labels(o.labels, names, colors)) return 1;
    } else {
        names.assign(g_classes_name.begin(), g_classes_name.end());
    }
    if ((int)names.size() != num_class) {
        fprintf(stderr, "model has %d classes but %zu names were given%s\n", num_class, names.size(),
                o.labels.empty() ? " (use -labels FILE)" : "");
        return 1;
    }
    // Classes whose detections count as a safety violation (shown as an alert).
    std::vector<char> is_alert(num_class, 0);
    bool have_alert_class = false;
    for (int i = 0; i < num_class; i++)
        if (names[i] == "no_helmet") { is_alert[i] = 1; have_alert_class = true; }
    printf("[model] %d classes:", num_class);
    for (const auto& n : names) printf(" %s", n.c_str());
    printf("\n");

    Yolo26Preprocessor pre(LETTERBOX_COLS, LETTERBOX_ROWS);
    Yolo26Postprocessor post(LETTERBOX_COLS, LETTERBOX_ROWS, num_class, o.score, o.nms, o.max_det, o.agnostic);

    // ---------------- source
    cv::VideoCapture cap;
    cv::Mat still;
    LatestFrame lf;
    std::atomic<double> cam_fps{0.0};
    std::thread cap_thread;
    if (!o.image.empty()) {
        still = cv::imread(o.image, cv::IMREAD_COLOR);
        if (still.empty()) { fprintf(stderr, "cannot read image %s\n", o.image.c_str()); return 1; }
        printf("[src] still image %s (%dx%d)\n", o.image.c_str(), still.cols, still.rows);
    } else {
        if (!open_camera(cap, o)) { fprintf(stderr, "[cam] cannot open %s via V4L2\n", o.device.c_str()); return 1; }
        cap_thread = std::thread(capture_loop, std::cref(o), std::ref(cap), std::ref(lf), std::ref(cam_fps));
    }

    // ---------------- HTTP
    MjpegServer server(o.bind, o.port, o.token, o.max_clients);
    if (o.stream && !server.start()) { g_stop = true; }

    // ---------------- main loop
    cv::Mat frame;
    std::vector<Detection> dets;
    std::vector<unsigned char> jpeg;
    jpeg.reserve(256 * 1024);
    const std::vector<int> enc_params{cv::IMWRITE_JPEG_QUALITY, o.jpeg_quality};
    output_info_s outs[MAX_NETWORK_OUTPUT];
    float* out_ptrs[6];
    bool outputs_checked = false;

    Ema e_pre, e_npu, e_post, e_draw, e_enc, e_lat, e_wait;
    unsigned long long last_seq = 0;
    long count = 0;
    auto fps_window = Clock::now();
    long fps_frames = 0;
    double loop_fps = 0;
    int rc = 0;

    while (!g_stop && (o.frames == 0 || count < o.frames)) {
        // 1. newest frame
        auto t_wait = Clock::now();
        Clock::time_point stamp;
        if (!o.image.empty()) {
            still.copyTo(frame);
            stamp = Clock::now();
        } else {
            std::unique_lock<std::mutex> lk(lf.m);
            lf.cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return lf.seq != last_seq || lf.failed || g_stop.load(); });
            if (lf.failed || g_stop) break;
            if (lf.seq == last_seq) continue;
            std::swap(frame, lf.frame);
            stamp = lf.stamp;
            last_seq = lf.seq;
        }
        e_wait.add(ms_since(t_wait));

        // 2. preprocess straight into the NPU input buffer
        auto t0 = Clock::now();
        LetterboxInfo lb;
        if (pre.run(frame, in_ptr, in_size, &lb) != 0) { rc = 1; break; }
        e_pre.add(ms_since(t0));

        // 3. NPU
        auto t1 = Clock::now();
        if (net.network_input_output_set() != 0) { fprintf(stderr, "input/output set failed\n"); rc = 1; break; }
        if (net.network_run() != 0) { fprintf(stderr, "network_run failed\n"); rc = 1; break; }
        e_npu.add(ms_since(t1));

        // 4. outputs: pointers into the network's own output buffers. They stay valid
        //    until the next network_run(), which only this thread calls.
        memset(outs, 0, sizeof(outs));
        net.get_output_fp_nocopy(outs);
        if (!outputs_checked) {
            for (int i = 0; i < 6; i++) {
                printf("[npu] output %d: %d floats (expected %d)\n", i, outs[i].length, post.expected_len(i));
                if (!outs[i].ptr || outs[i].length != post.expected_len(i)) {
                    fprintf(stderr, "output %d layout mismatch\n", i);
                    rc = 1;
                }
            }
            if (rc) break;
            outputs_checked = true;
        }
        for (int i = 0; i < 6; i++) out_ptrs[i] = outs[i].ptr;

        // 5. decode + NMS
        auto t2 = Clock::now();
        post.run(out_ptrs, lb, frame.cols, frame.rows, dets);
        e_post.add(ms_since(t2));

        // 6. draw
        auto t3 = Clock::now();
        Yolo26Postprocessor::draw(frame, dets, names, colors);
        int alerts = 0;
        for (const Detection& d : dets) alerts += is_alert[d.label];
        char hud[160];
        snprintf(hud, sizeof(hud), "%.1f FPS | NPU %.1f ms | %zu det", loop_fps, e_npu.v, dets.size());
        cv::putText(frame, hud, cv::Point(9, 23), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
        cv::putText(frame, hud, cv::Point(8, 22), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        if (alerts > 0) {
            char warn[64];
            snprintf(warn, sizeof(warn), "NO HELMET: %d", alerts);
            int base = 0;
            cv::Size ts = cv::getTextSize(warn, cv::FONT_HERSHEY_SIMPLEX, 0.9, 2, &base);
            cv::Rect box(frame.cols - ts.width - 20, 8, ts.width + 12, ts.height + base + 10);
            cv::rectangle(frame, box, cv::Scalar(0, 0, 220), cv::FILLED);
            cv::putText(frame, warn, cv::Point(box.x + 6, box.y + ts.height + 5), cv::FONT_HERSHEY_SIMPLEX, 0.9,
                        cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        }
        e_draw.add(ms_since(t3));

        if (o.verbose) {
            for (const Detection& d : dets)
                printf("  %-14s %3.0f%% [%4.0f %4.0f %4.0f %4.0f]\n", names[d.label].c_str(), d.prob * 100,
                       d.rect.x, d.rect.y, d.rect.x + d.rect.width, d.rect.y + d.rect.height);
        }

        // 7. JPEG + publish
        if (o.stream) {
            auto t4 = Clock::now();
            cv::imencode(".jpg", frame, jpeg, enc_params);
            e_enc.add(ms_since(t4));
            server.publish(jpeg);
        }
        e_lat.add(ms_since(stamp));   // capture -> published

        count++;
        fps_frames++;
        double el = ms_since(fps_window);
        if (el >= 1000.0) {
            loop_fps = fps_frames * 1000.0 / el;
            fps_frames = 0;
            fps_window = Clock::now();
            char js[440];
            snprintf(js, sizeof(js),
                     "{\"fps\":%.1f,\"cam_fps\":%.1f,\"npu_ms\":%.1f,\"pre_ms\":%.1f,\"post_ms\":%.1f,"
                     "\"draw_ms\":%.1f,\"enc_ms\":%.1f,\"wait_ms\":%.1f,\"latency_ms\":%.1f,\"det\":%zu,"
                     "\"no_helmet\":%d,\"clients\":%d,\"frames\":%ld}",
                     loop_fps, cam_fps.load(), e_npu.v, e_pre.v, e_post.v, e_draw.v, e_enc.v, e_wait.v, e_lat.v,
                     dets.size(), have_alert_class ? alerts : -1, server.client_count(), count);
            server.set_stats(js);
            printf("[stats] %s\n", js);
            fflush(stdout);
        }
    }

    g_stop = true;
    if (cap_thread.joinable()) cap_thread.join();
    server.stop();

    if (!o.save.empty() && !frame.empty()) {
        cv::imwrite(o.save, frame);
        printf("saved %s\n", o.save.c_str());
    }
    printf("processed %ld frames; avg pre %.1f ms, npu %.1f ms, post %.1f ms, draw %.1f ms, jpeg %.1f ms\n",
           count, e_pre.v, e_npu.v, e_post.v, e_draw.v, e_enc.v);
    // NetworkItem / NpuUint destructors release the network and the NPU.
    return rc;
}
