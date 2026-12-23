#include "mjpeg_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

static const char* kBoundary = "yolo26frame";

static const char* kIndexHtml =
    "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
    "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
    "<title>YOLO26 on A733 NPU</title><style>"
    "body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif;"
    "display:flex;flex-direction:column;align-items:center}"
    "h1{font-size:16px;font-weight:600;margin:12px}"
    "img{max-width:100vw;max-height:85vh;background:#000}"
    "#s{margin:8px;font-family:ui-monospace,monospace;white-space:pre}"
    "</style></head><body><h1>Radxa Cubie A7Z &middot; YOLO26s INT8 on A733 NPU</h1>"
    "<img id=\"v\" alt=\"stream\"><div id=\"s\">connecting...</div><script>"
    "const q=location.search;document.getElementById('v').src='video'+q;"
    "async function t(){try{const r=await fetch('stats'+q,{cache:'no-store'});"
    "const j=await r.json();document.getElementById('s').textContent="
    "`fps ${j.fps} | camera ${j.cam_fps} fps | npu ${j.npu_ms} ms | pre ${j.pre_ms} ms | "
    "post ${j.post_ms} ms | jpeg ${j.enc_ms} ms | latency ${j.latency_ms} ms | det ${j.det} | clients ${j.clients}`"
    "+(j.no_helmet>=0?` | NO HELMET ${j.no_helmet}`:'');"
    "document.getElementById('s').style.color=j.no_helmet>0?'#ff5555':'#ddd';"
    "}catch(e){document.getElementById('s').textContent='stats unavailable';}}"
    "setInterval(t,1000);t();</script></body></html>";

static bool send_all(int fd, const void* data, size_t len)
{
    const char* p = (const char*)data;
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

static void send_simple(int fd, int code, const char* status, const char* ctype, const std::string& body)
{
    char hdr[256];
    snprintf(hdr, sizeof(hdr),
             "HTTP/1.0 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
             "Cache-Control: no-store\r\nConnection: close\r\n\r\n",
             code, status, ctype, body.size());
    if (send_str(fd, hdr)) send_str(fd, body);
}

MjpegServer::MjpegServer(const std::string& bind_addr, int port, const std::string& token, int max_clients)
    : bind_addr_(bind_addr), port_(port), token_(token), max_clients_(max_clients) {}

MjpegServer::~MjpegServer() { stop(); }

bool MjpegServer::start()
{
    listen_fd_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd_ < 0) { perror("socket"); return false; }
    int one = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port_);
    if (inet_pton(AF_INET, bind_addr_.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "invalid bind address: %s\n", bind_addr_.c_str());
        close(listen_fd_); listen_fd_ = -1;
        return false;
    }
    if (bind(listen_fd_, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(listen_fd_, 8) < 0) {
        fprintf(stderr, "bind/listen %s:%d failed: %s\n", bind_addr_.c_str(), port_, strerror(errno));
        close(listen_fd_); listen_fd_ = -1;
        return false;
    }
    running_ = true;
    accept_thread_ = std::thread(&MjpegServer::accept_loop, this);
    printf("[http] serving on http://%s:%d/%s\n", bind_addr_.c_str(), port_,
           token_.empty() ? "" : "?token=***");
    return true;
}

void MjpegServer::stop()
{
    if (!running_.exchange(false)) return;
    cv_.notify_all();
    if (accept_thread_.joinable()) accept_thread_.join();
    for (auto& c : clients_)
        if (c->th.joinable()) c->th.join();
    clients_.clear();
    if (listen_fd_ >= 0) { close(listen_fd_); listen_fd_ = -1; }
}

void MjpegServer::publish(const std::vector<unsigned char>& jpeg)
{
    auto f = std::make_shared<const std::vector<unsigned char>>(jpeg);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        frame_ = std::move(f);
        seq_++;
    }
    cv_.notify_all();
}

void MjpegServer::set_stats(const std::string& json)
{
    std::lock_guard<std::mutex> lk(mtx_);
    stats_ = json;
}

bool MjpegServer::authorized(const std::string& query) const
{
    if (token_.empty()) return true;
    // look for token=<value> as a full query parameter
    size_t pos = 0;
    while (pos <= query.size()) {
        size_t amp = query.find('&', pos);
        std::string kv = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        if (kv.compare(0, 6, "token=") == 0) {
            std::string v = kv.substr(6);
            if (v.size() != token_.size()) return false;
            unsigned char diff = 0;
            for (size_t i = 0; i < v.size(); i++) diff |= (unsigned char)(v[i] ^ token_[i]);
            return diff == 0;
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return false;
}

void MjpegServer::accept_loop()
{
    while (running_) {
        // reap finished client threads
        for (auto it = clients_.begin(); it != clients_.end();) {
            if ((*it)->done) { (*it)->th.join(); it = clients_.erase(it); }
            else ++it;
        }

        pollfd pfd{listen_fd_, POLLIN, 0};
        int r = poll(&pfd, 1, 200);
        if (r <= 0) continue;
        sockaddr_in peer;
        socklen_t plen = sizeof(peer);
        int fd = accept4(listen_fd_, (sockaddr*)&peer, &plen, SOCK_CLOEXEC);
        if (fd < 0) continue;

        char ip[INET_ADDRSTRLEN] = "?";
        inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip));

        if (clients_active_.load() >= max_clients_) {
            send_simple(fd, 503, "Service Unavailable", "text/plain", "too many clients\n");
            close(fd);
            continue;
        }

        timeval tv{5, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        printf("[http] connection from %s\n", ip);
        clients_.emplace_back(new Client);
        Client* c = clients_.back().get();
        clients_active_++;
        c->th = std::thread(&MjpegServer::handle_client, this, fd, c);
    }
}

void MjpegServer::handle_client(int fd, Client* self)
{
    char buf[2048];
    size_t used = 0;
    while (used < sizeof(buf) - 1) {
        ssize_t n = recv(fd, buf + used, sizeof(buf) - 1 - used, 0);
        if (n <= 0) break;
        used += (size_t)n;
        buf[used] = 0;
        if (strstr(buf, "\r\n\r\n") || strstr(buf, "\n\n")) break;
    }
    buf[used] = 0;

    std::string req(buf);
    std::string path, query;
    if (req.compare(0, 4, "GET ") == 0) {
        size_t sp = req.find(' ', 4);
        std::string target = req.substr(4, sp == std::string::npos ? std::string::npos : sp - 4);
        size_t qm = target.find('?');
        path = target.substr(0, qm);
        if (qm != std::string::npos) query = target.substr(qm + 1);
    }

    if (path.empty()) {
        send_simple(fd, 400, "Bad Request", "text/plain", "bad request\n");
    } else if (!authorized(query)) {
        send_simple(fd, 403, "Forbidden", "text/plain", "forbidden\n");
    } else if (path == "/" || path == "/index.html") {
        send_simple(fd, 200, "OK", "text/html; charset=utf-8", kIndexHtml);
    } else if (path == "/video") {
        stream_video(fd);
    } else if (path == "/snapshot.jpg") {
        std::shared_ptr<const std::vector<unsigned char>> f;
        { std::lock_guard<std::mutex> lk(mtx_); f = frame_; }
        if (!f) send_simple(fd, 503, "Service Unavailable", "text/plain", "no frame yet\n");
        else send_simple(fd, 200, "OK", "image/jpeg", std::string(f->begin(), f->end()));
    } else if (path == "/stats") {
        std::string s;
        { std::lock_guard<std::mutex> lk(mtx_); s = stats_; }
        send_simple(fd, 200, "OK", "application/json", s);
    } else {
        send_simple(fd, 404, "Not Found", "text/plain", "not found\n");
    }

    close(fd);
    clients_active_--;
    self->done = true;
}

void MjpegServer::stream_video(int fd)
{
    char hdr[256];
    snprintf(hdr, sizeof(hdr),
             "HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=%s\r\n"
             "Cache-Control: no-store\r\nPragma: no-cache\r\nConnection: close\r\n\r\n",
             kBoundary);
    if (!send_str(fd, hdr)) return;

    unsigned long long last = 0;
    while (running_) {
        std::shared_ptr<const std::vector<unsigned char>> f;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait_for(lk, std::chrono::seconds(1), [&] { return !running_ || seq_ != last; });
            if (!running_) break;
            if (seq_ == last) {
                // No new frame (e.g. camera reconnecting): make sure the viewer is still there,
                // otherwise a closed browser tab would hold a client slot forever.
                lk.unlock();
                char b;
                ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
                if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) break;
                continue;
            }
            last = seq_;
            f = frame_;
        }
        if (!f) continue;
        char ph[160];
        int n = snprintf(ph, sizeof(ph), "--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                         kBoundary, f->size());
        if (!send_all(fd, ph, (size_t)n) || !send_all(fd, f->data(), f->size()) || !send_all(fd, "\r\n", 2))
            break;   // client gone or too slow (SO_SNDTIMEO)
    }
}
