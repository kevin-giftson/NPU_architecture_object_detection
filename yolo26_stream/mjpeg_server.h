// Minimal MJPEG-over-HTTP server (POSIX sockets, one thread per client).
//   GET /             -> HTML viewer page
//   GET /video        -> multipart/x-mixed-replace MJPEG stream
//   GET /snapshot.jpg -> latest single JPEG
//   GET /stats        -> latest stats JSON
// If a token is set, every request must carry ?token=<token>.
#ifndef MJPEG_SERVER_H
#define MJPEG_SERVER_H

#include <atomic>
#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class MjpegServer {
public:
    MjpegServer(const std::string& bind_addr, int port, const std::string& token, int max_clients);
    ~MjpegServer();

    bool start();
    void stop();

    // Thread-safe. Copies the JPEG bytes into a new shared frame.
    void publish(const std::vector<unsigned char>& jpeg);
    void set_stats(const std::string& json);
    int client_count() const { return clients_active_.load(); }

private:
    struct Client {
        std::thread th;
        std::atomic<bool> done{false};
    };

    void accept_loop();
    void handle_client(int fd, Client* self);
    bool authorized(const std::string& query) const;
    void stream_video(int fd);

    std::string bind_addr_;
    int port_;
    std::string token_;
    int max_clients_;

    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    std::list<std::unique_ptr<Client>> clients_;
    std::atomic<int> clients_active_{0};

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::shared_ptr<const std::vector<unsigned char>> frame_;
    unsigned long long seq_ = 0;
    std::string stats_ = "{}";
};

#endif
