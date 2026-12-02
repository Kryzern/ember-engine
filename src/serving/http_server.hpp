// ember::serving — minimal blocking HTTP/1.1 server (Winsock2), no dependencies.
//
// Deliberately minimal: one connection at a time, one request per connection, no TLS, no
// chunked transfer, no keep-alive pipelining, no streaming responses. The GPU behind it is a
// serialized single resource anyway; concurrent request handling would queue inside the
// engine regardless. Enough for a correct, honest /v1/completions demo endpoint.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ember::serving {

struct HttpRequest {
    std::string method;   // uppercased as sent
    std::string target;   // raw request target, e.g. /v1/completions?x=1
    std::string path;     // target before '?'
    std::vector<std::pair<std::string, std::string>> headers;  // names lowercased
    std::string body;

    std::string header(const std::string& lowercase_name) const;
};

struct HttpResponse {
    int status = 200;
    std::string reason;  // empty -> derived from status
    std::string content_type = "application/json";
    std::string body;
    // Optional SSE / streaming writer: when non-empty, HttpServer writes HTTP/1.1 200
    // headers without Content-Length and invokes stream_writer(send_fn).
    std::function<void(const std::function<bool(const std::string&)>&)> stream_writer;
};

class HttpServer {
  public:
    using Handler = std::function<HttpResponse(const HttpRequest&)>;

    // Throws std::runtime_error when winsock/address setup fails. bind host is loopback by
    // default — serving an unauthenticated GPU endpoint on a LAN interface is a footgun.
    HttpServer(uint16_t port, Handler handler, std::string bind_host = "127.0.0.1");
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Blocking accept loop. Returns when stop() is invoked (from a signal handler or another
    // thread) or a fatal socket error occurs. Requests beyond max_body are rejected 413.
    int run(uint64_t max_body = 32ull * 1024 * 1024);
    void stop();

    uint16_t port() const { return port_; }

  private:
    uint16_t port_;
    Handler handler_;
    std::string bind_host_;
    uintptr_t listen_socket_ = ~0ull;  // SOCKET is a UINT_PTR; kept opaque to avoid winsock in the header
    volatile bool stop_ = false;
    bool wsa_up_ = false;
};

} // namespace ember::serving
