// ember::serving — minimal blocking HTTP/1.1 server. See http_server.hpp.
#include "http_server.hpp"

#ifndef _WIN32
#error "ember::serving::HttpServer is implemented for Windows/Winsock2 only"
#endif

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>

namespace ember::serving {

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const char* reason_of(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
    }
    return "Status";
}

bool send_all(SOCKET s, const char* data, size_t len) {
    while (len > 0) {
        const int n = send(s, data, static_cast<int>(len < 65536 ? len : 65536), 0);
        if (n <= 0) return false;
        data += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

// Reads one request head (terminated by CRLFCRLF). Returns false on close/error/overflow.
bool read_head(SOCKET s, std::string& head, std::string& rest, uint64_t max_head = 65536) {
    head.clear();
    rest.clear();
    char buf[4096];
    while (head.size() < max_head) {
        const int n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        head.append(buf, static_cast<size_t>(n));
        const size_t at = head.find("\r\n\r\n");
        if (at != std::string::npos) {
            rest = head.substr(at + 4);
            head.erase(at);
            return true;
        }
    }
    return false;
}

bool read_exact(SOCKET s, std::string& out, size_t want) {
    char buf[8192];
    while (out.size() < want) {
        const size_t missing = want - out.size();
        const int n = recv(s, buf, static_cast<int>(missing < sizeof(buf) ? missing : sizeof(buf)), 0);
        if (n <= 0) return false;
        out.append(buf, static_cast<size_t>(n));
    }
    return true;
}

bool parse_request_head(const std::string& head, HttpRequest& out) {
    const size_t line_end = head.find("\r\n");
    if (line_end == std::string::npos) return false;
    const std::string line = head.substr(0, line_end);
    const size_t sp1 = line.find(' ');
    const size_t sp2 = line.find(' ', sp1 == std::string::npos ? sp1 : sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    out.method = line.substr(0, sp1);
    out.target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    out.path = out.target.substr(0, out.target.find('?'));
    size_t pos = line_end + 2;
    while (pos < head.size()) {
        size_t eol = head.find("\r\n", pos);
        // read_head() truncates the head at the CRLFCRLF separator, so the final header line
        // carries no CRLF of its own: the unterminated remainder is still a complete line.
        if (eol == std::string::npos) eol = head.size();
        if (eol == pos) break;
        const std::string hline = head.substr(pos, eol - pos);
        const size_t colon = hline.find(':');
        if (colon != std::string::npos) {
            std::string name = lower(hline.substr(0, colon));
            std::string value = hline.substr(colon + 1);
            const size_t b = value.find_first_not_of(" \t");
            const size_t e = value.find_last_not_of(" \t");
            value = (b == std::string::npos) ? "" : value.substr(b, e - b + 1);
            out.headers.emplace_back(std::move(name), std::move(value));
        }
        pos = eol + 2;
    }
    return !out.method.empty() && !out.path.empty();
}

} // namespace

std::string HttpRequest::header(const std::string& lowercase_name) const {
    for (const auto& [k, v] : headers) {
        if (k == lowercase_name) return v;
    }
    return {};
}

HttpServer::HttpServer(uint16_t port, Handler handler, std::string bind_host)
    : port_(port), handler_(std::move(handler)), bind_host_(std::move(bind_host)) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("http: WSAStartup failed");
    wsa_up_ = true;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) throw std::runtime_error("http: socket() failed");
    listen_socket_ = static_cast<uintptr_t>(s);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port_);
    if (inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
        closesocket(s);
        listen_socket_ = ~0ull;
        throw std::runtime_error("http: bad bind host " + bind_host_);
    }
    if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err = WSAGetLastError();
        closesocket(s);
        listen_socket_ = ~0ull;
        throw std::runtime_error("http: bind failed on " + bind_host_ + ":" + std::to_string(port_) +
                                 " (wsa " + std::to_string(err) + ")");
    }
    if (listen(s, 8) != 0) {
        closesocket(s);
        listen_socket_ = ~0ull;
        throw std::runtime_error("http: listen failed");
    }
}

HttpServer::~HttpServer() {
    if (listen_socket_ != ~0ull) closesocket(static_cast<SOCKET>(listen_socket_));
    if (wsa_up_) WSACleanup();
}

void HttpServer::stop() {
    stop_ = true;
    if (listen_socket_ != ~0ull) {
        // closing the listen socket breaks a blocking accept(); the worst case is an
        // aborted connection, which the loop tolerates
        closesocket(static_cast<SOCKET>(listen_socket_));
        listen_socket_ = ~0ull;
    }
}

int HttpServer::run(uint64_t max_body) {
    int served = 0;
    while (!stop_) {
        sockaddr_in peer{};
        int peerlen = sizeof(peer);
        SOCKET c = accept(static_cast<SOCKET>(listen_socket_), reinterpret_cast<sockaddr*>(&peer), &peerlen);
        if (c == INVALID_SOCKET) {
            if (stop_) break;
            continue;
        }
        // hard timeouts so a stalled client cannot pin the single server thread forever
        int timeout_ms = 30000;
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));

        HttpRequest req;
        std::string head, rest;
        HttpResponse resp;
        bool ok = read_head(c, head, rest);
        if (ok) ok = parse_request_head(head, req);
        if (!ok) {
            resp.status = 400;
            resp.body = "{\"error\":{\"message\":\"malformed request head\",\"type\":\"invalid_request_error\"}}";
        } else {
            uint64_t content_length = 0;
            const std::string cl = req.header("content-length");
            bool length_ok = true;
            if (!cl.empty()) {
                try {
                    content_length = std::stoull(cl);
                } catch (...) {
                    length_ok = false;
                }
            }
            if (!length_ok) {
                resp.status = 400;
                resp.body = "{\"error\":{\"message\":\"bad content-length\",\"type\":\"invalid_request_error\"}}";
            } else if (content_length > max_body) {
                resp.status = 413;
                resp.body = "{\"error\":{\"message\":\"body too large\",\"type\":\"invalid_request_error\"}}";
            } else {
                req.body = rest;
                if (!read_exact(c, req.body, static_cast<size_t>(content_length))) {
                    resp.status = 400;
                    resp.body = "{\"error\":{\"message\":\"truncated body\",\"type\":\"invalid_request_error\"}}";
                } else if (req.body.size() > content_length) {
                    // pipelining is unsupported: extra bytes after content-length make the
                    // request ambiguous, so reject rather than guessing
                    resp.status = 400;
                    resp.body = "{\"error\":{\"message\":\"unexpected trailing bytes\",\"type\":\"invalid_request_error\"}}";
                } else {
                    resp = handler_(req);
                }
            }
        }

        if (resp.stream_writer) {
            std::string hdr = "HTTP/1.1 " + std::to_string(resp.status) + " " +
                              (resp.reason.empty() ? reason_of(resp.status) : resp.reason) + "\r\n" +
                              "content-type: " + resp.content_type + "\r\n" +
                              "cache-control: no-cache\r\n" +
                              "connection: close\r\n\r\n";
            if (send_all(c, hdr.data(), hdr.size())) {
                resp.stream_writer([c](const std::string& chunk) -> bool {
                    return chunk.empty() || send_all(c, chunk.data(), chunk.size());
                });
            }
        } else {
            std::string out = "HTTP/1.1 " + std::to_string(resp.status) + " " +
                              (resp.reason.empty() ? reason_of(resp.status) : resp.reason) + "\r\n" +
                              "content-type: " + resp.content_type + "\r\n" +
                              "content-length: " + std::to_string(resp.body.size()) + "\r\n" +
                              "connection: close\r\n\r\n";
            send_all(c, out.data(), out.size());
            if (!resp.body.empty()) send_all(c, resp.body.data(), resp.body.size());
        }
        closesocket(c);
        ++served;
    }
    return served;
}

} // namespace ember::serving
