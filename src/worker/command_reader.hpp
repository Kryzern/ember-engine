// Reads worker commands from stdin on a background thread so that CANCEL is seen while a
// generation is still running.
//
// CANCEL applies to the last command sent before it. If that command has already finished,
// CANCEL does nothing, so a late one can never stop the next request.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

namespace ember::worker {

class CommandReader {
public:
    CommandReader() : thread_([this] { read_loop(); }) {}
    ~CommandReader() { thread_.join(); }  // the thread ends at QUIT or end of input

    CommandReader(const CommandReader&) = delete;
    CommandReader& operator=(const CommandReader&) = delete;

    // Waits for the next command. Returns false at end of input.
    bool next(std::string& line) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return eof_ || !lines_.empty(); });
        if (lines_.empty()) return false;
        line = std::move(lines_.front());
        lines_.pop_front();
        ++current_;
        return true;
    }

    // True once CANCEL has arrived for the command last returned by next().
    bool cancelled() const { return cancelled_.load(std::memory_order_relaxed) >= current_; }

private:
    void read_loop() {
        std::string line;
        uint64_t n_read = 0;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "CANCEL") {
                cancelled_.store(n_read, std::memory_order_relaxed);
                continue;
            }
            const bool quit = line == "QUIT";
            {
                std::lock_guard<std::mutex> lock(mutex_);
                lines_.push_back(std::move(line));
                ++n_read;
            }
            ready_.notify_one();
            if (quit) return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            eof_ = true;
        }
        ready_.notify_one();
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> lines_;
    bool eof_ = false;
    uint64_t current_ = 0;                // number of the running command, main thread only
    std::atomic<uint64_t> cancelled_{0};  // number of the newest cancelled command
    std::thread thread_;                  // last member: starts after the rest is set up
};

} // namespace ember::worker
