#pragma once
#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

namespace simulation {
// Small JSON messages only. Nonblocking telemetry never waits for a viewer.
class Telemetry {
public:
  Telemetry(int port, const std::string & jsonl) {
    if (port < 0 || port > 65535) throw std::invalid_argument("Invalid telemetry UDP port");
    if (port) {
      fd_ = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
      if (fd_ < 0) throw std::runtime_error("Cannot open telemetry socket");
      address_.sin_family = AF_INET;
      address_.sin_port = htons(port);
      address_.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (!jsonl.empty()) {
      // Exclusive creation keeps recordings from silently overwriting each other.
      if (std::ifstream(jsonl).good()) throw std::runtime_error("Telemetry output already exists");
      file_.open(jsonl);
      if (!file_) throw std::runtime_error("Cannot open telemetry JSONL");
    }
  }
  ~Telemetry() { if (fd_ >= 0) close(fd_); }
  void publish(const nlohmann::json & data) {
    const auto text = data.dump();
    if (fd_ >= 0) {
      if (text.size() > 60000 || sendto(fd_, text.data(), text.size(), 0,
          reinterpret_cast<sockaddr *>(&address_), sizeof(address_)) < 0) ++dropped_;
    }
    if (file_.is_open()) { file_ << text << '\n'; if (!file_) throw std::runtime_error("Telemetry write failed"); }
  }
  uint64_t dropped() const { return dropped_; }
private:
  int fd_ = -1;
  sockaddr_in address_{};
  std::ofstream file_;
  uint64_t dropped_ = 0;
};
}
