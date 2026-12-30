#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include "io/cboard_state.hpp"
#include "simulation/talos_client.hpp"
#include "simulation/visualization.hpp"
#include "tasks/hero/adapter.hpp"

namespace simulation {
// Camera and controller share one locked Talos connection. No hardware instances are created.
class Board {
public:
  explicit Board(const std::string & path);
  io::CBoardState state() const;
  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point) const;
  std::shared_ptr<const Frame> read();
  void send(io::Command command, bool replace_pending = false, double distance = 0, uint64_t generation = 0);
  void record_decision(const hero::Decision &, const std::string & tracker_state, double infer_ms,
    const Frame * source, const std::list<auto_aim::Target> & targets,
    uint64_t session = 0, int accepted = 0, int rejected = 0);
  void clear_visualization();
  void visualize(const Frame &, const hero::Decision &, const std::list<auto_aim::Target> &,
    const std::list<auto_aim::Armor> &, const std::string &, auto_aim::Solver &);
private:
  mutable std::mutex mutex_;
  TalosClient client_;
  io::CBoardState state_;
  double speed_;
  io::Mode mode_;
  std::shared_ptr<const Frame> frame_;
  Telemetry telemetry_, overlay_;
  Visualization visualization_;
  bool command_sent_ = false;
};
class Camera {
public:
  explicit Camera(Board & board) : board_(board) {}
  void read(cv::Mat & image, std::chrono::steady_clock::time_point & time) {
    image.release();
    time = {};
    if (stopped_.load(std::memory_order_acquire)) return;
    (void)poll_once(image, time);
  }
  bool read(
    cv::Mat & image, std::chrono::steady_clock::time_point & time,
    std::chrono::milliseconds timeout) {
    image.release();
    time = {};
    if (stopped_.load(std::memory_order_acquire)) return false;
    const auto clamped =
      timeout < std::chrono::milliseconds::zero() ? std::chrono::milliseconds::zero() : timeout;
    const auto deadline = std::chrono::steady_clock::now() + clamped;
    while (!stopped_.load(std::memory_order_acquire)) {
      if (poll_once(image, time)) return true;
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return false;
      const auto step = std::min(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::milliseconds{2}),
        deadline - now);
      std::unique_lock<std::mutex> lock(stop_mutex_);
      if (stop_cv_.wait_for(
            lock, step, [this] { return stopped_.load(std::memory_order_acquire); })) {
        return false;
      }
    }
    return false;
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lock(stop_mutex_);
      stopped_.store(true, std::memory_order_release);
    }
    stop_cv_.notify_all();
  }
  std::shared_ptr<const Frame> frame() const { return current_; }
  bool new_generation() const { return changed_; }
private:
  bool poll_once(cv::Mat & image, std::chrono::steady_clock::time_point & time) {
    auto next = board_.read();
    if (!next) return false;
    changed_ = generation_ != next->generation;
    generation_ = next->generation;
    current_ = std::move(next);
    image = current_->bgr;
    time = current_->capture_time;
    return !image.empty();
  }
  Board & board_;
  std::shared_ptr<const Frame> current_;
  uint64_t generation_ = 0;
  bool changed_ = false;
  std::atomic<bool> stopped_{false};
  std::mutex stop_mutex_;
  std::condition_variable stop_cv_;
};
}
