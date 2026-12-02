#pragma once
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
    current_ = board_.read();
    if (!current_) { image.release(); return; }
    changed_ = generation_ != current_->generation;
    generation_ = current_->generation;
    image = current_->bgr;
    time = current_->capture_time;
  }
  std::shared_ptr<const Frame> frame() const { return current_; }
  bool new_generation() const { return changed_; }
private:
  Board & board_;
  std::shared_ptr<const Frame> current_;
  uint64_t generation_ = 0;
  bool changed_ = false;
};
}
