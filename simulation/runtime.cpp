#include "simulation/runtime.hpp"
#include <yaml-cpp/yaml.h>
#include "tools/math_tools.hpp"
#include "tasks/hero/adapter.hpp"

namespace simulation {
namespace {
YAML::Node settings(const std::string & path) { return YAML::LoadFile(path)["simulation"]; }
}
Board::Board(const std::string & path)
: client_(settings(path)["ipc"].as<std::string>(), settings(path)["timeout"].as<double>()),
  speed_(settings(path)["bullet_speed"].as<double>()),
  mode_(settings(path)["mode"].as<std::string>() == "outpost" ? io::Mode::outpost : io::Mode::auto_aim),
  telemetry_(settings(path)["udp"].as<int>(), settings(path)["jsonl"].as<std::string>()),
  overlay_(settings(path)["overlay_udp"].as<int>(), ""),
  visualization_(settings(path)["udp"].as<int>(), settings(path)["image_hz"].as<double>())
{
  const auto sim = settings(path);
  const auto config = hero::load_config(path);
  if (!sim["enabled"].as<bool>() || !std::isfinite(speed_) ||
      speed_ < config.min_speed || speed_ > config.max_speed ||
      (sim["mode"].as<std::string>() != "auto_aim" && sim["mode"].as<std::string>() != "outpost"))
    throw std::invalid_argument("Invalid simulation profile, bullet_speed or mode");
}
io::CBoardState Board::state() const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto result = state_;
  if (!client_.following()) result.mode = io::Mode::idle;
  return result;
}
Eigen::Quaterniond Board::imu_at(std::chrono::steady_clock::time_point) const {
  std::lock_guard<std::mutex> lock(mutex_);
  // Talos publishes one synchronized image/pose bundle, not an independent IMU stream.
  return state_.q;
}
std::shared_ptr<const Frame> Board::read() {
  std::lock_guard<std::mutex> lock(mutex_);
  auto incoming = client_.poll();
  if (!incoming) return {};
  auto next = std::make_shared<Frame>(std::move(*incoming));
  const auto ypr = tools::eulers(next->gun_to_world.toRotationMatrix(), 2, 1, 0);
  state_.yaw_vel = state_.pitch_vel = 0;
  if (frame_ && frame_->generation == next->generation) {
    const double dt = std::chrono::duration<double>(next->capture_time - frame_->capture_time).count();
    if (dt > 1e-4 && dt < 0.2) {
      const auto previous = tools::eulers(frame_->gun_to_world.toRotationMatrix(), 2, 1, 0);
      state_.yaw_vel = std::remainder(ypr[0] - previous[0], 2 * CV_PI) / dt;
      state_.pitch_vel = std::remainder(ypr[1] - previous[1], 2 * CV_PI) / dt;
    }
  }
  state_.q = next->gun_to_world;
  state_.bullet_speed = speed_;
  state_.mode = mode_;
  state_.imu_time = state_.status_time = next->capture_time;
  frame_ = next;
  return next;
}
void Board::send(io::Command command, bool, double distance, uint64_t generation) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (command.control && (!frame_ || frame_->generation != generation)) {
    client_.clear();
    command_sent_ = false;
    return;
  }
  command_sent_ = client_.send(command, distance);
}
void Board::record_decision(const hero::Decision & d, const std::string & tracker, double infer_ms,
  const Frame * source, const std::list<auto_aim::Target> & targets,
  uint64_t session, int accepted, int rejected) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto ypr = tools::eulers(state_.q.toRotationMatrix(), 2, 1, 0);
  const auto x = targets.empty() ? Eigen::VectorXd{} : targets.front().ekf_x();
  telemetry_.publish({{"time", TalosClient::now_ns() * 1e-9},
    {"frame", source ? source->seq : 0},
    {"tracker_session", session}, {"accepted_observations", accepted}, {"rejected_observations", rejected},
    {"target_name", targets.empty() ? "none" : auto_aim::ARMOR_NAMES[targets.front().name]},
    {"center", {x.size()==11 ? x[0] : 0, x.size()==11 ? x[2] : 0, x.size()==11 ? x[4] : 0}},
    {"velocity", {x.size()==11 ? x[1] : 0, x.size()==11 ? x[3] : 0, x.size()==11 ? x[5] : 0}},
    {"generation", source ? source->generation : 0},
    {"image_time_ns", source ? source->timestamp_ns : 0},
    {"range_m", std::hypot(d.aim_point[0], d.aim_point[1])},
    {"phase_std", d.phase_std}, {"impact_phase", d.impact_phase},
    {"window_open", d.window_open}, {"spin", d.spin},
    {"armor_id", d.armor_id},
    {"actual_yaw", ypr[0]}, {"actual_pitch", ypr[1]},
    {"yaw_error", std::remainder(d.command.yaw-ypr[0], 2*CV_PI)},
    {"pitch_error", d.command.pitch-ypr[1]},
    {"radius", x.size()==11 ? x[8] : 0}, {"radius_delta", x.size()==11 ? x[9] : 0}, {"tracker_state", tracker}, {"reason", d.reason},
    {"control", d.command.control}, {"fire_requested", d.command.shoot},
    {"command_sent", command_sent_}, {"following", client_.following()},
    {"infer_ms", infer_ms}, {"target_omega", d.target_omega}, {"flight_time_s", d.flight_time},
    {"hit_probability", d.hit_probability}, {"command_yaw", d.command.yaw}, {"command_pitch", d.command.pitch}});
}
void Board::clear_visualization() {
  overlay_.publish(empty_prediction_overlay(TalosClient::now_ns()));
  visualization_.publish(empty_scene(TalosClient::now_ns()));
}
void Board::visualize(const Frame & frame, const hero::Decision & decision,
  const std::list<auto_aim::Target> & targets, const std::list<auto_aim::Armor> & armors,
  const std::string & tracker, auto_aim::Solver & solver) {
  bool following;
  { std::lock_guard<std::mutex> lock(mutex_); following = client_.following(); }
  auto packet = prediction_overlay(frame, decision, targets, solver, following);
  packet["detections"] = detection_overlays(armors);
  overlay_.publish(packet);
  visualization_.publish(scene_packet(frame, targets, armors, decision, tracker));
  visualization_.image(frame, packet);
}
}
