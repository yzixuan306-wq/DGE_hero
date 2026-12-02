#pragma once
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include "simulation/prediction_overlay.hpp"
#include "simulation/telemetry.hpp"
#include "simulation/draw_tracking_graphics.hpp"

namespace simulation {
inline nlohmann::json vec3(const Eigen::Vector3d & p) { return {p.x(), p.y(), p.z()}; }
inline nlohmann::json quat(const Eigen::Quaterniond & q) { return {q.x(), q.y(), q.z(), q.w()}; }

inline nlohmann::json empty_scene(uint64_t ns) {
  return {{"kind", "hero_scene"}, {"version", 1}, {"timestamp_ns", ns},
    {"transforms", nlohmann::json::array()}, {"target", nullptr},
    {"measurements", nlohmann::json::array()}, {"prediction", nullptr}};
}

// Solver's "world" coordinates are world-aligned but relative to the muzzle.
// Keep them in a separate translated frame rather than silently treating them as odometry.
inline nlohmann::json scene_packet(const Frame & frame,
    const std::list<auto_aim::Target> & targets, const std::list<auto_aim::Armor> & armors,
    const hero::Decision & decision, const std::string & tracker_state) {
  auto out = empty_scene(frame.timestamp_ns);
  out["generation"] = frame.generation; out["frame"] = frame.seq;
  out["tracker_state"] = tracker_state;
  const Eigen::Quaterniond camera_rotation(frame.gun_to_world.toRotationMatrix() * frame.camera_to_gun);
  const auto camera_offset = frame.gun_to_world * frame.camera_relative_muzzle;
  out["transforms"] = {
    {{"parent", "world"}, {"child", "hero_origin"}, {"translation", vec3(frame.muzzle_world)},
      {"rotation", {0, 0, 0, 1}}},
    {{"parent", "hero_origin"}, {"child", "muzzle"}, {"translation", {0, 0, 0}},
      {"rotation", quat(frame.gun_to_world)}},
    {{"parent", "hero_origin"}, {"child", "camera_optical"}, {"translation", vec3(camera_offset)},
      {"rotation", quat(camera_rotation)}}};
  // These armors have already been solved by Tracker. Unsolved detections remain 2D-only.
  for (const auto & armor : armors) {
    if (out["measurements"].size() == 32) break;
    if (!armor.xyz_in_world.allFinite() || armor.xyz_in_world.norm() < 0.2 ||
        !armor.ypr_in_world.allFinite()) continue;
    out["measurements"].push_back({{"position", vec3(armor.xyz_in_world)},
      {"yaw", armor.ypr_in_world[0]}, {"name", auto_aim::ARMOR_NAMES.at(armor.name)},
      {"armor_type", auto_aim::ARMOR_TYPES.at(armor.type)}});
  }
  if (targets.empty()) return out;
  const auto & target = targets.front();
  const auto x = target.ekf_x();
  if (x.size() != 11 || !x.allFinite()) return out;
  auto plates = nlohmann::json::array();
  for (const auto & p : target.armor_xyza_list()) {
    if (!p.allFinite()) return out;
    plates.push_back({{"position", {p[0], p[1], p[2]}}, {"yaw", p[3]}});
  }
  out["target"] = {{"name", auto_aim::ARMOR_NAMES.at(target.name)},
    {"armor_type", auto_aim::ARMOR_TYPES.at(target.armor_type)},
    {"center", {x[0], x[2], x[4]}}, {"velocity", {x[1], x[3], x[5]}},
    {"yaw", x[6]}, {"omega", x[7]}, {"r1", x[8]}, {"r2", x[8] + x[9]},
    {"height_delta", x[10]}, {"plates", plates}};
  if (decision.command.control && decision.armor_id >= 0) {
    out["prediction"] = {{"position", decision.predicted_armor_point},
      {"yaw", decision.predicted_armor_yaw}, {"armor_id", decision.armor_id},
      {"aim", decision.aim_point}, {"flight_time", decision.flight_time}};
  }
  return out;
}

// Bounded latest-frame queue: JPEG work never accumulates or runs in the control loop.
// Images use HIMG v1 datagrams on the telemetry port, with a 40-byte little-endian header.
class Visualization {
public:
  Visualization(int port, double image_hz) : scene_(port, ""), image_hz_(image_hz) {
    if (!std::isfinite(image_hz) || image_hz < 0 || image_hz > 30)
      throw std::invalid_argument("image-hz must be between 0 and 30");
    if (port && image_hz > 0) {
      fd_ = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
      if (fd_ < 0) throw std::runtime_error("Cannot open visualization socket");
      address_.sin_family = AF_INET; address_.sin_port = htons(port);
      address_.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      worker_ = std::thread([this] { run(); });
    }
    enabled_ = port != 0;
  }
  ~Visualization() {
    { std::lock_guard<std::mutex> lock(mutex_); stopped_ = true; pending_.reset(); }
    cv_.notify_one(); if (worker_.joinable()) worker_.join(); if (fd_ >= 0) close(fd_);
  }
  void publish(const nlohmann::json & packet) { if (enabled_) scene_.publish(packet); }
  void image(const Frame & frame, const nlohmann::json & overlay) {
    if (fd_ < 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (last_image_ && std::chrono::duration<double>(now - *last_image_).count() < 1 / image_hz_) return;
    last_image_ = now;
    // cv::Mat shares an immutable owned copy made by TalosClient; it is never the live mmap.
    { std::lock_guard<std::mutex> lock(mutex_);
      pending_ = ImageJob{frame.bgr, overlay, frame.generation, frame.timestamp_ns, frame.seq}; }
    cv_.notify_one();
  }
private:
  struct ImageJob { cv::Mat bgr; nlohmann::json overlay; uint64_t generation, ns, frame; };
  Telemetry scene_;
  double image_hz_;
  bool enabled_ = false, stopped_ = false;
  int fd_ = -1; sockaddr_in address_{};
  std::thread worker_; std::mutex mutex_; std::condition_variable cv_;
  std::optional<ImageJob> pending_;
  std::optional<std::chrono::steady_clock::time_point> last_image_;
  static void draw(cv::Mat & image, const nlohmann::json & box, cv::Scalar color, const std::string & label) {
    if (!box.contains("corners") || box["corners"].size() != 4) return;
    std::vector<cv::Point> points;
    for (const auto & p : box["corners"]) points.emplace_back(cvRound(p[0].get<double>()), cvRound(p[1].get<double>()));
    cv::polylines(image, points, true, color, 2, cv::LINE_AA);
    auto position = points[0]; position.y = std::max(18, position.y - 8);
    cv::putText(image, label, position, cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv::LINE_AA);
  }
  void run() {
    while (true) {
      ImageJob job;
      { std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return stopped_ || pending_.has_value(); });
        if (stopped_) return;
        job = std::move(*pending_); pending_.reset(); }
      try {
        auto annotated = job.bgr.clone();
        draw_tracking_graphics(annotated, job.overlay);
        for (const auto & d : job.overlay["detections"])
          draw(annotated, d, {60, 255, 40}, d["name"].get<std::string>() + " " +
            std::to_string(int(d["confidence"].get<double>() * 100)) + "%");
        if (!job.overlay["prediction"].is_null())
          draw(annotated, job.overlay["prediction"], {20, 220, 255}, "HERO PRED");
        cv::resize(annotated, annotated, {960, 720});
        std::vector<uchar> jpeg;
        if (!cv::imencode(".jpg", annotated, jpeg, {cv::IMWRITE_JPEG_QUALITY, 75}) || jpeg.size() > 2 * 1024 * 1024) continue;
        constexpr size_t chunk = 48000, header = 40;
        const uint16_t count = (jpeg.size() + chunk - 1) / chunk;
        for (uint16_t i = 0; i < count; ++i) {
          const auto bytes = std::min(chunk, jpeg.size() - i * chunk);
          std::vector<uint8_t> data(header + bytes); std::memcpy(data.data(), "HIMG", 4);
          const uint32_t version = 1, total = jpeg.size();
          std::memcpy(data.data()+4, &version, 4); std::memcpy(data.data()+8, &job.generation, 8);
          std::memcpy(data.data()+16, &job.ns, 8); std::memcpy(data.data()+24, &job.frame, 8);
          std::memcpy(data.data()+32, &total, 4); std::memcpy(data.data()+36, &i, 2);
          std::memcpy(data.data()+38, &count, 2); std::memcpy(data.data()+header, jpeg.data()+i*chunk, bytes);
          if (sendto(fd_, data.data(), data.size(), 0, reinterpret_cast<sockaddr *>(&address_), sizeof(address_)) < 0) break;
        }
      } catch (const cv::Exception &) { /* A dropped visualization frame must not stop control. */ }
    }
  }
};
} // namespace simulation
