#pragma once
#include <algorithm>
#include <cmath>
#include <list>
#include <nlohmann/json.hpp>
#include "simulation/talos_client.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/hero/controller.hpp"
#include "simulation/tracking_graphics.hpp"

namespace simulation {
inline nlohmann::json empty_prediction_overlay(uint64_t image_ns) {
  return {{"version", 1}, {"source", "hero"}, {"image_timestamp_ns", image_ns},
    {"width", 1440}, {"height", 1080}, {"prediction", nullptr},
    {"detections", nlohmann::json::array()}, {"graphics", nlohmann::json::array()}};
}

// Snapshot detector output before the tracker removes colors, sorts, or changes armors.
// Armor::points already includes the detector's ROI-to-full-image offset.
inline nlohmann::json detection_overlays(const std::list<auto_aim::Armor> & armors) {
  auto detections = nlohmann::json::array();
  for (const auto & armor : armors) {
    if (detections.size() >= 32) break;
    const int color = static_cast<int>(armor.color), name = static_cast<int>(armor.name);
    const int type = static_cast<int>(armor.type);
    if (armor.points.size() != 4 || !std::isfinite(armor.confidence) ||
        armor.confidence < 0 || armor.confidence > 1 ||
        color < 0 || color >= static_cast<int>(auto_aim::COLORS.size()) ||
        name < 0 || name >= static_cast<int>(auto_aim::ARMOR_NAMES.size()) ||
        type < 0 || type >= static_cast<int>(auto_aim::ARMOR_TYPES.size())) continue;
    auto corners = nlohmann::json::array();
    for (const auto & point : armor.points) {
      if (!std::isfinite(point.x) || !std::isfinite(point.y)) break;
      corners.push_back({point.x, point.y});
    }
    if (corners.size() != 4) continue;
    detections.push_back({{"corners", corners}, {"confidence", armor.confidence},
      {"name", auto_aim::ARMOR_NAMES[name]}, {"color", auto_aim::COLORS[color]},
      {"armor_type", auto_aim::ARMOR_TYPES[type]}});
  }
  return detections;
}

// Project the controller's selected future plate using the calibration of its input frame.
// In spin mode the firing intersection is not the predicted plate position.
inline nlohmann::json prediction_overlay(
  const Frame & frame, const hero::Decision & decision,
  const std::list<auto_aim::Target> & targets, const auto_aim::Solver & solver, bool sent) {
  auto packet = empty_prediction_overlay(frame.timestamp_ns);
  packet["frame"] = frame.seq;
  packet["generation"] = frame.generation;
  const double capture_time = std::chrono::duration<double>(frame.capture_time.time_since_epoch()).count();
  packet["capture_time"] = capture_time;
  packet["decision_image_time"] = decision.image_time;
  packet["width"] = frame.bgr.cols;
  packet["height"] = frame.bgr.rows;
  if (sent && !targets.empty())
    packet["graphics"] = tracking_graphics(frame, targets.front(), solver);
  if (!sent || !decision.command.control || targets.empty() || decision.armor_id < 0 ||
      !std::isfinite(decision.image_time) || std::abs(decision.image_time - capture_time) > 1e-6)
    return packet;
  const auto & p = decision.predicted_armor_point;
  const Eigen::Vector3d point(p[0], p[1], p[2]);
  const Eigen::Vector3d optical = frame.camera_to_gun.transpose() *
    (frame.gun_to_world.conjugate() * point - frame.camera_relative_muzzle);
  // Keep the entire plate away from the camera plane before perspective projection.
  if (!optical.allFinite() || optical.z() <= 0.2 || !std::isfinite(decision.predicted_armor_yaw))
    return packet;
  const auto & target = targets.front();
  const auto corners = solver.reproject_armor(point, decision.predicted_armor_yaw,
    target.armor_type, target.name);
  if (corners.size() != 4) return packet;
  auto projected_corners = nlohmann::json::array();
  float left = corners[0].x, right = left, top = corners[0].y, bottom = top;
  for (const auto & corner : corners) {
    if (!std::isfinite(corner.x) || !std::isfinite(corner.y)) return packet;
    projected_corners.push_back({corner.x, corner.y});
    left = std::min(left, corner.x); right = std::max(right, corner.x);
    top = std::min(top, corner.y); bottom = std::max(bottom, corner.y);
  }
  packet["prediction"] = {{"corners", projected_corners},
    {"bounds", {left, top, right, bottom}},
    {"armor_id", decision.armor_id}};
  return packet;
}
} // namespace simulation
