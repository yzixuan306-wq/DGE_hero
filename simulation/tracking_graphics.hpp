#pragma once
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include "simulation/talos_client.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"

namespace simulation {
// White image-space outlines of the EKF's current armor estimates.
// Shared by the Bevy preview and recorded image, using the source frame calibration.
inline nlohmann::json tracking_graphics(const Frame & frame, const auto_aim::Target & target,
    const auto_aim::Solver & solver) {
  auto graphics = nlohmann::json::array();
  const auto x = target.ekf_x();
  if (x.size() != 11 || !x.allFinite() || !frame.K.allFinite() ||
      frame.K(0, 0) <= 0 || frame.K(1, 1) <= 0 || !frame.D.allFinite()) return graphics;
  int id = 0;
  for (const auto & plate : target.armor_xyza_list()) {
    const int armor_id = id++;
    const Eigen::Vector3d optical = frame.camera_to_gun.transpose() *
      (frame.gun_to_world.conjugate() * plate.head<3>() - frame.camera_relative_muzzle);
    if (!optical.allFinite() || optical.z() <= 0.2 || !plate.allFinite()) continue;
    const auto points = solver.reproject_armor(plate.head<3>(), plate[3], target.armor_type, target.name);
    if (points.size() != 4 || !std::all_of(points.begin(), points.end(), [](cv::Point2f p) {
          return std::isfinite(p.x) && std::isfinite(p.y) && std::abs(p.x) < 1e6 && std::abs(p.y) < 1e6;
        })) continue;
    auto segments = nlohmann::json::array();
    for (size_t i = 0; i < 4; ++i) {
      const auto a = points[i], b = points[(i + 1) % 4];
      segments.push_back({{a.x, a.y}, {b.x, b.y}});
    }
    const auto anchor = *std::min_element(points.begin(), points.end(),
      [](cv::Point2f a, cv::Point2f b) { return a.y < b.y; });
    graphics.push_back({{"segments", segments}, {"color", {1.0, 1.0, 1.0}}, {"label", ""},
      {"anchor", {anchor.x, anchor.y}}, {"kind", "ekf_plate"}, {"armor_id", armor_id}});
  }
  return graphics;
}
} // namespace simulation
