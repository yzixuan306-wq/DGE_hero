#pragma once
#include <Eigen/Geometry>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace io
{
enum Mode
{
  idle,//空闲
  auto_aim,
  small_buff,
  big_buff,
  outpost    //前哨站
};
const std::vector<std::string> MODES = {"idle", "auto_aim", "small_buff", "big_buff", "outpost"};

// Thread-safe telemetry snapshot; empty timestamps mean unavailable data.
struct CBoardState
{
  double bullet_speed = 0;
  Mode mode = Mode::idle;
  double ft_angle = 0;
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  double yaw_vel = 0;       // rad/s, estimated from IMU stream
  double pitch_vel = 0;     // rad/s, estimated from IMU stream
  double vx_self = 0;       // m/s, world-frame chassis velocity (extended status)
  double vy_self = 0;       // m/s, world-frame chassis velocity (extended status)
  bool shooter_ready = true;
  std::optional<uint32_t> shot_count;
  std::chrono::steady_clock::time_point imu_time{};
  std::chrono::steady_clock::time_point status_time{};
};

}  // namespace io
