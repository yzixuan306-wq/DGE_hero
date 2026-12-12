#ifndef HERO__ADAPTER_HPP
#define HERO__ADAPTER_HPP

#include <array>
#include <chrono>
#include <cstdint>
#include <list>
#include <optional>
#include <string>

#include "controller.hpp"
#include "tasks/auto_aim/target.hpp"

namespace hero
{
Config load_config(const std::string & path);
double seconds(std::chrono::steady_clock::time_point time);

struct TelemetryExtras  // 遥测额外信息
{
  bool outpost_mode = false;
  double gimbal_yaw_vel = 0.0;   // 云台yaw速度
  double gimbal_pitch_vel = 0.0; // 云台pitch速度
  std::array<double, 2> self_vel{0.0, 0.0};  //底盘速度
  bool shooter_ready = true;  // 射击器是否准备绪
  std::optional<uint32_t> shot_count;
  std::optional<uint64_t> tracker_session;  // Native Tracker session_id when available.
};

// The adapter is the only bridge from SP25/Eigen/YAML types to the standalone controller.
class Adapter
{
public:
  explicit Adapter(const std::string & path);
  explicit Adapter(Config config);
  Decision update(
    const std::list<auto_aim::Target> & targets, const std::string & tracker_state,
    std::chrono::steady_clock::time_point image_time,
    std::chrono::steady_clock::time_point now, double speed, double yaw, double pitch,
    bool enabled, const TelemetryExtras & extras = {});
  // Observe each native Tracker result. Reset when the caller replaces its Tracker.
  void reset_tracking();
  void rollback_aborted_shot();
  int session_id() const { return session_id_; }
private:
  Controller controller_;
  int temp_lost_hold_frames_ = 0;
  int temp_lost_frames_ = 0;
  int session_id_ = 0;
  bool session_active_ = false;
  bool was_detecting_ = false;
  std::optional<uint64_t> last_tracker_session_;
  std::optional<std::chrono::steady_clock::time_point> last_image_time_;
};
}  // namespace hero
#endif
