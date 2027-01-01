#ifndef HERO__CONTROLLER_HPP
#define HERO__CONTROLLER_HPP

#include <array>
#include <cstdint>
#include <optional>

#include "io/command.hpp"
#include "tools/ballistics.hpp"

namespace hero
{
struct Config
{
  tools::BallisticConfig ballistic;
  bool auto_fire = false;
  bool allow_outpost = false;
  bool allow_duplicate_image_time = false;  // Enable for high-rate decoupled control loops.
  bool enable_feedforward = true;
  double min_speed = 10;
  double max_speed = 20;
  double fixed_speed = 0.0;           // m/s; >0 overrides telemetry bullet_speed with a fixed ballistic speed.
  double launch_delay = 0.15;
  double launch_delay_std = 0.0;      // s, trigger/feeder latency jitter for spin phase uncertainty
  double max_frame_age = 0.1;
  double max_range = 10;
  double spin_threshold = 1.5;
  double spin_rate_hysteresis = 0.0;  // rad/s, enter above threshold+margin, exit below threshold-margin.
  int spin_confirm_frames = 1;
  int spin_exit_confirm_frames = 1;
  double high_spin_threshold = 4.0;
  double facing_tolerance = 0.20;       // rad, spin-mode arrival facing window
  double track_facing_tolerance = 0.75; // rad, non-spin tracking facing window (~43 deg)
  double position_tolerance = 0.03;
  double spin_hysteresis = 0.0;             // rad, exit margin before switching spin plate
  double plate_switch_hysteresis = 0.0;     // rad, required facing improvement outside spin mode
  int plate_switch_confirm_frames = 1;      // Distinct observed images, never repeated control ticks.
  double spin_height_lock_threshold = 0.0;  // m, >0 locks single height pair on high spin
  double spin_window_dt = 0.0;              // s, >0 enables sub-frame zero-crossing check
  double yaw_tolerance = 0.01;
  double pitch_tolerance = 0.01;
  double alignment_tolerance = 0.03;  // m; angular caps above tighten with distance.
  double max_gimbal_vel = 0.0;        // rad/s; >0 checks gimbal velocity error before firing.
  double max_phase_std = 0.15;
  double process_noise_omega = 0.0;   // rad^2/s^4, future angular accel variance over horizon
  double speed_std = 0.0;             // m/s, muzzle velocity jitter for vertical dispersion
  double speed_filter_alpha = 1.0;    // (0, 1]; 1.0 disables EWMA speed filtering
  double speed_outlier_threshold = 3.0;  // m/s, reject sudden speed spikes when filtering
  double min_hit_probability = 0.0;   // [0, 1); 0 disables analytical hit-prob gate
  double min_interval = 0.7;
  double yaw_offset = 0;
  double pitch_offset = 0;
  int settle_frames = 5;
  int temp_lost_hold_frames = 0;  // >0 keeps smooth gimbal tracking (no fire) during brief temp_lost.
};

// Snapshot at image_time, in SP25's IMU/world frame. No device or ML dependencies.
struct TargetState
{
  // x vx y vy z vz angle omega radius radius_delta height_delta
  std::array<double, 11> x{};
  int armor_count = 4;
  int identity = -1;  // Tracking session identifier, not just armor class.
  bool rotation_observed = false;
  bool is_outpost = false;
  bool is_big_armor = false;
  double phase_variance = 0;
  double phase_speed_covariance = 0;
  double speed_variance = 0;
  double pos_variance_xy = 0;
  double pos_vel_cov_xy = 0;
  double vel_variance_xy = 0;
  double pos_z_variance = 0;
  double pos_vel_cov_z = 0;
  double vel_z_variance = 0;
  // Cross-covariances between LOS-perpendicular center (p_perp, v_perp) and (angle, omega).
  double pos_phase_cov_xy = 0;
  double pos_omega_cov_xy = 0;
  double vel_phase_cov_xy = 0;
  double vel_omega_cov_xy = 0;
};

struct Input
{
  std::optional<TargetState> target;
  double image_time = 0;  // All times use the same steady_clock epoch, seconds.
  double now = 0;
  double bullet_speed = 0;
  double gimbal_yaw = 0;
  double gimbal_pitch = 0;  // SP25: negative upwards.
  double gimbal_yaw_vel = 0;
  double gimbal_pitch_vel = 0;
  std::array<double, 2> self_vel{0.0, 0.0};  // World-frame chassis vx, vy (m/s).
  bool enabled = false;
  bool tracking = false;  // False for detecting, switching, lost (and temp_lost unless hold enabled).
  bool temp_lost = false;  // True when holding control through brief temp_lost; strictly blocks fire.
  bool shooter_ready = true;
  std::optional<uint32_t> shot_count;
};

struct Decision
{
  io::Command command{false, false, 0, 0};
  double image_time = 0;  // Steady-clock source frame, preserved with asynchronous results.
  std::array<double, 3> aim_point{};
  std::array<double, 3> predicted_armor_point{};  // Selected plate at impact, for visualization.
  double predicted_armor_yaw = 0;
  double flight_time = 0;
  double impact_phase = 0;
  double phase_std = 0;
  double hit_probability = 0;
  double yaw_vel = 0;
  double pitch_vel = 0;
  double filtered_speed = 0;
  bool spin = false;
  bool window_open = false;
  double target_omega = 0;
  int armor_id = -1;
  const char * reason = "disabled";
};

class Controller
{
public:
  explicit Controller(Config config);
  Decision update(const Input & input);
  // Preserve the shot cooldown across target loss and mode changes.
  void reset_tracking();
  // Roll back the software cooldown if the caller aborts a fire_pulse before transmission.
  void rollback_aborted_shot();
private:
  Config config_;
  int identity_ = -1;
  int settled_ = 0;
  int locked_armor_id_ = -1;
  int pending_armor_id_ = -1;
  int pending_armor_frames_ = 0;
  int locked_parity_ = -1;
  bool height_pair_locked_ = false;
  bool spin_active_ = false;
  int spin_enter_frames_ = 0;
  int spin_exit_frames_ = 0;
  std::optional<double> last_image_time_;
  std::optional<double> last_now_;
  std::optional<double> last_shot_;
  std::optional<double> prev_last_shot_;
  bool can_rollback_shot_ = false;
  std::optional<double> filtered_speed_;
  std::optional<double> last_raw_speed_;
  std::optional<uint32_t> last_shot_count_;
};
double wrap_angle(double angle);
}  // namespace hero
#endif
