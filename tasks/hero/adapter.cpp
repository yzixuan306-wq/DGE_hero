#include "adapter.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hero
{
namespace
{
template <typename T>
void load_optional(const YAML::Node & node, const char * key, T & dst)
{
  if (node[key]) dst = node[key].as<T>();
}
}  // namespace

Config load_config(const std::string & path)
{
  const auto root = YAML::LoadFile(path);
  const auto yaml = root["hero"];
  if (!yaml || !yaml.IsMap()) throw std::invalid_argument("Missing hero configuration block");
  Config c;
  // Required keys deliberately catch incomplete profiles instead of inheriting infantry values.
  c.auto_fire = yaml["auto_fire"].as<bool>();
  c.min_speed = yaml["min_speed"].as<double>();
  c.max_speed = yaml["max_speed"].as<double>();
  c.launch_delay = yaml["launch_delay"].as<double>();
  c.max_frame_age = yaml["max_frame_age"].as<double>();
  c.max_range = yaml["max_range"].as<double>();
  c.spin_threshold = yaml["spin_threshold"].as<double>();
  c.facing_tolerance = yaml["facing_tolerance"].as<double>();
  c.position_tolerance = yaml["position_tolerance"].as<double>();
  c.yaw_tolerance = yaml["yaw_tolerance"].as<double>();
  c.pitch_tolerance = yaml["pitch_tolerance"].as<double>();
  c.alignment_tolerance = yaml["alignment_tolerance"].as<double>();
  c.max_phase_std = yaml["max_phase_std"].as<double>();
  c.min_interval = yaml["min_interval"].as<double>();
  c.yaw_offset = yaml["yaw_offset"].as<double>();
  c.pitch_offset = yaml["pitch_offset"].as<double>();
  c.settle_frames = yaml["settle_frames"].as<int>();

  // Optional P0/P1/P2 Hero keys (preserve backwards compatibility with minimal YAML).
  load_optional(yaml, "allow_outpost", c.allow_outpost);
  load_optional(yaml, "allow_duplicate_image_time", c.allow_duplicate_image_time);
  load_optional(yaml, "enable_feedforward", c.enable_feedforward);
  load_optional(yaml, "launch_delay_std", c.launch_delay_std);
  load_optional(yaml, "track_facing_tolerance", c.track_facing_tolerance);
  load_optional(yaml, "high_spin_threshold", c.high_spin_threshold);
  load_optional(yaml, "spin_rate_hysteresis", c.spin_rate_hysteresis);
  load_optional(yaml, "spin_confirm_frames", c.spin_confirm_frames);
  load_optional(yaml, "spin_exit_confirm_frames", c.spin_exit_confirm_frames);
  load_optional(yaml, "spin_hysteresis", c.spin_hysteresis);
  load_optional(yaml, "plate_switch_hysteresis", c.plate_switch_hysteresis);
  load_optional(yaml, "plate_switch_confirm_frames", c.plate_switch_confirm_frames);
  load_optional(yaml, "spin_height_lock_threshold", c.spin_height_lock_threshold);
  load_optional(yaml, "spin_window_dt", c.spin_window_dt);
  load_optional(yaml, "max_gimbal_vel", c.max_gimbal_vel);
  load_optional(yaml, "process_noise_omega", c.process_noise_omega);
  load_optional(yaml, "fixed_speed", c.fixed_speed);
  load_optional(yaml, "speed_std", c.speed_std);
  load_optional(yaml, "speed_filter_alpha", c.speed_filter_alpha);
  load_optional(yaml, "speed_outlier_threshold", c.speed_outlier_threshold);
  load_optional(yaml, "min_hit_probability", c.min_hit_probability);
  load_optional(yaml, "temp_lost_hold_frames", c.temp_lost_hold_frames);

  const auto ballistic = yaml["ballistic"];
  c.ballistic.gravity = ballistic["gravity"].as<double>();
  c.ballistic.drag = ballistic["drag"].as<double>();
  c.ballistic.min_pitch = ballistic["min_pitch"].as<double>();
  c.ballistic.max_pitch = ballistic["max_pitch"].as<double>();
  c.ballistic.max_time = ballistic["max_time"].as<double>();
  c.ballistic.step = ballistic["step"].as<double>();
  load_optional(ballistic, "muzzle_length", c.ballistic.muzzle_length);
  load_optional(ballistic, "muzzle_offset_z", c.ballistic.muzzle_offset_z);

  Controller validate(c);
  return c;
}

double seconds(std::chrono::steady_clock::time_point time)
{
  return std::chrono::duration<double>(time.time_since_epoch()).count();
}

Adapter::Adapter(const std::string & path) : Adapter(load_config(path)) {}

Adapter::Adapter(Config config)
: controller_(config), temp_lost_hold_frames_(config.temp_lost_hold_frames) {}

void Adapter::reset_tracking()
{
  controller_.reset_tracking();
  temp_lost_frames_ = 0;
  session_active_ = false;
  was_detecting_ = false;
  last_tracker_session_.reset();
  // Keep the session counter and frame watermark across target loss and mode changes.
}

void Adapter::rollback_aborted_shot()
{
  controller_.rollback_aborted_shot();
}

Decision Adapter::update(
  const std::list<auto_aim::Target> & targets, const std::string & tracker_state,
  std::chrono::steady_clock::time_point image_time,
  std::chrono::steady_clock::time_point now, double speed, double yaw, double pitch, bool enabled,
  const TelemetryExtras & extras)
{
  Input input;
  input.image_time = seconds(image_time);
  input.now = seconds(now);
  input.bullet_speed = speed;
  input.gimbal_yaw = yaw;
  input.gimbal_pitch = pitch;
  input.gimbal_yaw_vel = extras.gimbal_yaw_vel;
  input.gimbal_pitch_vel = extras.gimbal_pitch_vel;
  input.self_vel = extras.self_vel;
  input.enabled = enabled;
  const bool is_new_image = !last_image_time_ || image_time > *last_image_time_;
  if (tracker_state == "tracking") {
    temp_lost_frames_ = 0;
  } else if (tracker_state == "temp_lost") {
    if (is_new_image) ++temp_lost_frames_;
  } else {
    temp_lost_frames_ = 0;
  }
  const bool hold_temp_lost =
    tracker_state == "temp_lost" && session_active_ && temp_lost_hold_frames_ > 0 &&
    temp_lost_frames_ <= temp_lost_hold_frames_;
  input.tracking = (tracker_state == "tracking") || hold_temp_lost;
  input.temp_lost = hold_temp_lost;
  input.shooter_ready = extras.shooter_ready;
  input.shot_count = extras.shot_count;

  if (!targets.empty()) {
    const auto & target = targets.front();
    const bool is_outpost = target.name == auto_aim::ArmorName::outpost;
    // Only adapt outpost targets when explicitly in outpost mode; vehicle mode rejects outpost.
    if (!is_outpost || extras.outpost_mode) {
      const auto x = target.ekf_x();
      const auto & p = target.ekf().P;
      if (x.size() == 11 && p.rows() == 11 && p.cols() == 11 && x.allFinite() && p.allFinite()) {
        TargetState state;
        for (int i = 0; i < 11; ++i) state.x[i] = x[i];
        state.armor_count = static_cast<int>(target.armor_xyza_list().size());
        state.rotation_observed = target.jumped;
        state.is_outpost = is_outpost;
        state.is_big_armor = target.armor_type == auto_aim::ArmorType::big;
        state.phase_variance = std::max(0.0, p(6, 6));
        state.speed_variance = std::max(0.0, p(7, 7));
        const double max_phase_cov = std::sqrt(state.phase_variance * state.speed_variance);
        state.phase_speed_covariance = std::clamp(
          (p(6, 7) + p(7, 6)) / 2.0, -max_phase_cov, max_phase_cov);

        // Project horizontal position/velocity uncertainty perpendicular to line-of-sight.
        const double r_xy = std::hypot(x[0], x[2]);
        const double ux = r_xy > 1e-6 ? (-x[2] / r_xy) : 0.0;
        const double uy = r_xy > 1e-6 ? (x[0] / r_xy) : 1.0;
        const double pos_var =
          ux * ux * p(0, 0) + 2.0 * ux * uy * p(0, 2) + uy * uy * p(2, 2);
        const double vel_var =
          ux * ux * p(1, 1) + 2.0 * ux * uy * p(1, 3) + uy * uy * p(3, 3);
        const double pv_cov =
          ux * ux * p(0, 1) + ux * uy * (p(0, 3) + p(2, 1)) + uy * uy * p(2, 3);
        state.pos_variance_xy = std::max(0.0, pos_var);
        state.vel_variance_xy = std::max(0.0, vel_var);
        const double max_pv_cov = std::sqrt(state.pos_variance_xy * state.vel_variance_xy);
        state.pos_vel_cov_xy = std::clamp(pv_cov, -max_pv_cov, max_pv_cov);

        state.pos_z_variance = std::max(0.0, p(4, 4));
        state.vel_z_variance = std::max(0.0, p(5, 5));
        const double max_zv_cov = std::sqrt(state.pos_z_variance * state.vel_z_variance);
        state.pos_vel_cov_z = std::clamp(
          (p(4, 5) + p(5, 4)) / 2.0, -max_zv_cov, max_zv_cov);

        // Preserve center-to-angle/omega cross-covariance perpendicular to LOS so single-plate
        // tracking does not double-count correlated center and phase uncertainties.
        auto sym_p = [&](int r, int c) { return 0.5 * (p(r, c) + p(c, r)); };
        state.pos_phase_cov_xy = ux * sym_p(0, 6) + uy * sym_p(2, 6);
        state.pos_omega_cov_xy = ux * sym_p(0, 7) + uy * sym_p(2, 7);
        state.vel_phase_cov_xy = ux * sym_p(1, 6) + uy * sym_p(3, 6);
        state.vel_omega_cov_xy = ux * sym_p(1, 7) + uy * sym_p(3, 7);

        input.target = state;
      }
    }
  }
  // Keep hero-specific session bookkeeping outside the native Tracker, preferring
  // explicit tracker_session passthrough when supplied by the caller.
  const bool eligible = enabled && input.target &&
    (tracker_state == "detecting" || tracker_state == "tracking" || tracker_state == "temp_lost");
  if (!eligible) {
    session_active_ = false;
    last_tracker_session_.reset();
  }
  if (!last_image_time_ || image_time > *last_image_time_) {
    // Native Tracker starts a new detection after a gap longer than 100 ms,
    // including a gap while it is already in the detecting state.
    const bool gap = last_image_time_ &&
      image_time - *last_image_time_ > std::chrono::milliseconds(100);
    const bool detecting = tracker_state == "detecting";
    const bool tracker_session_changed = extras.tracker_session.has_value() &&
      (!last_tracker_session_.has_value() || *extras.tracker_session != *last_tracker_session_);
    if (eligible && (!session_active_ || tracker_session_changed ||
                     (!extras.tracker_session.has_value() && detecting && (!was_detecting_ || gap)))) {
      session_id_ = session_id_ == std::numeric_limits<int>::max() ? 0 : session_id_ + 1;
      session_active_ = true;
    }
    if (eligible && extras.tracker_session.has_value()) {
      last_tracker_session_ = *extras.tracker_session;
    }
    was_detecting_ = detecting;
    last_image_time_ = image_time;
  }
  if (input.target) input.target->identity = session_id_;
  return controller_.update(input);
}
}  // namespace hero
