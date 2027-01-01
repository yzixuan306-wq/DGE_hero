#include "controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace hero
{
namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr double kBulletRadius = 0.021;        // 42mm hero projectile radius (m)
constexpr double kBigArmorHalfWidth = 0.115;   // 230mm / 2
constexpr double kSmallArmorHalfWidth = 0.0675;  // 135mm / 2
constexpr double kArmorHalfHeight = 0.0625;    // 125mm / 2

bool finite(double x) { return std::isfinite(x); }
bool positive(double x) { return finite(x) && x > 0; }
bool non_negative(double x) { return finite(x) && x >= 0; }

struct Candidate
{
  bool valid = false;
  int id = -1;
  std::array<double, 3> point{};
  std::array<double, 3> armor_point{};
  double armor_yaw = 0;
  double barrel_yaw = 0;
  double barrel_pitch = 0;
  double radius = 0;
  double phase = 0;
  double miss = 0;
  double horizon = 0;
  tools::BallisticSolution ballistic;
};

Candidate solve_candidate(
  const TargetState & t, int id, bool spin, double delay, double speed,
  const std::array<double, 2> & self_vel, const Config & c,
  double initial_pitch_hint = std::numeric_limits<double>::quiet_NaN())
{
  const auto & x = t.x;
  const double vs_sq = self_vel[0] * self_vel[0] + self_vel[1] * self_vel[1];
  if (!finite(vs_sq) || vs_sq >= 0.81 * speed * speed) return {};
  const bool alternate = t.armor_count == 4 && id % 2 == 1;
  const double radius = x[8] + (alternate ? x[9] : 0);
  const double height_delta = alternate ? x[10] : 0;
  double flight = std::hypot(x[0], x[2]) / speed;
  double ground_speed = speed;
  double pitch_hint = initial_pitch_hint;
  Candidate result;
  for (int iteration = 0; iteration < 16; ++iteration) {
    const double horizon = delay + flight;
    const double cx = x[0] + x[1] * horizon, cy = x[2] + x[3] * horizon;
    const double az = x[4] + x[5] * horizon + height_delta;
    const double center_angle = std::atan2(cy, cx);
    const double angle = wrap_angle(x[6] + x[7] * horizon + 2 * pi * id / t.armor_count);
    const double ax = cx - radius * std::cos(angle);
    const double ay = cy - radius * std::sin(angle);
    // Fixed front intersection of the rotating ring; preserve each plate's radius and height.
    const double px = spin ? cx - radius * std::cos(center_angle) : ax;
    const double py = spin ? cy - radius * std::sin(center_angle) : ay;
    const double rel_dist = std::hypot(px, py);
    if (!finite(rel_dist) || rel_dist > c.max_range || rel_dist < 0.1) return {};
    // Target velocity (x[1], x[3]) is relative to the robot's gimbal frame (v_target - v_self),
    // so (px, py) is p_target(t_impact) - p_self(t_impact). Transform to ground/air displacement
    // from muzzle at launch to target at impact: p_target(t_impact) - p_self(t_launch).
    const double gx = px + self_vel[0] * flight;
    const double gy = py + self_vel[1] * flight;
    const double ground_dist = std::hypot(gx, gy);
    if (!finite(ground_dist) || ground_dist < 0.1) return {};
    auto ballistic = tools::solve_ballistic(ground_speed, ground_dist, az, c.ballistic, pitch_hint);
    if (!ballistic.valid) return {};
    pitch_hint = ballistic.pitch;

    // Solve ||s_g * u_g - self_vel|| = speed for exact ground-frame launch speed s_g.
    const double g_yaw = std::atan2(gy, gx);
    const double cos_pg = std::cos(ballistic.pitch);
    const double sin_pg = std::sin(ballistic.pitch);
    const double u_dot_vs = cos_pg * (std::cos(g_yaw) * self_vel[0] + std::sin(g_yaw) * self_vel[1]);
    const double disc = u_dot_vs * u_dot_vs + speed * speed - vs_sq;
    if (!finite(disc) || disc <= 0.0) return {};
    const double next_ground_speed = u_dot_vs + std::sqrt(disc);
    if (!finite(next_ground_speed) || next_ground_speed <= 0.1) return {};

    if (std::abs(ballistic.time - flight) < 1e-5 &&
        std::abs(next_ground_speed - ground_speed) < 1e-4) {
      const double vgx = ground_speed * cos_pg * std::cos(g_yaw);
      const double vgy = ground_speed * cos_pg * std::sin(g_yaw);
      const double vgz = ground_speed * sin_pg;
      const double vmx = vgx - self_vel[0];
      const double vmy = vgy - self_vel[1];
      const double vmz = vgz;
      const double vm_xy = std::hypot(vmx, vmy);
      if (!finite(vm_xy) || vm_xy < 1e-6) return {};
      result.valid = true;
      result.id = id;
      result.point = {px, py, az};
      result.armor_point = {ax, ay, az};
      result.armor_yaw = angle;
      result.barrel_yaw = std::atan2(vmy, vmx);
      result.barrel_pitch = std::atan2(vmz, vm_xy);
      result.radius = radius;
      result.phase = wrap_angle(angle - center_angle);
      result.miss = std::hypot(ax - px, ay - py);
      result.horizon = horizon;
      result.ballistic = ballistic;
      return result;
    }
    flight = ballistic.time;
    ground_speed = next_ground_speed;
  }
  return {};  // No command from an unconverged moving-target solution.
}

bool valid_target(const TargetState & t)
{
  for (double v : t.x) if (!finite(v)) return false;
  return t.identity >= 0 && (t.armor_count == 2 || t.armor_count == 3 || t.armor_count == 4) &&
         t.x[8] > 0.05 && t.x[8] < 0.5 &&
         (t.armor_count != 4 || (t.x[8] + t.x[9] > 0.05 && t.x[8] + t.x[9] < 0.5)) &&
         non_negative(t.phase_variance) && non_negative(t.speed_variance) &&
         finite(t.phase_speed_covariance) &&
         std::abs(t.phase_speed_covariance) <=
           std::sqrt(t.phase_variance) * std::sqrt(t.speed_variance) + 1e-12 &&
         non_negative(t.pos_variance_xy) && non_negative(t.vel_variance_xy) &&
         finite(t.pos_vel_cov_xy) &&
         std::abs(t.pos_vel_cov_xy) <=
           std::sqrt(t.pos_variance_xy) * std::sqrt(t.vel_variance_xy) + 1e-12 &&
         non_negative(t.pos_z_variance) && non_negative(t.vel_z_variance) &&
         finite(t.pos_vel_cov_z) &&
         std::abs(t.pos_vel_cov_z) <=
           std::sqrt(t.pos_z_variance) * std::sqrt(t.vel_z_variance) + 1e-12 &&
         finite(t.pos_phase_cov_xy) && finite(t.pos_omega_cov_xy) &&
         finite(t.vel_phase_cov_xy) && finite(t.vel_omega_cov_xy);
}

double compute_hit_probability(
  const TargetState & target, const Candidate & best, bool spin,
  double phase_std, double speed, double yaw_err, double pitch_err, const Config & config)
{
  const double half_w = target.is_big_armor ? kBigArmorHalfWidth : kSmallArmorHalfWidth;
  const double cos_facing = std::max(0.0, std::cos(best.phase));
  // Spherical 42mm projectile keeps constant radius perpendicular to the line of sight.
  const double half_w_eff = half_w * cos_facing - kBulletRadius;
  const double half_h_eff = kArmorHalfHeight - kBulletRadius;
  if (half_w_eff <= 0.0 || half_h_eff <= 0.0) return 0.0;

  const double h = best.horizon;
  const double h2 = h * h;
  const double pos_var_h = std::max(0.0,
    target.pos_variance_xy + 2.0 * h * target.pos_vel_cov_xy + h2 * target.vel_variance_xy);
  const double phase_var_ekf = std::max(0.0,
    target.phase_variance + 2.0 * h * target.phase_speed_covariance + h2 * target.speed_variance);
  const double extra_phase_var = std::max(0.0, phase_std * phase_std - phase_var_ekf);

  double cov_pos_phase = target.pos_phase_cov_xy +
    h * (target.pos_omega_cov_xy + target.vel_phase_cov_xy) +
    h2 * target.vel_omega_cov_xy;
  const double max_cross = std::sqrt(pos_var_h * phase_var_ekf);
  cov_pos_phase = std::clamp(cov_pos_phase, -max_cross, max_cross);

  // Armor lateral offset is p_center_perp - r * sin(phase); retaining EKF cross-covariance
  // cancels single-plate center/angle ambiguity instead of double-counting it.
  const double r_proj = best.radius * cos_facing;
  const double ekf_lat_var = std::max(0.0,
    pos_var_h + r_proj * r_proj * phase_var_ekf - 2.0 * r_proj * cov_pos_phase);
  const double sigma_h = std::sqrt(std::max(1e-8,
    ekf_lat_var + r_proj * r_proj * extra_phase_var));

  const double pos_var_z = std::max(0.0,
    target.pos_z_variance + 2.0 * h * target.pos_vel_cov_z + h2 * target.vel_z_variance);
  const double tf = best.ballistic.time;
  const double dz_dv = config.ballistic.gravity * tf * tf / std::max(1.0, speed);
  const double sigma_v = std::sqrt(std::max(1e-8,
    pos_var_z + (dz_dv * config.speed_std) * (dz_dv * config.speed_std)));

  const double horiz_range = std::hypot(best.point[0], best.point[1]);
  const double total_range = std::hypot(horiz_range, best.point[2]);
  const double lateral_miss = spin ? std::abs(best.radius * std::sin(best.phase)) : 0.0;
  const double mu_h = lateral_miss + std::abs(yaw_err) * horiz_range;
  const double mu_v = std::abs(pitch_err) * total_range;

  constexpr double kSqrt2 = 1.4142135623730950488;
  const double p_h = 0.5 * (
    std::erf((half_w_eff - mu_h) / (kSqrt2 * sigma_h)) +
    std::erf((half_w_eff + mu_h) / (kSqrt2 * sigma_h)));
  const double p_v = 0.5 * (
    std::erf((half_h_eff - mu_v) / (kSqrt2 * sigma_v)) +
    std::erf((half_h_eff + mu_v) / (kSqrt2 * sigma_v)));
  return std::clamp(p_h * p_v, 0.0, 1.0);
}
}  // namespace

double wrap_angle(double angle) { return std::remainder(angle, 2 * pi); }

Controller::Controller(Config c) : config_(c)
{
  if (!tools::valid_ballistic_config(c.ballistic) || !positive(c.min_speed) || !positive(c.max_speed) ||
      c.max_speed <= c.min_speed || c.max_speed > 100 ||
      !non_negative(c.fixed_speed) ||
      (c.fixed_speed > 0.0 && (c.fixed_speed < c.min_speed || c.fixed_speed > c.max_speed)) ||
      !finite(c.launch_delay) ||
      c.launch_delay < 0 || c.launch_delay > 2 ||
      !non_negative(c.launch_delay_std) || c.launch_delay_std > 0.5 ||
      !positive(c.max_frame_age) ||
      c.max_frame_age > 1 || !positive(c.max_range) || !positive(c.spin_threshold) ||
      !non_negative(c.spin_rate_hysteresis) || c.spin_rate_hysteresis >= c.spin_threshold ||
      c.spin_confirm_frames < 1 || c.spin_exit_confirm_frames < 1 ||
      !positive(c.high_spin_threshold) ||
      !positive(c.facing_tolerance) || c.facing_tolerance >= pi / 2 ||
      !positive(c.track_facing_tolerance) || c.track_facing_tolerance >= pi / 2 ||
      !positive(c.position_tolerance) || !non_negative(c.spin_hysteresis) ||
      !non_negative(c.plate_switch_hysteresis) || c.plate_switch_hysteresis >= pi / 2 ||
      c.plate_switch_confirm_frames < 1 ||
      c.spin_hysteresis >= pi / 2 || !non_negative(c.spin_height_lock_threshold) ||
      !non_negative(c.spin_window_dt) || c.spin_window_dt > 0.1 ||
      !positive(c.yaw_tolerance) || !positive(c.pitch_tolerance) ||
      !positive(c.alignment_tolerance) || !non_negative(c.max_gimbal_vel) ||
      !positive(c.max_phase_std) || !non_negative(c.process_noise_omega) ||
      !non_negative(c.speed_std) || c.speed_std > 10.0 ||
      !positive(c.speed_filter_alpha) || c.speed_filter_alpha > 1.0 ||
      !positive(c.speed_outlier_threshold) ||
      !non_negative(c.min_hit_probability) || c.min_hit_probability >= 1.0 ||
      !positive(c.min_interval) ||
      !finite(c.yaw_offset) || !finite(c.pitch_offset) || c.settle_frames < 1 ||
      c.temp_lost_hold_frames < 0)
    throw std::invalid_argument("Invalid hero configuration (check units, limits and finite values)");
}

void Controller::reset_tracking()
{
  identity_ = -1;
  settled_ = 0;
  locked_armor_id_ = -1;
  pending_armor_id_ = -1;
  pending_armor_frames_ = 0;
  locked_parity_ = -1;
  height_pair_locked_ = false;
  spin_active_ = false;
  spin_enter_frames_ = spin_exit_frames_ = 0;
  // Keep the timestamp watermark, speed filter and cooldown across target loss and mode changes.
}

void Controller::rollback_aborted_shot()
{
  if (can_rollback_shot_) {
    last_shot_ = prev_last_shot_;
    can_rollback_shot_ = false;
  }
}

Decision Controller::update(const Input & in)
{
  can_rollback_shot_ = false;
  Decision result;
  result.image_time = in.image_time;
  auto reject = [&](const char * reason) {
    reset_tracking();
    result.reason = reason;
    return result;
  };
  if (!finite(in.now) || !finite(in.image_time)) return reject("invalid_time");
  if (last_now_ && in.now <= *last_now_) return reject("nonmonotonic_time");
  const double control_dt = last_now_ ? (in.now - *last_now_) : 0.0;
  last_now_ = in.now;

  // Hardware shot confirmation updates cooldown regardless of tracking state.
  bool shot_count_incremented = false;
  if (in.shot_count.has_value()) {
    if (last_shot_count_.has_value() && *in.shot_count != *last_shot_count_) {
      last_shot_ = in.now;
      shot_count_incremented = true;
    }
    last_shot_count_ = *in.shot_count;
  }

  if (!in.enabled) return reject("disabled");
  if (!in.tracking || !in.target) return reject("not_tracking");
  if (in.now < in.image_time || in.now - in.image_time > config_.max_frame_age)
    return reject("stale_frame");

  const bool same_image = last_image_time_.has_value() && in.image_time == *last_image_time_;
  if (last_image_time_) {
    if (in.image_time < *last_image_time_) return reject("duplicate_frame");
    if (same_image && !config_.allow_duplicate_image_time) return reject("duplicate_frame");
  }

  if (config_.fixed_speed <= 0.0 &&
      (!finite(in.bullet_speed) || in.bullet_speed < config_.min_speed ||
       in.bullet_speed > config_.max_speed)) return reject("invalid_speed");
  if (!finite(in.gimbal_yaw) || !finite(in.gimbal_pitch) ||
      !finite(in.gimbal_yaw_vel) || !finite(in.gimbal_pitch_vel))
    return reject("invalid_gimbal");
  if (!finite(in.self_vel[0]) || !finite(in.self_vel[1])) return reject("invalid_self_vel");

  const auto & target = *in.target;
  if (!valid_target(target)) return reject("invalid_target");
  if (target.is_outpost && !config_.allow_outpost) return reject("outpost_disabled");

  // Use fixed YAML bullet speed when configured (>0); otherwise apply EWMA filter with spike
  // rejection on fresh telemetry measurements so 200Hz ticks do not collapse history.
  double effective_speed = (config_.fixed_speed > 0.0) ? config_.fixed_speed : in.bullet_speed;
  if (config_.fixed_speed <= 0.0 && config_.speed_filter_alpha < 1.0) {
    if (!filtered_speed_) {
      filtered_speed_ = in.bullet_speed;
      last_raw_speed_ = in.bullet_speed;
    } else {
      const bool speed_changed = !last_raw_speed_ ||
        std::abs(in.bullet_speed - *last_raw_speed_) > 1e-6;
      if (shot_count_incremented || speed_changed) {
        if (std::abs(in.bullet_speed - *filtered_speed_) <= config_.speed_outlier_threshold) {
          *filtered_speed_ = config_.speed_filter_alpha * in.bullet_speed +
            (1.0 - config_.speed_filter_alpha) * (*filtered_speed_);
        }
        last_raw_speed_ = in.bullet_speed;
      }
    }
    effective_speed = *filtered_speed_;
  }
  result.filtered_speed = effective_speed;

  if (identity_ != target.identity ||
      (last_image_time_ && in.image_time - *last_image_time_ > config_.max_frame_age)) {
    reset_tracking();
    identity_ = target.identity;
  }
  if (!same_image) {
    last_image_time_ = in.image_time;
    if (!in.temp_lost) {
      settled_ = std::min(settled_ + 1, config_.settle_frames);
    }
  }
  result.target_omega = target.x[7];

  const double spin_thresh = target.is_outpost
    ? std::min(config_.spin_threshold, 1.0)
    : config_.spin_threshold;
  const bool was_spin = spin_active_;
  if (!same_image && !in.temp_lost) {
    const double rate = std::abs(target.x[7]);
    if (!spin_active_) {
      spin_exit_frames_ = 0;
      spin_enter_frames_ = rate >= spin_thresh + config_.spin_rate_hysteresis
        ? spin_enter_frames_ + 1 : 0;
      if (spin_enter_frames_ >= config_.spin_confirm_frames) {
        spin_active_ = true;
        spin_enter_frames_ = 0;
      }
    } else {
      spin_enter_frames_ = 0;
      const double exit_rate = std::max(0.0, spin_thresh - config_.spin_rate_hysteresis);
      spin_exit_frames_ = rate < exit_rate ? spin_exit_frames_ + 1 : 0;
      if (spin_exit_frames_ >= config_.spin_exit_confirm_frames) {
        spin_active_ = false;
        spin_exit_frames_ = 0;
      }
    }
  }
  result.spin = spin_active_;
  if (result.spin != was_spin) {
    locked_armor_id_ = -1;
    pending_armor_id_ = -1;
    pending_armor_frames_ = 0;
  }
  const bool geometry_known = target.rotation_observed || target.is_outpost;
  const double delay = in.now - in.image_time + config_.launch_delay;

  // Until another plate has been observed (except symmetric outpost), only plate 0 is known.
  const int count = geometry_known ? target.armor_count : 1;

  // Optional single height-pair lock on fast-spinning 4-armor targets with hysteresis
  // around high_spin_threshold to prevent pitch chattering near the boundary.
  const bool height_pair_eligible = result.spin && !target.is_outpost && target.armor_count == 4 &&
    geometry_known && config_.spin_height_lock_threshold > 0.0 &&
    std::abs(target.x[10]) >= config_.spin_height_lock_threshold;
  const double high_spin_exit = std::max(
    spin_thresh, config_.high_spin_threshold - std::max(config_.spin_rate_hysteresis, 0.3));
  if (!height_pair_eligible) {
    height_pair_locked_ = false;
  } else if (!height_pair_locked_) {
    if (std::abs(target.x[7]) >= config_.high_spin_threshold) height_pair_locked_ = true;
  } else if (std::abs(target.x[7]) < high_spin_exit) {
    height_pair_locked_ = false;
  }
  const bool lock_height_pair = height_pair_locked_;
  if (!lock_height_pair) {
    locked_parity_ = -1;
  } else if (locked_parity_ < 0 && locked_armor_id_ >= 0) {
    // Bumpless handoff: keep the currently tracked height pair when entering high-spin lock.
    locked_parity_ = locked_armor_id_ % 2;
  }

  std::vector<Candidate> candidates;
  candidates.reserve(static_cast<std::size_t>(count));
  for (int id = 0; id < count; ++id) {
    if (lock_height_pair && locked_parity_ >= 0 && (id % 2) != locked_parity_) continue;
    auto cand = solve_candidate(
      target, id, result.spin, delay, effective_speed, in.self_vel, config_);
    if (cand.valid) candidates.push_back(cand);
  }
  if (candidates.empty()) return reject("no_solution");

  // If entering high-spin height-pair lock without a prior locked plate, pick the parity
  // whose pitch is closest to the current gimbal pitch (tie-break by smallest |phase|).
  if (lock_height_pair && locked_parity_ < 0) {
    int chosen_parity = -1;
    double best_pitch_diff = std::numeric_limits<double>::infinity();
    double best_abs_phase = std::numeric_limits<double>::infinity();
    for (const auto & cand : candidates) {
      const double cand_pitch = -(cand.barrel_pitch + config_.pitch_offset);
      const double pitch_diff = std::abs(cand_pitch - in.gimbal_pitch);
      const double abs_phase = std::abs(cand.phase);
      if (pitch_diff < best_pitch_diff - 1e-4 ||
          (std::abs(pitch_diff - best_pitch_diff) <= 1e-4 && abs_phase < best_abs_phase)) {
        best_pitch_diff = pitch_diff;
        best_abs_phase = abs_phase;
        chosen_parity = cand.id % 2;
      }
    }
    if (chosen_parity >= 0) {
      locked_parity_ = chosen_parity;
      candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [&](const Candidate & c) { return (c.id % 2) != locked_parity_; }),
        candidates.end());
    }
  }

  // Spinning targets keep their directional exit window, then immediately switch to the
  // next incoming plate (ignoring plates that have already passed exit_limit).
  Candidate best;
  if (result.spin) {
    const double spin_dir = target.x[7] >= 0.0 ? 1.0 : -1.0;
    const double exit_limit = config_.facing_tolerance + config_.spin_hysteresis;
    const double sector = 2.0 * pi / target.armor_count;
    const double effective_sector = lock_height_pair ? 2.0 * sector : sector;
    if (config_.spin_hysteresis > 0.0 && locked_armor_id_ >= 0) {
      for (const auto & cand : candidates) {
        if (cand.id == locked_armor_id_) {
          const double signed_phase = cand.phase * spin_dir;
          if (signed_phase <= exit_limit &&
              signed_phase >= -(effective_sector - config_.facing_tolerance)) {
            best = cand;
          }
          break;
        }
      }
    }
    if (!best.valid) {
      double best_wait_phase = std::numeric_limits<double>::infinity();
      for (const auto & cand : candidates) {
        const double signed_phase = cand.phase * spin_dir;
        if (signed_phase <= exit_limit) {
          // Plates with signed_phase in [-pi, exit_limit]: distance to zero-crossing along
          // spin direction is -signed_phase (negative inside [0, exit_limit] -> highest priority).
          const double wait_phase = -signed_phase;
          if (wait_phase < best_wait_phase) {
            best = cand;
            best_wait_phase = wait_phase;
          }
        }
      }
    }
  }
  if (!best.valid) {
    double best_score = std::numeric_limits<double>::infinity();
    for (const auto & cand : candidates) {
      const double score = std::abs(cand.phase);
      if (score < best_score) {
        best = cand;
        best_score = score;
      }
    }
  }

  // Outside spin mode, nearly tied adjacent plates must not alternate with yaw noise.
  // Confirm an improvement with fresh observations, not high-rate control predictions.
  if (!result.spin &&
      (config_.plate_switch_hysteresis > 0.0 || config_.plate_switch_confirm_frames > 1)) {
    const auto previous = std::find_if(candidates.begin(), candidates.end(),
      [&](const Candidate & cand) { return cand.id == locked_armor_id_; });
    if (previous != candidates.end() && previous->id != best.id &&
        std::abs(previous->phase) < pi / 2) {
      const bool improved = std::abs(previous->phase) - std::abs(best.phase) >
        config_.plate_switch_hysteresis;
      if (in.temp_lost || (!same_image && !improved)) {
        pending_armor_id_ = -1;
        pending_armor_frames_ = 0;
      } else if (!same_image) {
        if (pending_armor_id_ != best.id) {
          pending_armor_id_ = best.id;
          pending_armor_frames_ = 0;
        }
        ++pending_armor_frames_;
      }
      if (!improved || in.temp_lost || same_image ||
          pending_armor_frames_ < config_.plate_switch_confirm_frames) {
        best = *previous;
      }
    } else {
      pending_armor_id_ = -1;
      pending_armor_frames_ = 0;
    }
  }

  result.armor_id = best.id;
  locked_armor_id_ = best.id;
  if (pending_armor_id_ == best.id) {
    pending_armor_id_ = -1;
    pending_armor_frames_ = 0;
  }
  if (result.spin) {
    if (lock_height_pair && locked_parity_ < 0) locked_parity_ = best.id % 2;
  }

  result.aim_point = best.point;
  result.predicted_armor_point = best.armor_point;
  result.predicted_armor_yaw = best.armor_yaw;
  result.flight_time = best.ballistic.time;
  result.impact_phase = best.phase;

  // Phase uncertainty propagation including optional future angular process noise
  // and spin-rate-coupled launch latency jitter.
  const double h2 = best.horizon * best.horizon;
  const double process_var = 0.25 * h2 * h2 * config_.process_noise_omega;
  const double delay_phase_var = (target.x[7] * config_.launch_delay_std) *
    (target.x[7] * config_.launch_delay_std);
  const double variance = target.phase_variance +
    2.0 * best.horizon * target.phase_speed_covariance +
    h2 * target.speed_variance + process_var + delay_phase_var;
  if (!finite(variance) || variance < -1e-10) return reject("invalid_covariance");
  result.phase_std = std::sqrt(std::max(0.0, variance));

  const double yaw = wrap_angle(best.barrel_yaw + config_.yaw_offset);
  const double pitch = -(best.barrel_pitch + config_.pitch_offset);
  if (!finite(yaw) || !finite(pitch) || !finite(result.phase_std) ||
      -pitch < config_.ballistic.min_pitch || -pitch > config_.ballistic.max_pitch)
    return reject("invalid_solution");

  // Velocity feedforward via short-horizon warm-started finite difference.
  if (config_.enable_feedforward) {
    constexpr double kFfDt = 0.01;
    auto next_cand = solve_candidate(
      target, best.id, result.spin, delay + kFfDt, effective_speed, in.self_vel,
      config_, best.ballistic.pitch);
    if (next_cand.valid) {
      const double next_yaw = wrap_angle(next_cand.barrel_yaw + config_.yaw_offset);
      const double next_pitch = -(next_cand.barrel_pitch + config_.pitch_offset);
      result.yaw_vel = std::clamp(wrap_angle(next_yaw - yaw) / kFfDt, -10.0, 10.0);
      result.pitch_vel = std::clamp((next_pitch - pitch) / kFfDt, -10.0, 10.0);
    }
  }

  result.command = {true, false, yaw, pitch, 0.0, result.yaw_vel, result.pitch_vel};

  // Sub-frame zero-crossing check for spinning targets: cap by actual control_dt in
  // high-rate async loops to avoid firing on the early edge, and never falsify hit_probability.
  double window_dt = 0.0;
  if (config_.spin_window_dt > 0.0) {
    window_dt = (control_dt > 0.0 && config_.allow_duplicate_image_time)
      ? std::min(config_.spin_window_dt, control_dt)
      : config_.spin_window_dt;
  } else if (control_dt > 0.0 && config_.allow_duplicate_image_time) {
    window_dt = std::min(control_dt, 0.05);
  }
  bool subframe_crossing = false;
  if (result.spin && window_dt > 0.0) {
    const double half_sweep = target.x[7] * 0.5 * window_dt;
    if (std::abs(half_sweep) < pi / 2.0) {
      const double p_lo = best.phase - half_sweep;
      const double p_hi = best.phase + half_sweep;
      subframe_crossing = (p_lo * p_hi <= 0.0);
    }
  }

  const double yaw_err = wrap_angle(in.gimbal_yaw - yaw);
  const double pitch_err = in.gimbal_pitch - pitch;
  result.hit_probability = compute_hit_probability(
    target, best, result.spin, result.phase_std, effective_speed, yaw_err, pitch_err, config_);

  const double horizontal_range = std::hypot(best.point[0], best.point[1]);
  const double yaw_tolerance = std::min(config_.yaw_tolerance,
    std::atan2(config_.alignment_tolerance, horizontal_range));
  const double pitch_tolerance = std::min(config_.pitch_tolerance,
    std::atan2(config_.alignment_tolerance, std::hypot(horizontal_range, best.point[2])));

  const double max_miss = target.is_big_armor
    ? std::max(config_.position_tolerance, 0.06)
    : config_.position_tolerance;

  const double active_facing_tolerance = result.spin
    ? config_.facing_tolerance
    : std::max(config_.facing_tolerance, config_.track_facing_tolerance);
  const bool phase_and_pos_ok = subframe_crossing ||
    (std::abs(best.phase) <= active_facing_tolerance &&
     (!result.spin || best.miss <= max_miss));
  result.window_open = phase_and_pos_ok &&
    (!result.spin || (geometry_known && result.phase_std <= config_.max_phase_std));

  if (in.temp_lost) result.reason = "temp_lost_hold";
  else if (!result.window_open) result.reason = "outside_window";
  else if (settled_ < config_.settle_frames) result.reason = "settling";
  else if (config_.min_hit_probability > 0.0 &&
           result.hit_probability < config_.min_hit_probability) result.reason = "low_hit_prob";
  else if (std::abs(yaw_err) > yaw_tolerance ||
           std::abs(pitch_err) > pitch_tolerance) result.reason = "unaligned";
  else if (config_.max_gimbal_vel > 0.0 &&
           (std::abs(in.gimbal_yaw_vel - result.yaw_vel) > config_.max_gimbal_vel ||
            std::abs(in.gimbal_pitch_vel - result.pitch_vel) > config_.max_gimbal_vel))
    result.reason = "gimbal_moving";
  else if (!in.shooter_ready) result.reason = "shooter_not_ready";
  else if (!config_.auto_fire) result.reason = "auto_fire_off";
  else if (last_shot_ && in.now - *last_shot_ < config_.min_interval) result.reason = "cooldown";
  else {
    result.command.shoot = true;  // One update pulse; never schedule detached future writes.
    prev_last_shot_ = last_shot_;
    can_rollback_shot_ = true;
    last_shot_ = in.now;
    result.reason = "fire_pulse";
  }
  return result;
}
}  // namespace hero
