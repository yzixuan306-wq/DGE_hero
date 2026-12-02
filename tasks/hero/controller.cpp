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
  std::array<double, 3> compensated_point{};
  std::array<double, 3> armor_point{};
  double armor_yaw = 0;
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
  const bool alternate = t.armor_count == 4 && id % 2 == 1;
  const double radius = x[8] + (alternate ? x[9] : 0);
  const double height_delta = alternate ? x[10] : 0;
  double flight = std::hypot(x[0], x[2]) / speed;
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
    // Compensate world-frame chassis velocity inherited by the projectile at launch.
    const double px_comp = px - self_vel[0] * flight;
    const double py_comp = py - self_vel[1] * flight;
    const double distance = std::hypot(px_comp, py_comp);
    if (!finite(distance) || distance > c.max_range || distance < 0.1) return {};
    auto ballistic = tools::solve_ballistic(speed, distance, az, c.ballistic, pitch_hint);
    if (!ballistic.valid) return {};
    pitch_hint = ballistic.pitch;
    if (std::abs(ballistic.time - flight) < 0.0001) {
      result.valid = true;
      result.id = id;
      result.point = {px, py, az};
      result.armor_point = {ax, ay, az};
      result.armor_yaw = angle;
      result.compensated_point = {px_comp, py_comp, az};
      result.radius = radius;
      result.phase = wrap_angle(angle - center_angle);
      result.miss = std::hypot(ax - px, ay - py);
      result.horizon = horizon;
      result.ballistic = ballistic;
      return result;
    }
    flight = ballistic.time;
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
           std::sqrt(t.pos_variance_xy) * std::sqrt(t.vel_variance_xy) + 1e-12;
}

double compute_hit_probability(
  const TargetState & target, const Candidate & best, double effective_phase,
  double effective_miss, double phase_std, double speed, const Config & config)
{
  const double half_w = target.is_big_armor ? kBigArmorHalfWidth : kSmallArmorHalfWidth;
  const double cos_facing = std::max(0.0, std::cos(effective_phase));
  const double w_eff = std::max(0.0, (half_w - kBulletRadius) * cos_facing - effective_miss);
  const double h_eff = std::max(0.0, kArmorHalfHeight - kBulletRadius);
  if (w_eff <= 0.0 || h_eff <= 0.0) return 0.0;

  const double pos_var = target.pos_variance_xy +
    2.0 * best.horizon * target.pos_vel_cov_xy +
    best.horizon * best.horizon * target.vel_variance_xy;
  const double arc_std = best.radius * phase_std;
  const double sigma_h = std::sqrt(std::max(1e-8, std::max(0.0, pos_var) + arc_std * arc_std));

  const double tf = best.ballistic.time;
  const double dz_dv = config.ballistic.gravity * tf * tf / std::max(1.0, speed);
  const double sigma_v = std::sqrt(std::max(1e-8, (dz_dv * config.speed_std) * (dz_dv * config.speed_std)));

  constexpr double kSqrt2 = 1.4142135623730950488;
  const double p_h = std::erf(w_eff / (kSqrt2 * sigma_h));
  const double p_v = std::erf(h_eff / (kSqrt2 * sigma_v));
  return std::clamp(p_h * p_v, 0.0, 1.0);
}
}  // namespace

double wrap_angle(double angle) { return std::remainder(angle, 2 * pi); }

Controller::Controller(Config c) : config_(c)
{
  if (!tools::valid_ballistic_config(c.ballistic) || !positive(c.min_speed) || !positive(c.max_speed) ||
      c.max_speed <= c.min_speed || c.max_speed > 100 || !finite(c.launch_delay) ||
      c.launch_delay < 0 || c.launch_delay > 2 || !positive(c.max_frame_age) ||
      c.max_frame_age > 1 || !positive(c.max_range) || !positive(c.spin_threshold) ||
      !non_negative(c.spin_rate_hysteresis) || c.spin_rate_hysteresis >= c.spin_threshold ||
      c.spin_confirm_frames < 1 || c.spin_exit_confirm_frames < 1 ||
      !positive(c.high_spin_threshold) ||
      !positive(c.facing_tolerance) || c.facing_tolerance >= pi / 2 ||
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
  spin_active_ = false;
  spin_enter_frames_ = spin_exit_frames_ = 0;
  // Keep the timestamp watermark, speed filter and cooldown across target loss and mode changes.
}

Decision Controller::update(const Input & in)
{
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
  if (in.shot_count.has_value()) {
    if (last_shot_count_.has_value() && *in.shot_count != *last_shot_count_) {
      last_shot_ = in.now;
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

  if (!finite(in.bullet_speed) || in.bullet_speed < config_.min_speed ||
      in.bullet_speed > config_.max_speed) return reject("invalid_speed");
  if (!finite(in.gimbal_yaw) || !finite(in.gimbal_pitch) ||
      !finite(in.gimbal_yaw_vel) || !finite(in.gimbal_pitch_vel))
    return reject("invalid_gimbal");
  if (!finite(in.self_vel[0]) || !finite(in.self_vel[1])) return reject("invalid_self_vel");

  const auto & target = *in.target;
  if (!valid_target(target)) return reject("invalid_target");
  if (target.is_outpost && !config_.allow_outpost) return reject("outpost_disabled");

  // EWMA bullet speed filter with spike rejection.
  double effective_speed = in.bullet_speed;
  if (config_.speed_filter_alpha < 1.0) {
    if (!filtered_speed_) {
      filtered_speed_ = in.bullet_speed;
    } else if (std::abs(in.bullet_speed - *filtered_speed_) <= config_.speed_outlier_threshold) {
      *filtered_speed_ = config_.speed_filter_alpha * in.bullet_speed +
        (1.0 - config_.speed_filter_alpha) * (*filtered_speed_);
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
  if (!same_image) {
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

  // Optional single height-pair lock on fast-spinning 4-armor targets with large height delta.
  const bool lock_height_pair = result.spin && !target.is_outpost && target.armor_count == 4 &&
    geometry_known && config_.spin_height_lock_threshold > 0.0 &&
    std::abs(target.x[10]) >= config_.spin_height_lock_threshold &&
    std::abs(target.x[7]) >= config_.high_spin_threshold;
  if (!lock_height_pair) locked_parity_ = -1;

  std::vector<Candidate> candidates;
  candidates.reserve(static_cast<std::size_t>(count));
  for (int id = 0; id < count; ++id) {
    if (lock_height_pair && locked_parity_ >= 0 && (id % 2) != locked_parity_) continue;
    auto cand = solve_candidate(
      target, id, result.spin, delay, effective_speed, in.self_vel, config_);
    if (cand.valid) candidates.push_back(cand);
  }
  if (candidates.empty()) return reject("no_solution");

  // Spinning targets keep their directional exit window.
  Candidate best;
  if (result.spin && config_.spin_hysteresis > 0.0 && locked_armor_id_ >= 0) {
    const double spin_dir = target.x[7] >= 0.0 ? 1.0 : -1.0;
    const double exit_limit = config_.facing_tolerance + config_.spin_hysteresis;
    const double sector = 2.0 * pi / target.armor_count;
    for (const auto & cand : candidates) {
      if (cand.id == locked_armor_id_) {
        const double signed_phase = cand.phase * spin_dir;
        if (signed_phase <= exit_limit && signed_phase >= -(sector - config_.facing_tolerance)) {
          best = cand;
        }
        break;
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

  // Phase uncertainty propagation including optional future angular process noise.
  const double h2 = best.horizon * best.horizon;
  const double process_var = 0.25 * h2 * h2 * config_.process_noise_omega;
  const double variance = target.phase_variance +
    2.0 * best.horizon * target.phase_speed_covariance +
    h2 * target.speed_variance + process_var;
  if (!finite(variance) || variance < -1e-10) return reject("invalid_covariance");
  result.phase_std = std::sqrt(std::max(0.0, variance));

  const double yaw = wrap_angle(
    std::atan2(best.compensated_point[1], best.compensated_point[0]) + config_.yaw_offset);
  const double pitch = -(best.ballistic.pitch + config_.pitch_offset);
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
      const double next_yaw = wrap_angle(
        std::atan2(next_cand.compensated_point[1], next_cand.compensated_point[0]) +
        config_.yaw_offset);
      const double next_pitch = -(next_cand.ballistic.pitch + config_.pitch_offset);
      result.yaw_vel = std::clamp(wrap_angle(next_yaw - yaw) / kFfDt, -10.0, 10.0);
      result.pitch_vel = std::clamp((next_pitch - pitch) / kFfDt, -10.0, 10.0);
    }
  }

  result.command = {true, false, yaw, pitch, 0.0, result.yaw_vel, result.pitch_vel};

  // Sub-frame zero-crossing check for spinning targets to prevent low-FPS window skipping.
  double effective_phase = best.phase;
  double effective_miss = best.miss;
  const double window_dt = config_.spin_window_dt > 0.0
    ? config_.spin_window_dt
    : (control_dt > 0.0 && config_.allow_duplicate_image_time ? std::min(control_dt, 0.05) : 0.0);
  if (result.spin && window_dt > 0.0) {
    const double half_sweep = target.x[7] * 0.5 * window_dt;
    if (std::abs(half_sweep) < pi / 2.0) {
      const double p_lo = best.phase - half_sweep;
      const double p_hi = best.phase + half_sweep;
      if (p_lo * p_hi <= 0.0) {
        effective_phase = 0.0;
        effective_miss = 0.0;
      }
    }
  }

  result.hit_probability = compute_hit_probability(
    target, best, effective_phase, effective_miss, result.phase_std, effective_speed, config_);

  const double horizontal_range = std::hypot(best.compensated_point[0], best.compensated_point[1]);
  const double yaw_tolerance = std::min(config_.yaw_tolerance,
    std::atan2(config_.alignment_tolerance, horizontal_range));
  const double pitch_tolerance = std::min(config_.pitch_tolerance,
    std::atan2(config_.alignment_tolerance, std::hypot(horizontal_range, best.compensated_point[2])));

  const double max_miss = target.is_big_armor
    ? std::max(config_.position_tolerance, 0.06)
    : config_.position_tolerance;

  result.window_open = std::abs(effective_phase) <= config_.facing_tolerance &&
    (!result.spin || (geometry_known && effective_miss <= max_miss &&
                     result.phase_std <= config_.max_phase_std));

  if (in.temp_lost) result.reason = "temp_lost_hold";
  else if (!result.window_open) result.reason = "outside_window";
  else if (settled_ < config_.settle_frames) result.reason = "settling";
  else if (config_.min_hit_probability > 0.0 &&
           result.hit_probability < config_.min_hit_probability) result.reason = "low_hit_prob";
  else if (std::abs(wrap_angle(in.gimbal_yaw - yaw)) > yaw_tolerance ||
           std::abs(in.gimbal_pitch - pitch) > pitch_tolerance) result.reason = "unaligned";
  else if (config_.max_gimbal_vel > 0.0 &&
           (std::abs(in.gimbal_yaw_vel - result.yaw_vel) > config_.max_gimbal_vel ||
            std::abs(in.gimbal_pitch_vel - result.pitch_vel) > config_.max_gimbal_vel))
    result.reason = "gimbal_moving";
  else if (!in.shooter_ready) result.reason = "shooter_not_ready";
  else if (!config_.auto_fire) result.reason = "auto_fire_off";
  else if (last_shot_ && in.now - *last_shot_ < config_.min_interval) result.reason = "cooldown";
  else {
    result.command.shoot = true;  // One update pulse; never schedule detached future writes.
    last_shot_ = in.now;
    result.reason = "fire_pulse";
  }
  return result;
}
}  // namespace hero
