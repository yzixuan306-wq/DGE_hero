#include "tasks/hero/controller.hpp"
#include "tools/ballistics.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
int checks = 0;
void require(bool value, const std::string & message)
{
  ++checks;
  if (!value) throw std::runtime_error(message);
}
hero::Input sample(double time = 10)
{
  hero::Input in;
  in.enabled = true;
  in.tracking = true;
  in.image_time = in.now = time;
  in.bullet_speed = 15;
  hero::TargetState target;
  target.identity = 1;
  target.x = {5, 0, 0, 0, 0, 0, 0, 0, 0.2765, 0, 0};
  in.target = target;
  auto b = tools::solve_ballistic(15, 5 - 0.2765, 0, {});
  in.gimbal_pitch = -b.pitch;
  return in;
}
hero::Config firing_config()
{
  hero::Config config;
  config.auto_fire = true;
  config.settle_frames = 1;
  return config;
}
void advance(hero::Input & in, double dt)
{
  in.now += dt;
  in.image_time += dt;
}
void ballistic_tests()
{
  tools::BallisticConfig config;
  for (double d : {1.0, 3.0, 5.0, 8.0}) {
    auto b = tools::solve_ballistic(15, d, 0, config);
    double exact = std::asin(config.gravity * d / (15 * 15)) / 2;
    require(b.valid && std::abs(b.pitch - exact) < 1e-5, "vacuum analytical pitch");
    require(std::abs(b.time - d / (15 * std::cos(exact))) < 1e-5, "vacuum analytical time");
  }
  auto vacuum = tools::solve_ballistic(15, 5, 0, config);
  config.drag = 0.02;
  auto drag = tools::solve_ballistic(15, 5, 0, config);
  require(drag.valid && drag.pitch > vacuum.pitch && drag.time > vacuum.time, "drag increases compensation");
  config.step = 0.001;
  auto refined = tools::solve_ballistic(15, 5, 0, config);
  require(std::abs(drag.pitch - refined.pitch) < 2e-5 && std::abs(drag.time - refined.time) < 2e-5,
          "RK4 step convergence");
  require(tools::solve_ballistic(15, 5, -0.5, config).valid, "lower target");
  require(tools::solve_ballistic(15, 5, 0.5, config).valid, "higher target");
  require(!tools::solve_ballistic(0, 5, 0, config).valid, "zero speed");
  require(!tools::solve_ballistic(15, 0, 0, config).valid, "zero range");
  require(!tools::solve_ballistic(15, 100, 0, config).valid, "unreachable range");
  require(!tools::solve_ballistic(15, 5, 100, config).valid, "unreachable height");
  require(!tools::solve_ballistic(std::nan(""), 5, 0, config).valid, "NaN speed");
  config.max_time = 0.01;
  require(!tools::solve_ballistic(15, 5, 0, config).valid, "bounded time");
}
void gating_tests()
{
  auto config = firing_config();
  auto in = sample();
  hero::Controller controller(config);
  auto first = controller.update(in);
  require(first.command.control && first.command.shoot, "aligned stationary target");
  advance(in, 0.02);
  require(!controller.update(in).command.shoot, "cooldown");
  controller.reset_tracking();
  advance(in, 0.02);
  require(!controller.update(in).command.shoot, "reset preserves cooldown");
  advance(in, 0.8);
  require(controller.update(in).command.shoot, "cooldown expires");

  auto check_reject = [&](hero::Input invalid, const char * message) {
    hero::Controller c(config);
    auto d = c.update(invalid);
    require(!d.command.control && !d.command.shoot, message);
  };
  in = sample(); in.enabled = false; check_reject(in, "idle");
  in = sample(); in.tracking = false; check_reject(in, "temp_lost/detecting");
  in = sample(); in.target.reset(); check_reject(in, "no target");
  in = sample(); in.now += 0.2; check_reject(in, "stale frame");
  in = sample(); in.image_time += 0.1; check_reject(in, "future frame");
  in = sample(); in.bullet_speed = 0; check_reject(in, "no infantry speed fallback");
  in = sample(); in.bullet_speed = 23; check_reject(in, "speed outside hero range");
  in = sample(); in.bullet_speed = std::nan(""); check_reject(in, "NaN telemetry");
  in = sample(); in.gimbal_yaw = std::nan(""); check_reject(in, "NaN gimbal");
  in = sample(); in.target->x[0] = std::nan(""); check_reject(in, "NaN state");
  in = sample(); in.target->armor_count = 0; check_reject(in, "invalid plate count");
  in = sample(); in.target->phase_speed_covariance = 1; check_reject(in, "invalid covariance");
  in = sample(); in.target->phase_variance = std::numeric_limits<double>::max();
  in.target->speed_variance = std::numeric_limits<double>::max();
  check_reject(in, "overflowing predicted covariance");
  in = sample(); in.target->x[0] = 40; check_reject(in, "range limit");
  in = sample(); in.target->x[4] = 100; check_reject(in, "unreachable geometry");

  in = sample(); in.gimbal_pitch += 0.1;
  hero::Controller pitch(config);
  require(!pitch.update(in).command.shoot, "pitch alignment required");
  in = sample(); in.gimbal_yaw = 2 * 3.141592653589793;
  hero::Controller wrap(config);
  require(wrap.update(in).command.shoot, "yaw wrap alignment");
  hero::Controller disabled(hero::Config{});
  require(!disabled.update(sample()).command.shoot, "default auto fire off");
  in = sample(); in.gimbal_yaw = 0.005;
  hero::Controller near(config);
  require(near.update(in).command.shoot, "near target accepts small angular error");
  in.target->x[0] = 9;
  in.gimbal_pitch = -tools::solve_ballistic(15, 9 - in.target->x[8], 0, config.ballistic).pitch;
  hero::Controller far(config);
  require(far.update(in).command.shoot, "default alignment_tolerance=0 disables distance tightening");
  in.gimbal_yaw = 0.04;
  hero::Controller far_wide(config);
  auto d_far_wide = far_wide.update(in);
  require(!d_far_wide.command.shoot && std::string(d_far_wide.reason) == "unaligned",
          "angular error above yaw_tolerance is rejected");

  auto align_cfg = config;
  align_cfg.alignment_tolerance = 0.03;
  in.gimbal_yaw = 0.005;
  hero::Controller far_tight(align_cfg);
  require(!far_tight.update(in).command.shoot, "optional alignment_tolerance tightens yaw with distance");
  in.gimbal_yaw = 0; in.gimbal_pitch += 0.005;
  hero::Controller far_pitch(align_cfg);
  require(!far_pitch.update(in).command.shoot, "optional alignment_tolerance tightens pitch with distance");
  auto neg_align = config;
  neg_align.alignment_tolerance = -0.01;
  bool neg_align_threw = false;
  try { hero::Controller c(neg_align); } catch (const std::invalid_argument &) { neg_align_threw = true; }
  require(neg_align_threw, "negative alignment_tolerance rejected");

  hero::Controller duplicates(config);
  in = sample(); duplicates.update(in);
  in.now += 0.01;
  require(!duplicates.update(in).command.control, "duplicate timestamp");
  in.now += 0.01;
  require(!duplicates.update(in).command.control, "repeated duplicate remains rejected");
  in = sample(9);
  require(!duplicates.update(in).command.control, "backwards clock");

  config.settle_frames = 2;
  hero::Controller settling(config);
  in = sample(); require(!settling.update(in).command.shoot, "settling first frame");
  advance(in, 0.01); require(settling.update(in).command.shoot, "settled next frame");
  advance(in, 1); in.target->identity = 2;
  require(!settling.update(in).command.shoot, "new track settles again");
}
void rotating_tests()
{
  for (double omega : {2.5, -2.5, 6.0, -6.0}) {
    auto config = firing_config();
    auto in = sample();
    auto & target = *in.target;
    target.armor_count = 4;
    target.rotation_observed = true;
    target.x[7] = omega;
    const auto ballistic = tools::solve_ballistic(15, 5 - target.x[8], 0, config.ballistic);
    target.x[6] = -omega * (config.launch_delay + ballistic.time);
    hero::Controller c(config);
    auto result = c.update(in);
    require(result.spin && result.window_open && result.command.shoot, "both rotation directions");
    require(std::abs(result.aim_point[0] - (5 - target.x[8])) < 1e-10 &&
            std::abs(result.aim_point[1]) < 1e-10, "front surface, not rotation axis");

    target.x[6] += 0.5;
    hero::Controller outside(config);
    result = outside.update(in);
    require(result.command.control && !result.command.shoot && !result.window_open, "outside crossing window");
    require(std::abs(result.command.yaw) < 1e-10, "spin aim remains stationary");
    target.x[6] -= 0.5;
    target.speed_variance = 1;
    hero::Controller uncertain(config);
    auto uncertain_result = uncertain.update(in);
    require(uncertain_result.phase_std > 0.15 && uncertain_result.window_open &&
            uncertain_result.command.shoot,
            "phase_std remains diagnostic without blocking spin firing");
    target.speed_variance = 0;
    target.rotation_observed = false;
    hero::Controller unobserved(config);
    require(!unobserved.update(in).command.shoot, "no spin firing before plate switch observed");
  }
  auto in = sample();
  in.target->armor_count = 2;
  hero::Controller two(firing_config());
  require(two.update(in).command.control, "two plate support");
  in = sample();
  in.target->rotation_observed = true;
  in.target->x[6] = -3.141592653589793 / 2;
  in.target->x[9] = 0.1;
  in.target->x[10] = 0.2;
  hero::Controller alternate(firing_config());
  auto result = alternate.update(in);
  require(result.armor_id == 1 && std::abs(result.aim_point[2] - 0.2) < 1e-10,
          "alternating plate radius/height");

  in = sample(); in.target->x[3] = 0.5;
  hero::Controller moving(firing_config());
  result = moving.update(in);
  require(result.command.control && result.aim_point[1] > 0.15, "translation leads target");
}

void p0_p1_p2_upgrade_tests()
{
  // P0.2 & P1.2: Muzzle length and vertical offset affect ballistic solution as expected.
  tools::BallisticConfig mc;
  auto base = tools::solve_ballistic(15, 5, 0, mc);
  mc.muzzle_length = 0.45;
  auto longer_barrel = tools::solve_ballistic(15, 5, 0, mc);
  require(longer_barrel.valid && longer_barrel.time < base.time && longer_barrel.pitch < base.pitch,
          "barrel length reduces free flight time and required pitch");
  mc.muzzle_offset_z = 0.08;
  auto raised_muzzle = tools::solve_ballistic(15, 5, 0, mc);
  require(raised_muzzle.valid && raised_muzzle.pitch < longer_barrel.pitch,
          "positive muzzle z-offset reduces required pitch");

  // P0.3: Spin hysteresis keeps locked plate until exit margin, and high-spin height-pair lock avoids thrashing.
  {
    auto config = firing_config();
    config.spin_hysteresis = 0.10;
    config.spin_height_lock_threshold = 0.05;
    config.high_spin_threshold = 4.0;
    auto in = sample();
    in.target->armor_count = 4;
    in.target->rotation_observed = true;
    in.target->x[7] = 6.0;
    in.target->x[10] = 0.12;  // Large height delta between even and odd plates.
    const auto b = tools::solve_ballistic(15, 5 - in.target->x[8], 0, config.ballistic);
    in.target->x[6] = -6.0 * (config.launch_delay + b.time);
    hero::Controller c(config);
    auto d1 = c.update(in);
    require(d1.armor_id % 2 == 0, "locks even plate initially");
    // Advance quarter turn so odd plate would normally win; height-pair lock must stay on even pair.
    advance(in, 0.02);
    in.target->x[6] += 3.141592653589793 / 2.0;
    auto d2 = c.update(in);
    require(d2.armor_id % 2 == 0, "high-spin height-pair lock stays on same height parity");
  }

  // P0.3: Sub-frame zero-crossing window catches fast-spinning armor that crosses 0 between frames.
  {
    auto config = firing_config();
    config.spin_window_dt = 0.04;  // 25 FPS control interval
    config.facing_tolerance = 0.08;
    auto in = sample();
    in.target->armor_count = 4;
    in.target->rotation_observed = true;
    in.target->x[7] = 8.0;  // 8 rad/s -> 0.16 rad half-sweep per 40ms
    const auto b = tools::solve_ballistic(15, 5 - in.target->x[8], 0, config.ballistic);
    // Offset phase by -0.12 rad (approaching 0, |phase| > facing_tolerance 0.08), crosses 0 within ±0.16 rad!
    in.target->x[6] = -8.0 * (config.launch_delay + b.time) - 0.12;
    hero::Controller c(config);
    auto d = c.update(in);
    require(d.window_open && d.command.shoot, "sub-frame zero-crossing prevents low-FPS window skip");
  }

  // P1.1: Outpost mode support (3 symmetric plates, allowed only when allow_outpost=true).
  {
    auto config = firing_config();
    config.allow_outpost = false;
    auto in = sample();
    in.target->is_outpost = true;
    in.target->armor_count = 3;
    in.target->x[7] = 2.51327;
    hero::Controller blocked(config);
    require(!blocked.update(in).command.control, "outpost blocked when allow_outpost=false");

    config.allow_outpost = true;
    const auto b = tools::solve_ballistic(15, 5 - in.target->x[8], 0, config.ballistic);
    in.target->x[6] = -2.51327 * (config.launch_delay + b.time);
    in.target->rotation_observed = false;  // Symmetric outpost does not require plate jump first.
    hero::Controller outpost_ctrl(config);
    auto d = outpost_ctrl.update(in);
    require(d.spin && d.window_open && d.command.shoot, "outpost fires on predicted zero crossing");
  }

  // P1.3: Big armor vs small armor analytical hit probability remains diagnostic (no firing gate).
  {
    auto config = firing_config();
    config.speed_std = 0.5;
    auto in = sample();
    in.target->is_big_armor = false;
    in.target->pos_variance_xy = 0.0025;  // 5cm std
    hero::Controller small_c(config);
    auto d_small = small_c.update(in);
    in.target->is_big_armor = true;
    hero::Controller big_c(config);
    auto d_big = big_c.update(in);
    require(d_big.hit_probability > d_small.hit_probability,
            "big armor yields strictly higher analytical hit probability");
    // Extreme speed jitter lowers diagnostic hit_probability but does not block firing.
    config.speed_std = 5.0;
    hero::Controller jitter_c(config);
    auto d_jitter = jitter_c.update(in);
    require(d_jitter.hit_probability < 0.2 && d_jitter.command.shoot,
            "hit_probability stays diagnostic without blocking firing");
  }

  // P2.1: High-frequency decoupled extrapolation allows reused image_time while preserving settle frame count.
  {
    auto config = firing_config();
    config.allow_duplicate_image_time = true;
    config.settle_frames = 2;
    hero::Controller c(config);
    auto in = sample(10.0);
    require(!c.update(in).command.shoot, "first frame settles (1/2)");
    in.now += 0.005;  // 200Hz tick with same image_time
    auto d_extrap = c.update(in);
    require(d_extrap.command.control && !d_extrap.command.shoot &&
            std::string(d_extrap.reason) == "settling",
            "extrapolation tick preserves control without falsely inflating settle_frames");
    in.image_time += 0.02;
    in.now = in.image_time + 0.005;
    require(c.update(in).command.shoot, "second distinct image completes settling");
  }

  // P2.2: Velocity feedforward output without gimbal_moving firing veto.
  {
    auto config = firing_config();
    auto in = sample();
    in.target->x[3] = 2.0;  // Target moving laterally at 2 m/s -> positive yaw_vel feedforward.
    hero::Controller c(config);
    auto probe = c.update(in);
    require(probe.yaw_vel > 0.2 && probe.command.yaw_vel == probe.yaw_vel,
            "feedforward yaw_vel tracks lateral target motion");

    // Aligned static angles fire even if reported gimbal velocity differs from feedforward.
    hero::Controller c2(config);
    in.gimbal_yaw = probe.command.yaw;
    in.gimbal_pitch = probe.command.pitch;
    in.gimbal_yaw_vel = probe.yaw_vel + 2.0;
    auto d_slew = c2.update(in);
    require(d_slew.command.shoot,
            "aligned target fires without gimbal_moving velocity veto");
  }

  // P2.3: Self-velocity compensation, EWMA speed outlier rejection, shooter_ready & hardware shot_count.
  {
    auto config = firing_config();
    config.speed_filter_alpha = 0.3;
    config.speed_outlier_threshold = 2.0;
    hero::Controller c(config);
    auto in = sample();
    auto d0 = c.update(in);
    require(std::abs(d0.filtered_speed - 15.0) < 1e-9, "speed filter initializes");
    advance(in, 0.02);
    in.bullet_speed = 19.5;  // Spike > 2.0 m/s from 15.0 -> rejected by outlier filter!
    auto d_spike = c.update(in);
    require(std::abs(d_spike.filtered_speed - 15.0) < 1e-9, "speed outlier rejected");

    // Self-velocity compensation (exact ground-frame + drag transform, no double-lead):
    // 1. Co-moving target in vacuum (v_rel = 0, drag = 0): Galilean invariance -> barrel yaw == 0.
    hero::Controller sv_comoving(firing_config());
    auto in_sv = sample();
    in_sv.self_vel = {0.0, 2.0};
    auto d_comoving = sv_comoving.update(in_sv);
    require(d_comoving.command.control && std::abs(d_comoving.command.yaw) < 1e-5,
            "co-moving target in vacuum must not double-compensate chassis velocity");

    // 2. Stationary ground target while chassis moves +y at 2 m/s (v_rel = (0, -2), launch_delay = 0):
    //    exact barrel yaw cancels +2 m/s once: sin(yaw) = -2/15 (not doubled).
    auto cfg_nodelay = firing_config();
    cfg_nodelay.launch_delay = 0.0;
    hero::Controller sv_stationary(cfg_nodelay);
    auto in_stat = sample();
    in_stat.target->x[3] = -2.0;
    in_stat.self_vel = {0.0, 2.0};
    auto d_stat = sv_stationary.update(in_stat);
    const double expected_yaw = std::atan2(-2.0, std::sqrt(15.0 * 15.0 - 4.0) * std::cos(-d_stat.command.pitch));
    require(d_stat.command.control && std::abs(d_stat.command.yaw - expected_yaw) < 0.005,
            "stationary target with moving chassis applies exact single velocity lead");

    // 3. Co-moving target with air drag: relative crosswind bends bullet toward -y -> positive yaw lead.
    auto cfg_drag = firing_config();
    cfg_drag.ballistic.drag = 0.02;
    hero::Controller sv_drag(cfg_drag);
    auto d_drag = sv_drag.update(in_sv);
    require(d_drag.command.control && d_drag.command.yaw > 0.002 && d_drag.command.yaw < 0.05,
            "co-moving target with drag compensates air-frame crosswind");

    // EWMA bullet speed filter must update only on fresh measurements, not decay at 200Hz.
    {
      auto c_ewma_cfg = firing_config();
      c_ewma_cfg.allow_duplicate_image_time = true;
      c_ewma_cfg.speed_filter_alpha = 0.3;
      hero::Controller c_ewma(c_ewma_cfg);
      auto in_e = sample();
      in_e.shot_count = 1;
      in_e.bullet_speed = 15.0;
      require(std::abs(c_ewma.update(in_e).filtered_speed - 15.0) < 1e-9, "ewma init");
      in_e.now += 0.005;
      in_e.bullet_speed = 15.6;
      const double after_one = c_ewma.update(in_e).filtered_speed;
      require(std::abs(after_one - 15.18) < 1e-9, "ewma updates once on changed speed");
      for (int i = 0; i < 100; ++i) {
        in_e.now += 0.005;
        if (i % 4 == 0) in_e.image_time = in_e.now;  // 50Hz fresh frames, 200Hz control ticks
        const double held = c_ewma.update(in_e).filtered_speed;
        require(std::abs(held - 15.18) < 1e-9, "ewma does not collapse on repeated 200Hz readings");
      }
      in_e.now += 0.005;
      in_e.image_time = in_e.now;
      in_e.shot_count = 2;  // New shot with identical speed still counts as one fresh sample.
      require(std::abs(c_ewma.update(in_e).filtered_speed - (0.3 * 15.6 + 0.7 * 15.18)) < 1e-9,
              "ewma updates once on incremented shot_count");
    }

    // Non-spin facing tolerance allows firing at stationary/translating oblique plates (> 0.20 rad).
    {
      auto cfg_oblique = firing_config();
      cfg_oblique.facing_tolerance = 0.20;
      cfg_oblique.track_facing_tolerance = 0.75;
      hero::Controller c_oblique(cfg_oblique);
      auto in_o = sample();
      in_o.target->x[6] = 0.35;  // ~20 deg off-axis: blocked by spin 0.20, allowed by track 0.75
      // Align gimbal to exact solved aim point.
      auto probe = c_oblique.update(in_o);
      in_o.gimbal_yaw = probe.command.yaw;
      in_o.gimbal_pitch = probe.command.pitch;
      hero::Controller c_oblique2(cfg_oblique);
      auto d_ok = c_oblique2.update(in_o);
      require(d_ok.window_open && d_ok.command.shoot, "oblique non-spin target fires within track_facing_tolerance");

      in_o.target->x[6] = 1.0;  // ~57 deg: outside track_facing_tolerance
      hero::Controller c_steep(cfg_oblique);
      auto d_steep = c_steep.update(in_o);
      require(!d_steep.window_open && std::string(d_steep.reason) == "outside_window",
              "excessively oblique non-spin target stays outside_window");
    }

    // Spin plate exit hysteresis must switch immediately to next incoming plate after exit_limit,
    // not linger on the departed plate until +pi/4.
    {
      auto cfg_spin = firing_config();
      cfg_spin.launch_delay = 0.0;
      cfg_spin.facing_tolerance = 0.20;
      cfg_spin.spin_hysteresis = 0.08;  // exit_limit = 0.28
      hero::Controller c_spin(cfg_spin);
      auto in_s = sample();
      in_s.target->armor_count = 4;
      in_s.target->rotation_observed = true;
      in_s.target->x[7] = 5.0;
      const auto b = tools::solve_ballistic(15, 5 - in_s.target->x[8], 0, cfg_spin.ballistic);
      // Plate 0 inside exit hysteresis (+0.25 <= 0.28): stays on plate 0.
      in_s.target->x[6] = -5.0 * b.time + 0.25;
      auto d1 = c_spin.update(in_s);
      require(d1.spin && d1.armor_id == 0, "keeps plate 0 inside exit hysteresis");
      // Plate 0 past exit_limit (+0.30 > 0.28): must immediately switch to next incoming plate 3!
      advance(in_s, 0.01);
      in_s.target->x[6] = -5.0 * b.time + 0.30;
      auto d2 = c_spin.update(in_s);
      require(d2.spin && d2.armor_id == 3, "immediately switches to next incoming plate after exit_limit");
      // Slight backward jitter (+0.25) keeps newly locked plate 3 (bidirectional hysteresis).
      advance(in_s, 0.01);
      in_s.target->x[6] = -5.0 * b.time + 0.25;
      auto d3 = c_spin.update(in_s);
      require(d3.spin && d3.armor_id == 3, "hysteresis prevents chattering back to departed plate");
    }

    // Hit probability: EKF cross-covariance cancels single-plate ambiguity, two-sided erf at edge ~0.5,
    // and launch_delay_std scales spin phase uncertainty.
    {
      auto cfg_hp = firing_config();
      cfg_hp.launch_delay = 0.0;
      auto in_hp = sample();
      const double r = in_hp.target->x[8];
      in_hp.target->phase_variance = 0.04;             // std = 0.2 rad -> r*std = 0.055m
      in_hp.target->pos_variance_xy = r * r * 0.04;    // correlated center variance
      hero::Controller c_uncorr(cfg_hp);
      const double p_uncorr = c_uncorr.update(in_hp).hit_probability;
      in_hp.target->pos_phase_cov_xy = 0.95 * r * 0.04;  // strong single-plate EKF correlation
      hero::Controller c_corr(cfg_hp);
      const double p_corr = c_corr.update(in_hp).hit_probability;
      require(p_corr > p_uncorr + 0.25,
              "EKF center-phase cross-covariance cancels single-plate uncertainty blowup");

      // Deterministic offset equal to effective half-width yields ~0.5 probability (two-sided erf), not 0.
      auto in_edge = sample();
      in_edge.target->pos_variance_xy = 0.0004;  // 2 cm std
      // Effective small armor half-width is 0.0675 - 0.021 = 0.0465 m at range (5 - 0.2765) = 4.7235 m.
      in_edge.gimbal_yaw = 0.0465 / (5.0 - in_edge.target->x[8]);
      hero::Controller c_edge(cfg_hp);
      const double p_edge = c_edge.update(in_edge).hit_probability;
      require(p_edge > 0.45 && p_edge < 0.55, "two-sided erf yields ~0.5 probability at armor edge");

      // Launch delay jitter contributes |omega| * launch_delay_std to phase_std.
      auto cfg_jitter = firing_config();
      cfg_jitter.launch_delay_std = 0.02;
      auto in_j = sample();
      in_j.target->x[7] = 6.0;
      in_j.target->rotation_observed = true;
      hero::Controller c_j(cfg_jitter);
      const auto dj = c_j.update(in_j);
      require(std::abs(dj.phase_std - 0.12) < 1e-6, "launch_delay_std adds |omega|*sigma_t to phase_std");
    }

    // High-rate 200Hz sub-frame zero-crossing caps spin_window_dt by control_dt and keeps honest hit_prob.
    {
      auto cfg_sf = firing_config();
      cfg_sf.allow_duplicate_image_time = true;
      cfg_sf.spin_window_dt = 0.01;  // Larger than 200Hz control_dt = 0.005
      cfg_sf.facing_tolerance = 0.002;  // Tight enough that only subframe_crossing opens window
      cfg_sf.spin_hysteresis = 0.05;    // Keep plate 0 selected past +0.005 rad while testing crossing
      hero::Controller c_sf(cfg_sf);
      auto in_sf = sample(10.0);
      in_sf.target->armor_count = 4;
      in_sf.target->rotation_observed = true;
      in_sf.target->x[7] = 8.0;
      const auto b = tools::solve_ballistic(15, 5 - in_sf.target->x[8], 0, cfg_sf.ballistic);
      // Warm up control_dt = 0.005s on an out-of-window frame.
      in_sf.target->x[6] = -8.0 * (cfg_sf.launch_delay + b.time) - 0.5;
      c_sf.update(in_sf);
      // Now at phase = -0.035 rad: inside 0.5*8*0.01=0.04, but OUTSIDE 0.5*8*0.005=0.02 -> must NOT fire early!
      in_sf.now += 0.005;
      in_sf.image_time = in_sf.now;
      in_sf.target->x[6] = -8.0 * (cfg_sf.launch_delay + b.time) - 0.035;
      auto d_early = c_sf.update(in_sf);
      require(!d_early.window_open && !d_early.command.shoot,
              "200Hz control_dt caps spin_window_dt to prevent early-edge firing");
      // Next tick at phase = +0.005 rad (within 0.02 rad): fires right at zero-crossing!
      in_sf.now += 0.005;
      in_sf.image_time = in_sf.now;
      in_sf.target->x[6] = -8.0 * (cfg_sf.launch_delay + b.time) + 0.005;
      auto d_zero = c_sf.update(in_sf);
      require(d_zero.window_open && d_zero.command.shoot, "200Hz fires at closest tick to zero-crossing");
    }

    // Rollback aborted shot preserves firing availability when caller aborts before serial send.
    {
      auto cfg_rb = firing_config();
      hero::Controller c_rb(cfg_rb);
      auto in_rb = sample();
      require(c_rb.update(in_rb).command.shoot, "initial fire_pulse");
      c_rb.rollback_aborted_shot();
      advance(in_rb, 0.02);
      require(c_rb.update(in_rb).command.shoot, "aborted pulse rollback avoids false cooldown");
    }

    // temp_lost frames must not confirm entering spin mode; high-spin height lock has hysteresis.
    {
      auto cfg_tl = firing_config();
      cfg_tl.spin_confirm_frames = 2;
      hero::Controller c_tl(cfg_tl);
      auto in_tl = sample();
      in_tl.target->x[7] = 5.0;
      in_tl.target->rotation_observed = true;
      in_tl.temp_lost = true;
      for (int i = 0; i < 4; ++i) {
        advance(in_tl, 0.02);
        auto d = c_tl.update(in_tl);
        require(!d.spin && !d.command.shoot, "temp_lost frames do not advance spin confirmation");
      }

      auto cfg_hl = firing_config();
      cfg_hl.high_spin_threshold = 4.0;
      cfg_hl.spin_height_lock_threshold = 0.05;
      cfg_hl.spin_hysteresis = 0.08;
      hero::Controller c_hl(cfg_hl);
      auto in_hl = sample();
      in_hl.target->armor_count = 4;
      in_hl.target->rotation_observed = true;
      in_hl.target->x[7] = 4.2;
      in_hl.target->x[10] = 0.12;
      const auto b = tools::solve_ballistic(15, 5 - in_hl.target->x[8], 0, cfg_hl.ballistic);
      in_hl.target->x[6] = -4.2 * (cfg_hl.launch_delay + b.time);
      auto d_enter = c_hl.update(in_hl);
      require(d_enter.armor_id % 2 == 0, "enters height-pair lock on even pair");
      // Dip slightly below 4.0 (to 3.85, above 3.7 exit hysteresis): must remain locked on even pair.
      advance(in_hl, 0.02);
      in_hl.target->x[7] = 3.85;
      in_hl.target->x[6] += 3.141592653589793 / 2.0;
      auto d_hold = c_hl.update(in_hl);
      require(d_hold.armor_id % 2 == 0, "height-pair lock hysteresis holds parity near threshold");
    }

    // Shooter not ready gate + hardware shot_count cooldown sync.
    hero::Controller ready_ctrl(firing_config());
    auto in_r = sample();
    in_r.shooter_ready = false;
    auto d_nr = ready_ctrl.update(in_r);
    require(!d_nr.command.shoot && std::string(d_nr.reason) == "shooter_not_ready",
            "shooter_ready=false blocks fire");
    in_r.shooter_ready = true;
    in_r.shot_count = 10;
    advance(in_r, 0.02);
    auto d_first = ready_ctrl.update(in_r);
    require(d_first.command.shoot, "fires when shooter ready");
    // Advance past original cooldown, but hardware reports a new shot at t+0.5 -> resets cooldown.
    advance(in_r, 0.5);
    in_r.shot_count = 11;
    require(!ready_ctrl.update(in_r).command.shoot, "hardware shot_count resets cooldown");
    advance(in_r, 0.3);  // 0.8s after original pulse, only 0.3s after hardware shot 11
    require(!ready_ctrl.update(in_r).command.shoot, "still in cooldown after hardware shot_count");
  }

  // Fixed YAML ballistic speed override ignores telemetry speed (even 0 or fluctuating).
  {
    auto cfg_fixed = firing_config();
    cfg_fixed.fixed_speed = 16.5;
    cfg_fixed.speed_filter_alpha = 0.3;
    hero::Controller fixed_ctrl(cfg_fixed);

    auto cfg_dyn = firing_config();
    cfg_dyn.fixed_speed = 0.0;
    cfg_dyn.speed_filter_alpha = 1.0;
    hero::Controller dyn_ctrl(cfg_dyn);

    auto in_fixed = sample(1.0);
    in_fixed.bullet_speed = 0.0;  // Invalid telemetry speed must be ignored when fixed_speed > 0.
    auto in_dyn = sample(1.0);
    in_dyn.bullet_speed = 16.5;

    auto df = fixed_ctrl.update(in_fixed);
    auto dd = dyn_ctrl.update(in_dyn);
    require(df.command.control && dd.command.control, "fixed_speed produces valid control");
    require(std::abs(df.filtered_speed - 16.5) < 1e-9, "filtered_speed reports fixed_speed");
    require(std::abs(df.flight_time - dd.flight_time) < 1e-9, "fixed_speed matches dynamic ballistics");
    require(std::abs(df.command.pitch - dd.command.pitch) < 1e-9, "fixed_speed pitch matches");

    advance(in_fixed, 0.02);
    in_fixed.bullet_speed = 12.0;  // Telemetry fluctuations must not perturb fixed_speed.
    auto df2 = fixed_ctrl.update(in_fixed);
    require(std::abs(df2.filtered_speed - 16.5) < 1e-9, "telemetry fluctuation ignored under fixed_speed");

    for (double bad : {-1.0, 9.5, 21.0}) {
      auto bad_cfg = firing_config();
      bad_cfg.fixed_speed = bad;
      bool threw = false;
      try { hero::Controller c(bad_cfg); } catch (const std::invalid_argument &) { threw = true; }
      require(threw, "invalid fixed_speed rejected");
    }
  }
}
}  // namespace

int main()
{
  try {
    ballistic_tests(); gating_tests(); rotating_tests(); p0_p1_p2_upgrade_tests();
    auto invalid = firing_config(); invalid.ballistic.drag = -1;
    bool threw = false;
    try { hero::Controller c(invalid); } catch (const std::invalid_argument &) { threw = true; }
    require(threw, "invalid config rejected");
    std::cout << "hero_core_test: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "hero_core_test failed: " << e.what() << '\n';
    return 1;
  }
}
