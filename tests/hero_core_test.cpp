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
  require(!far.update(in).command.shoot, "same angular error rejected at longer distance");
  in.gimbal_yaw = 0; in.gimbal_pitch += 0.005;
  hero::Controller far_pitch(config);
  require(!far_pitch.update(in).command.shoot, "pitch tolerance also tightens with distance");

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
    require(!uncertain.update(in).command.shoot, "future phase uncertainty gate");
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
    config.position_tolerance = 0.02;
    auto in = sample();
    in.target->armor_count = 4;
    in.target->rotation_observed = true;
    in.target->x[7] = 8.0;  // 8 rad/s -> 0.16 rad half-sweep per 40ms
    const auto b = tools::solve_ballistic(15, 5 - in.target->x[8], 0, config.ballistic);
    // Offset phase by 0.12 rad (> miss 0.02m at r=0.2765 -> 0.033m), but crosses 0 within ±0.16 rad!
    in.target->x[6] = -8.0 * (config.launch_delay + b.time) + 0.12;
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

  // P1.3: Big armor vs small armor hit probability gate with speed jitter.
  {
    auto config = firing_config();
    config.speed_std = 0.5;
    config.min_hit_probability = 0.7;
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
    // Extreme speed jitter must trigger low_hit_prob gate.
    config.speed_std = 5.0;
    hero::Controller jitter_c(config);
    auto d_jitter = jitter_c.update(in);
    require(!d_jitter.command.shoot && std::string(d_jitter.reason) == "low_hit_prob",
            "excessive vertical dispersion triggers low_hit_prob gate");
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

  // P2.2: Velocity feedforward and dynamic gimbal velocity gate.
  {
    auto config = firing_config();
    config.max_gimbal_vel = 0.5;
    auto in = sample();
    in.target->x[3] = 2.0;  // Target moving laterally at 2 m/s -> positive yaw_vel feedforward.
    hero::Controller c(config);
    auto probe = c.update(in);
    require(probe.yaw_vel > 0.2 && probe.command.yaw_vel == probe.yaw_vel,
            "feedforward yaw_vel tracks lateral target motion");

    // Align static angles, but gimbal is slewing rapidly -> must block as gimbal_moving.
    hero::Controller c2(config);
    in.gimbal_yaw = probe.command.yaw;
    in.gimbal_pitch = probe.command.pitch;
    in.gimbal_yaw_vel = probe.yaw_vel + 2.0;
    auto d_slew = c2.update(in);
    require(!d_slew.command.shoot && std::string(d_slew.reason) == "gimbal_moving",
            "dynamic gimbal velocity gate blocks firing mid-slew");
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

    // Self-velocity compensation: moving +y at 2 m/s shifts required aim yaw negative (-y lead).
    hero::Controller sv_ctrl(firing_config());
    auto in_sv = sample();
    in_sv.self_vel = {0.0, 2.0};
    auto d_sv = sv_ctrl.update(in_sv);
    require(d_sv.command.control && d_sv.command.yaw < -0.05,
            "self chassis velocity compensated into ballistic aim yaw");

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
