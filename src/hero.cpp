#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef SP_HERO_SIM
#include "simulation/runtime.hpp"
using HeroBoard = simulation::Board;
using HeroCamera = simulation::Camera;
#else
#include "io/camera.hpp"
#include "io/cboard.hpp"
using HeroBoard = io::CBoard;
using HeroCamera = io::Camera;
#endif
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tasks/hero/adapter.hpp"
#include "tasks/hero/camera_read_policy.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

using namespace std::chrono_literals;

namespace
{
struct DisplayArmor
{
  std::vector<cv::Point2f> points;
  cv::Point2f center;
  auto_aim::ArmorName name = auto_aim::ArmorName::not_armor;
};

// Immutable per-frame tracking snapshot shared via shared_ptr to avoid 200Hz deep copies/jitter.
struct TrackSnapshot
{
  bool valid = false;
  std::list<auto_aim::Target> targets;
  std::string tracker_state = "lost";
  std::chrono::steady_clock::time_point image_time{};
  io::Mode mode = io::Mode::idle;
  uint64_t reset_generation = 0;
  uint64_t tracker_session = 0;
  int accepted_observations = 0;
  int rejected_observations = 0;
  double observation_time = 0;
#ifdef SP_HERO_SIM
  uint64_t sim_generation = 0;
  std::shared_ptr<const simulation::Frame> sim_frame;
  std::list<auto_aim::Armor> solved_armors;
#endif
  cv::Mat preview_image;
  Eigen::Quaterniond frame_q = Eigen::Quaterniond::Identity();
  std::vector<DisplayArmor> display_armors;
  double infer_ms = 0.0;
};

struct DisplayPayload
{
  bool dirty = false;
  cv::Mat image;
  Eigen::Quaterniond frame_q = Eigen::Quaterniond::Identity();
  std::vector<DisplayArmor> armors;
  hero::Decision decision;
  io::Mode mode = io::Mode::idle;
  double infer_ms = 0.0;
#ifdef SP_HERO_SIM
  std::shared_ptr<const simulation::Frame> sim_frame;
#endif
};

const char * strategy_tag(const hero::Decision & d)
{
  return d.spin ? "spin" : "track";
}
}  // namespace

int main(int argc, char ** argv)
{
  const std::string keys =
    "{help h usage ? | | 输出命令行参数说明}"
#ifdef SP_HERO_SIM
    "{@config-path | configs/hero_sim.yaml | 英雄仿真配置}"
    "{duration | 0 | 仿真运行秒数，0 持续运行}"
#else
    "{@config-path | configs/hero.yaml | 英雄配置文件}"
#endif
    "{display | false | 显示检测与决策状态}";
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) { cli.printMessage(); return 0; }
  const auto config_path = cli.get<std::string>(0);
  const bool display = cli.get<bool>("display");
  if (!cli.check()) { cli.printErrors(); return 1; }

  std::unique_ptr<HeroBoard> board;
  std::atomic<bool> stop_all{false};
  std::thread control_thread;
  std::thread vision_thread;
  try {
    const auto yaml = YAML::LoadFile(config_path);
    const auto settings = yaml["hero"];
    auto hero_config = hero::load_config(config_path);  // Validate before opening devices.
    const auto enemy_color =
      (yaml["enemy_color"].as<std::string>() == "red") ? auto_aim::Color::red : auto_aim::Color::blue;
    const double telemetry_timeout = settings["telemetry_timeout"].as<double>();
    const double imu_offset = settings["imu_time_offset"].as<double>();
    const int control_hz = settings["control_hz"] ? settings["control_hz"].as<int>() : 200;
    if (!std::isfinite(telemetry_timeout) || telemetry_timeout <= 0 || telemetry_timeout > 1 ||
        !std::isfinite(imu_offset) || std::abs(imu_offset) > 0.1 ||
        control_hz < 0 || control_hz > 1000)
      throw std::invalid_argument("Invalid telemetry_timeout, imu_time_offset or control_hz");
#ifndef SP_HERO_SIM
    if (!settings["calibration_confirmed"].as<bool>())
      throw std::invalid_argument(
        "Copy measured hero camera/extrinsics to the profile, then set hero.calibration_confirmed=true");
#endif

#ifdef SP_HERO_SIM
    const double duration = cli.get<double>("duration");
    if (!std::isfinite(duration) || duration < 0) throw std::invalid_argument("Invalid duration");
    const auto sim_start = std::chrono::steady_clock::now();
#endif
    const bool async_control = control_hz > 0;
    if (async_control) hero_config.allow_duplicate_image_time = true;
    if (hero_config.fixed_speed > 0.0) {
      tools::logger()->info(
        "[Hero] Fixed ballistic speed enabled: {:.2f} m/s (overriding CBoard bullet_speed)",
        hero_config.fixed_speed);
    }
    hero::Adapter adapter(hero_config);

    tools::Exiter exiter;
    auto_aim::YOLO detector(config_path, false);
    auto_aim::Solver vision_solver(config_path);
    auto_aim::Solver control_solver(config_path);
    auto_aim::Solver display_solver(config_path);
#ifdef SP_HERO_SIM
    auto_aim::Solver preview_solver(config_path);  // Vision-thread-only, for the matched source frame.
#endif
    auto tracker = std::make_unique<auto_aim::Tracker>(config_path, vision_solver);

    // Warm up the selected inference backend before live capture.
    {
      cv::Mat warmup_img(1080, 1440, CV_8UC3, cv::Scalar(0, 0, 0));
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 3; ++i) {
        (void)detector.detect(warmup_img);
      }
      const double warmup_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      tools::logger()->info("[Hero] YOLO warmup complete ({:.1f}ms for 3 frames)", warmup_ms);
    }

    board = std::make_unique<HeroBoard>(config_path);
#ifdef SP_HERO_SIM
    HeroCamera camera(*board);
#else
    HeroCamera camera(config_path);
#endif
    auto request_stop = [&]() {
      stop_all.store(true);
      camera.stop();
    };

    auto fresh = [&](const io::CBoardState & state, auto now) {
      const double imu_age = hero::seconds(now) - hero::seconds(state.imu_time);
      const double status_age = hero::seconds(now) - hero::seconds(state.status_time);
      return state.imu_time != std::chrono::steady_clock::time_point{} &&
             state.status_time != std::chrono::steady_clock::time_point{} &&
             imu_age >= 0 && imu_age <= telemetry_timeout &&
             status_age >= 0 && status_age <= telemetry_timeout;
    };
    auto mode_supported = [&](io::Mode mode) {
      return mode == io::Mode::auto_aim ||
             (hero_config.allow_outpost && mode == io::Mode::outpost);
    };

    std::mutex shared_mutex;
    auto shared_snapshot = std::make_shared<const TrackSnapshot>();
    hero::Decision last_decision;
    std::shared_ptr<const TrackSnapshot> last_decision_snapshot;

    std::mutex display_mutex;
    DisplayPayload display_payload;
    std::optional<io::Command> previous_command;
    uint64_t previous_command_session = 0;
    std::chrono::steady_clock::time_point previous_command_time{};
    int previous_armor_id = -1;

    auto run_control_step = [&](const TrackSnapshot & snap, uint64_t & seen_gen,
                                auto & log_time) -> hero::Decision {
      if (snap.reset_generation != seen_gen) {
        adapter.reset_tracking();
        seen_gen = snap.reset_generation;
      }
      const auto current = board->state();
      const auto now = std::chrono::steady_clock::now();
      const bool enabled = snap.valid && fresh(current, now) &&
                           mode_supported(current.mode) && current.mode == snap.mode;
      if (!enabled) {
        board->send({false, false, 0, 0}, true);
        adapter.reset_tracking();
        hero::Decision disabled;
        disabled.reason = snap.valid ? "disabled" : "not_tracking";
#ifdef SP_HERO_SIM
        board->record_decision(disabled, snap.tracker_state, snap.infer_ms, snap.sim_frame.get(), snap.targets,
          snap.tracker_session, snap.accepted_observations, snap.rejected_observations);
#endif
        return disabled;
      }
      control_solver.set_R_gimbal2world(current.q);
      const auto ypr = tools::eulers(control_solver.R_gimbal2world(), 2, 1, 0);
      hero::TelemetryExtras extras;
      extras.outpost_mode = current.mode == io::Mode::outpost;
      extras.gimbal_yaw_vel = current.yaw_vel;
      extras.gimbal_pitch_vel = current.pitch_vel;
      extras.self_vel = {current.vx_self, current.vy_self};
      extras.shooter_ready = current.shooter_ready;
      extras.shot_count = current.shot_count;
      extras.tracker_session = snap.tracker_session;
      auto decision = adapter.update(
        snap.targets, snap.tracker_state, snap.image_time, now,
        current.bullet_speed, ypr[0], ypr[1], true, extras);

      if (decision.command.control) {
        const double yaw_jump = previous_command
          ? std::abs(std::remainder(decision.command.yaw - previous_command->yaw, 2*CV_PI)) : 0;
        const double pitch_jump = previous_command
          ? std::abs(decision.command.pitch - previous_command->pitch) : 0;
        if (previous_command && (yaw_jump >= 0.06 || pitch_jump >= 0.035)) {
          const auto x = snap.targets.empty() ? Eigen::VectorXd::Zero(11).eval() : snap.targets.front().ekf_x();
          tools::logger()->warn(
            "[Hero][Jump] source={:.6f} session={}->{} target={} tracker={} "
            "delta_yaw={:.4f} delta_pitch={:.4f} control_dt={:.4f} plate={}->{} center=({:.3f},{:.3f},{:.3f}) "
            "velocity=({:.3f},{:.3f},{:.3f}) actual=({:.4f},{:.4f}) cmd=({:.4f},{:.4f}) "
            "accepted={} rejected={} observation_age={:.4f}",
            hero::seconds(snap.image_time), previous_command_session, snap.tracker_session,
            snap.targets.empty() ? "none" : auto_aim::ARMOR_NAMES[snap.targets.front().name],
            snap.tracker_state, yaw_jump, pitch_jump,
            hero::seconds(now) - hero::seconds(previous_command_time), previous_armor_id, decision.armor_id,
            x[0], x[2], x[4], x[1], x[3], x[5],
            ypr[0], ypr[1], decision.command.yaw, decision.command.pitch,
            snap.accepted_observations, snap.rejected_observations,
            hero::seconds(now) - snap.observation_time);
        }
        previous_command = decision.command;
        previous_command_session = snap.tracker_session;
        previous_command_time = now;
        previous_armor_id = decision.armor_id;
      }
      const auto send_state = board->state();
      const auto send_time = std::chrono::steady_clock::now();
      if (!fresh(send_state, send_time) || send_state.mode != current.mode ||
          hero::seconds(send_time) - hero::seconds(snap.image_time) > hero_config.max_frame_age) {
        if (decision.command.shoot) adapter.rollback_aborted_shot();
        decision.command = {false, false, 0, 0};
        decision.reason = "stale_before_send";
        adapter.reset_tracking();
      }
#ifdef SP_HERO_SIM
      board->send(decision.command, true, Eigen::Vector3d(
        decision.aim_point[0], decision.aim_point[1], decision.aim_point[2]).norm(), snap.sim_generation);
      board->record_decision(decision, snap.tracker_state, snap.infer_ms, snap.sim_frame.get(), snap.targets,
          snap.tracker_session, snap.accepted_observations, snap.rejected_observations);
#else
      board->send(decision.command, true);
#endif

      if (send_time - log_time >= 1s || decision.command.shoot) {
        tools::logger()->info(
          "[Hero] {} mode={} strat={} target={} tracker={} ctrl={} shoot={} v={:.2f} w={:.2f} "
          "t_f={:.3f}s phase={:.3f}rad phase_std={:.3f}rad prob={:.2f} "
          "cmd_yaw={:.3f} cmd_pitch={:.3f} infer={:.1f}ms",
          decision.reason, io::MODES[current.mode], strategy_tag(decision),
          snap.targets.empty() ? "none" : auto_aim::ARMOR_NAMES[snap.targets.front().name],
          snap.tracker_state,
          decision.command.control, decision.command.shoot,
          decision.filtered_speed > 0.0 ? decision.filtered_speed : current.bullet_speed,
          decision.target_omega,
          decision.flight_time, decision.impact_phase,
          decision.phase_std, decision.hit_probability, decision.command.yaw, decision.command.pitch,
          snap.infer_ms);
        log_time = send_time;
      }
      return decision;
    };

    auto publish_invalid_snapshot = [&](uint64_t gen) {
      auto invalid = std::make_shared<TrackSnapshot>();
      invalid->reset_generation = gen;
      {
        std::lock_guard<std::mutex> lock(shared_mutex);
        shared_snapshot = std::move(invalid);
      }
#ifdef SP_HERO_SIM
      board->clear_visualization();
#endif
      if (!async_control) {
        board->send({false, false, 0, 0}, true);
        adapter.reset_tracking();
      }
    };

    auto run_vision_loop = [&]() {
      bool was_enabled = false;
      io::Mode previous_mode = io::Mode::idle;
      uint64_t reset_generation = 0;
      uint64_t sync_seen_gen = 0;
      auto sync_log_time = std::chrono::steady_clock::now();
      uint64_t logged_session = 0;
      std::string logged_state;
      bool logged_rejection = false;
      std::optional<std::chrono::steady_clock::time_point> last_valid_frame_time;
      const auto imu_time_delta = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(imu_offset));

      while (!stop_all.load() && !exiter.exit()) {
#ifdef SP_HERO_SIM
        if (duration > 0 && std::chrono::duration<double>(
              std::chrono::steady_clock::now() - sim_start).count() >= duration) {
          request_stop();
          break;
        }
#endif
        cv::Mat image;
        std::chrono::steady_clock::time_point timestamp;
        const auto read_start = std::chrono::steady_clock::now();
        const auto read_timeout = hero::next_camera_read_timeout(
          last_valid_frame_time, read_start, hero_config.max_frame_age);
        const bool got_frame = camera.read(image, timestamp, read_timeout);
        if (!got_frame || image.empty()) {
          const auto now = std::chrono::steady_clock::now();
          const auto action = hero::classify_empty_camera_read(
            stop_all.load() || exiter.exit(), last_valid_frame_time, now,
            hero_config.max_frame_age);
          if (action == hero::EmptyReadAction::kExit) break;
          if (action == hero::EmptyReadAction::kInvalidate) {
            last_valid_frame_time.reset();
            ++reset_generation;
            publish_invalid_snapshot(reset_generation);
            was_enabled = false;
          }
          const auto min_wait = std::min(read_timeout, 10ms);
          const auto elapsed = now - read_start;
          if (elapsed < min_wait) {
            std::this_thread::sleep_for(min_wait - elapsed);
          }
          continue;
        }
#ifdef SP_HERO_SIM
        const auto sim_frame = camera.frame();
        vision_solver.set_camera_calibration(sim_frame->K, sim_frame->D,
          sim_frame->camera_to_gun, sim_frame->camera_relative_muzzle);
        if (camera.new_generation()) {
          last_valid_frame_time.reset();
          was_enabled = false;
          ++reset_generation;
          publish_invalid_snapshot(reset_generation);
        }
#endif
        const auto state = board->state();
        const auto pre_now = std::chrono::steady_clock::now();
        const bool enabled = fresh(state, pre_now) && mode_supported(state.mode);
        if (!enabled) {
          last_valid_frame_time.reset();
          ++reset_generation;
          publish_invalid_snapshot(reset_generation);
          was_enabled = false;
          continue;
        }
        last_valid_frame_time = timestamp;
        if (!was_enabled || state.mode != previous_mode) {
          tracker = std::make_unique<auto_aim::Tracker>(config_path, vision_solver);
          ++reset_generation;
          if (!async_control) adapter.reset_tracking();
        }
        previous_mode = state.mode;
        was_enabled = true;

        // Run YOLO inference before querying imu_at(timestamp + offset) so UART IMU packets
        // have arrived past exposure time and imu_at performs true bracketed SLERP interpolation.
        const auto infer_start = std::chrono::steady_clock::now();
        auto armors = detector.detect(image);
        const auto infer_end = std::chrono::steady_clock::now();
        const double infer_ms =
          std::chrono::duration<double, std::milli>(infer_end - infer_start).count();

        armors.remove_if([&](const auto & a) { return a.color != enemy_color; });
        if (state.mode == io::Mode::outpost) {
          armors.remove_if([](const auto & a) { return a.name != auto_aim::ArmorName::outpost; });
        } else {
          armors.remove_if([](const auto & a) { return a.name == auto_aim::ArmorName::outpost; });
        }

        const auto frame_q = board->imu_at(timestamp + imu_time_delta);
        vision_solver.set_R_gimbal2world(frame_q);
        auto targets = tracker->track(armors, timestamp);

        const auto & observation = tracker->diagnostics();
        const bool rejecting = observation.rejected_count > 0;
        if (logged_session != tracker->session_id() || logged_state != tracker->state() ||
            (rejecting && !logged_rejection)) {
          const auto center = targets.empty() ? Eigen::VectorXd::Zero(11).eval() : targets.front().ekf_x();
          tools::logger()->info(
            "[Hero][Track] source={:.6f} session={} target={} state={}->{} "
            "accepted={} rejected={} association={:.3f} center=({:.3f},{:.3f},{:.3f}) "
            "velocity=({:.3f},{:.3f},{:.3f})",
            hero::seconds(timestamp), tracker->session_id(),
            targets.empty() ? "none" : auto_aim::ARMOR_NAMES[targets.front().name],
            logged_state, tracker->state(),
            observation.accepted_count, observation.rejected_count,
            observation.best_association_score,
            center[0], center[2], center[4], center[1], center[3], center[5]);
        }
        logged_session = tracker->session_id();
        logged_state = tracker->state();
        logged_rejection = rejecting;
        auto snap = std::make_shared<TrackSnapshot>();
        snap->valid = true;
        snap->targets = std::move(targets);
        snap->tracker_state = tracker->state();
        snap->image_time = timestamp;
        snap->mode = state.mode;
        snap->reset_generation = reset_generation;
        snap->tracker_session = tracker->session_id();
        snap->accepted_observations = observation.accepted_count;
        snap->rejected_observations = observation.rejected_count;
        snap->observation_time = hero::seconds(tracker->last_accepted_time());
#ifdef SP_HERO_SIM
        snap->sim_generation = sim_frame->generation;
        snap->sim_frame = sim_frame;
        snap->solved_armors = armors;
#endif
        snap->infer_ms = infer_ms;

        // Keep preview inputs immutable with the same snapshot used by the control decision.
        snap->frame_q = frame_q;
        if (display) {
          snap->preview_image = image.clone();
          for (const auto & armor : armors) {
            snap->display_armors.push_back({armor.points, armor.center, armor.name});
          }
        }
        std::shared_ptr<const TrackSnapshot> preview_snapshot = snap;
        hero::Decision display_decision;
        if (async_control) {
          std::lock_guard<std::mutex> lock(shared_mutex);
          shared_snapshot = snap;
          if (last_decision_snapshot && last_decision_snapshot->valid &&
              last_decision_snapshot->reset_generation == snap->reset_generation &&
              hero::seconds(infer_end) - hero::seconds(last_decision_snapshot->image_time)
                <= hero_config.max_frame_age) {
            display_decision = last_decision;
            preview_snapshot = last_decision_snapshot;
          } else {
            display_decision.reason = "awaiting_control";
          }
        } else {
          display_decision = run_control_step(*snap, sync_seen_gen, sync_log_time);
        }

#ifdef SP_HERO_SIM
        const auto & preview_frame = *preview_snapshot->sim_frame;
        preview_solver.set_camera_calibration(preview_frame.K, preview_frame.D,
          preview_frame.camera_to_gun, preview_frame.camera_relative_muzzle);
        preview_solver.set_R_gimbal2world(preview_frame.gun_to_world);
        board->visualize(preview_frame, display_decision, preview_snapshot->targets,
          preview_snapshot->solved_armors, preview_snapshot->tracker_state, preview_solver);
#endif
        // Non-blocking preview handoff so GUI rendering never injects jitter into vision/tracking.
        if (display) {
          std::unique_lock<std::mutex> dlock(display_mutex, std::try_to_lock);
          if (dlock.owns_lock()) {
            display_payload.image = preview_snapshot->preview_image;
            display_payload.frame_q = preview_snapshot->frame_q;
            display_payload.armors = preview_snapshot->display_armors;
            display_payload.decision = display_decision;
            display_payload.mode = preview_snapshot->mode;
            display_payload.infer_ms = preview_snapshot->infer_ms;
#ifdef SP_HERO_SIM
            display_payload.sim_frame = preview_snapshot->sim_frame;
#endif
            display_payload.dirty = true;
          }
        }
      }
    };

    std::exception_ptr vision_error;
    std::exception_ptr control_error;
    // Stop and join before referenced solvers, lambdas and state leave scope on an exception.
    struct JoinWorkers {
      std::atomic<bool> & stop;
      HeroCamera & camera;
      std::thread & control;
      std::thread & vision;
      ~JoinWorkers() {
        stop.store(true);
        camera.stop();
        if (vision.joinable()) vision.join();
        if (control.joinable()) control.join();
      }
    } join_workers{stop_all, camera, control_thread, vision_thread};

    if (async_control) {
      const auto period = std::chrono::microseconds(1000000 / control_hz);
      control_thread = std::thread([&, period]() {
        try {
          uint64_t seen_gen = 0;
          auto log_time = std::chrono::steady_clock::now();
          while (!stop_all.load() && !exiter.exit()) {
            const auto tick_start = std::chrono::steady_clock::now();
            std::shared_ptr<const TrackSnapshot> snap;
            {
              std::lock_guard<std::mutex> lock(shared_mutex);
              snap = shared_snapshot;
            }
            auto decision = run_control_step(*snap, seen_gen, log_time);
            {
              std::lock_guard<std::mutex> lock(shared_mutex);
              last_decision = decision;
              last_decision_snapshot = snap;
            }
            std::this_thread::sleep_until(tick_start + period);
          }
        } catch (const std::exception & e) {
          control_error = std::current_exception();
          tools::logger()->error("[Hero][Control] {}", e.what());
        } catch (...) {
          control_error = std::current_exception();
          tools::logger()->error("[Hero][Control] Unknown exception");
        }
        request_stop();
      });
    }

    if (display) {
      vision_thread = std::thread([&]() {
        try {
          run_vision_loop();
        } catch (...) {
          vision_error = std::current_exception();
          request_stop();
        }
      });
      while (!stop_all.load() && !exiter.exit()) {
        DisplayPayload frame;
        {
          std::lock_guard<std::mutex> dlock(display_mutex);
          if (display_payload.dirty) {
            frame = std::move(display_payload);
            display_payload.dirty = false;
          }
        }
        if (!frame.image.empty()) {
          // Drawing must not mutate the immutable image retained by a control snapshot.
          frame.image = frame.image.clone();
          for (const auto & armor : frame.armors) {
            const cv::Scalar color(0, 255, 0);
            for (std::size_t i = 0; i < armor.points.size(); ++i) {
              cv::line(
                frame.image, armor.points[i], armor.points[(i + 1) % armor.points.size()], color, 2);
            }
            cv::putText(
              frame.image, auto_aim::ARMOR_NAMES[armor.name],
              armor.center + cv::Point2f(6.0f, -6.0f),
              cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
          }

#ifdef SP_HERO_SIM
          display_solver.set_camera_calibration(frame.sim_frame->K, frame.sim_frame->D,
            frame.sim_frame->camera_to_gun, frame.sim_frame->camera_relative_muzzle);
#endif
          if (frame.decision.command.control) {
            display_solver.set_R_gimbal2world(frame.frame_q);
            const std::vector<cv::Point3f> aim_pts{{
              static_cast<float>(frame.decision.aim_point[0]),
              static_cast<float>(frame.decision.aim_point[1]),
              static_cast<float>(frame.decision.aim_point[2])}};
            const auto px = display_solver.world2pixel(aim_pts);
            if (!px.empty()) {
              const cv::Scalar aim_color =
                frame.decision.command.shoot ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 255);
              cv::circle(frame.image, px.front(), 8, aim_color, 2);
            }
          }

          const auto line1 = fmt::format(
            "{} | {} | mode={} | shoot={}", frame.decision.reason, strategy_tag(frame.decision),
            io::MODES[frame.mode], frame.decision.command.shoot ? 1 : 0);
          const auto line2 = fmt::format(
            "infer={:.1f}ms | v={:.2f}m/s | w={:.2f}rad/s | tf={:.3f}s prob={:.2f}",
            frame.infer_ms, frame.decision.filtered_speed, frame.decision.target_omega,
            frame.decision.flight_time, frame.decision.hit_probability);
          cv::putText(
            frame.image, line1, {20, 36}, cv::FONT_HERSHEY_SIMPLEX, 0.75, {0, 255, 255}, 2);
          cv::putText(
            frame.image, line2, {20, 68}, cv::FONT_HERSHEY_SIMPLEX, 0.65, {255, 255, 0}, 2);
          cv::imshow("Hero", frame.image);
        }
        if (cv::waitKey(15) == 'q') {
          request_stop();
          break;
        }
      }
      request_stop();
      if (vision_thread.joinable()) vision_thread.join();
      if (vision_error) std::rethrow_exception(vision_error);
    } else {
      run_vision_loop();
    }

    request_stop();
    if (control_thread.joinable()) control_thread.join();
    if (control_error) std::rethrow_exception(control_error);
    board->send({false, false, 0, 0}, true);
    return 0;
  } catch (const std::exception & error) {
    stop_all.store(true);
    if (vision_thread.joinable()) vision_thread.join();
    if (control_thread.joinable()) control_thread.join();
    if (board) board->send({false, false, 0, 0}, true);
    tools::logger()->error("[Hero] {}", error.what());
    return 1;
  }
}
