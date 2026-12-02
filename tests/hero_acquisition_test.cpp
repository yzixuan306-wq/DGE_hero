#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/hero/adapter.hpp"

namespace {
using Clock = std::chrono::steady_clock;
void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
struct Fixture {
  auto_aim::Solver solver;
  auto_aim::Tracker tracker;
  hero::Adapter adapter;
  Clock::time_point time = Clock::now();
  bool omni;
  Fixture(const char * path, bool use_omni = false)
    : solver(path), tracker(path, solver), adapter(path), omni(use_omni) {
    Eigen::Matrix3d K, R;
    K << 1303.68,0,720, 0,1303.68,540, 0,0,1;
    R << 0,0,1, -1,0,0, 0,-1,0;
    solver.set_camera_calibration(K, Eigen::Matrix<double,1,5>::Zero(), R, {0,0,0});
    solver.set_R_gimbal2world(Eigen::Quaterniond::Identity());
  }
  auto_aim::Armor observation(double y = 0) {
    const auto points = solver.reproject_armor({5.74,y,.1}, 0, auto_aim::big, auto_aim::one);
    auto_aim::Armor armor(0, .99f, cv::boundingRect(points), points);
    armor.name = auto_aim::one; armor.type = auto_aim::big;
    armor.color = auto_aim::blue; armor.priority = auto_aim::first;
    return armor;
  }
  std::list<auto_aim::Target> frame(bool found, int ms = 8, bool distractor = false) {
    time += std::chrono::milliseconds(ms);
    std::list<auto_aim::Armor> armors;
    if (found) armors.push_back(observation());
    if (distractor) armors.push_back(observation(1.2));
    if (omni) {
      const std::vector<omniperception::DetectionResult> queue;
      return std::get<1>(tracker.track(queue, armors, time));
    }
    return tracker.track(armors, time);
  }
  void check_no_control(const std::list<auto_aim::Target> & targets) {
    const auto result = adapter.update(targets, tracker.state(), time, time, 15, 0, 0, true);
    check(!result.command.control && !result.command.shoot, "unconfirmed target produced control/fire");
  }
};
void short_gaps(const char * path, bool omni) {
  Fixture f(path, omni);
  f.check_no_control(f.frame(true));
  const auto session = f.tracker.session_id();
  for (int detection = 1; detection < 5; ++detection) {
    const auto last_accepted = f.tracker.last_accepted_time();
    const auto missing = f.frame(false, 8, true);
    check(f.tracker.state() == "detecting" && f.tracker.session_id() == session,
          "one missing image destroyed acquisition");
    check(f.tracker.diagnostics().accepted_count == 0 &&
          f.tracker.last_accepted_time() == last_accepted,
          "distractor was counted as acquisition evidence");
    f.check_no_control(missing);
    const auto targets = f.frame(true);
    if (detection < 4) {
      check(f.tracker.state() == "detecting", "missing images counted toward confirmation");
      f.check_no_control(targets);
    } else {
      check(f.tracker.state() == "tracking" && !targets.empty(),
            "five accepted images with short gaps did not confirm");
      check(f.tracker.session_id() == session, "short gaps rebuilt the filter session");
    }
  }
}
void bounded_gaps(const char * path) {
  Fixture f(path);
  f.frame(true);
  const auto session = f.tracker.session_id();
  f.check_no_control(f.frame(false));
  f.check_no_control(f.frame(false));
  check(f.tracker.state() == "detecting", "two-image acquisition gap was not tolerated");
  check(f.frame(false).empty() && f.tracker.state() == "lost", "extended gap retained stale acquisition");
  f.check_no_control(f.frame(true));
  check(f.tracker.session_id() > session && f.tracker.state() == "detecting",
        "fresh acquisition reused the expired session");
  f.frame(false, 90); f.frame(false, 90); f.frame(true, 90);
  f.frame(false, 90); f.frame(false, 90);
  check(f.frame(true, 90).empty() && f.tracker.state() == "lost",
        "slow intermittent evidence survived the acquisition time limit");
  f.check_no_control(f.frame(true));
  for (int i = 0; i < 3; ++i) {
    const auto targets = f.frame(true);
    check(f.tracker.state() == "detecting", "expired evidence counted toward fresh confirmation");
    f.check_no_control(targets);
  }
  f.frame(true);
  check(f.tracker.state() == "tracking", "normal consecutive detection no longer confirms");
  Fixture slow(path);
  for (int i = 0; i < 5; ++i) slow.frame(true, 90);
  check(slow.tracker.state() == "tracking", "valid slow consecutive acquisition was timed out");
}
}
int main(int argc, char ** argv) {
  try {
    check(argc == 2, "config required");
    short_gaps(argv[1], false); short_gaps(argv[1], true); bounded_gaps(argv[1]);
    std::cout << "hero bounded acquisition regression passed\n";
    return 0;
  } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
