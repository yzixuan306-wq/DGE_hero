#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "tasks/hero/adapter.hpp"

namespace {
void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
struct Fixture {
  hero::Controller controller;
  hero::Input in;
  explicit Fixture(hero::Config config) : controller(config) {
    in.enabled = in.tracking = true;
    in.now = in.image_time = 10;
    in.bullet_speed = 15;
    hero::TargetState target;
    target.identity = 1;
    target.rotation_observed = true;
    target.x = {-5.32, 0, -.44, 0, -.274, 0, 0, 0, .26, 0, 0};
    in.target = target;
  }
  hero::Decision frame(double offset) {
    in.now = in.image_time = in.image_time + .02;
    in.target->x[6] = hero::wrap_angle(std::atan2(-.44, -5.32) + CV_PI / 4 + offset);
    const auto result = controller.update(in);
    check(result.command.control && !result.spin, "non-spinning fixture did not produce control");
    return result;
  }
};
hero::Config config(const char * path) {
  auto c = hero::load_config(path);
  c.auto_fire = false;
  c.launch_delay = 0;
  c.settle_frames = 1;
  c.allow_duplicate_image_time = true;
  return c;
}
void tie_jitter(const char * path) {
  Fixture f(config(path));
  auto previous = f.frame(-.002);
  int switches = 0;
  double max_step = 0;
  for (int i = 0; i < 100; ++i) {
    const auto next = f.frame(i % 2 ? -.002 : .002);
    switches += next.armor_id != previous.armor_id;
    max_step = std::max(max_step, std::abs(hero::wrap_angle(next.command.yaw - previous.command.yaw)));
    previous = next;
  }
  std::cout << "plate tie jitter: switches=" << switches << ", max_yaw_step_deg="
            << max_step * 180 / CV_PI << '\n';
  check(switches == 0 && max_step < .002, "static target alternates between adjacent plates");
}
void confirmed_switch(const char * path) {
  Fixture f(config(path));
  const int original = f.frame(-.002).armor_id;
  check(f.frame(.15).armor_id == original, "one noisy image changed the selected plate");
  for (int tick = 0; tick < 12; ++tick) {
    f.in.now += .001;
    check(f.controller.update(f.in).armor_id == original, "duplicate control ticks confirmed a plate switch");
  }
  check(f.frame(.15).armor_id == original, "two images prematurely confirmed a switch");
  const int switched = f.frame(.15).armor_id;
  check(switched != original, "sustained phase change did not switch plates");
  check(f.frame(-.15).armor_id == switched, "reverse noise immediately changed plates");
  check(f.frame(.15).armor_id == switched, "best current plate was not retained");
  check(f.frame(-.15).armor_id == switched, "interrupted evidence was accumulated");
  f.in.temp_lost = true;
  for (int i = 0; i < 5; ++i) {
    const auto result = f.frame(-.15);
    check(result.armor_id == switched && !result.command.shoot,
          "temporary-loss prediction confirmed a different plate or fired");
  }
  f.in.temp_lost = false;
  check(f.frame(-.15).armor_id == switched && f.frame(-.15).armor_id == switched,
        "temporary-loss evidence carried into recovery");
  check(f.frame(-.15).armor_id == original, "recovered observations did not switch back");
  f.frame(.15);
  f.in.target->identity = 2;
  check(f.frame(.15).armor_id == switched, "old target plate lock leaked into a new session");
}
void unavailable_plate(const char * path) {
  Fixture f(config(path));
  const auto initial = f.frame(.002);
  check(initial.armor_id != 0, "unavailable-plate fixture selected plate zero");
  f.in.target->rotation_observed = false;
  check(f.frame(.002).armor_id == 0, "missing geometry retained an unavailable plate");
  Fixture back_facing(config(path));
  const int original = back_facing.frame(-.002).armor_id;
  check(back_facing.frame(1.0).armor_id != original, "hysteresis retained a back-facing plate");
}
}
int main(int argc, char ** argv) {
  try {
    check(argc == 2, "config required");
    tie_jitter(argv[1]); confirmed_switch(argv[1]); unavailable_plate(argv[1]);
    std::cout << "hero plate selection regression passed\n";
    return 0;
  } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
