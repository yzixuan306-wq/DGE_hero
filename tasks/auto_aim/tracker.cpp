#include "tracker.hpp"

#include <yaml-cpp/yaml.h>

#include <tuple>
#include <atomic>
#include <algorithm>
#include <set>
#include <cmath>
#include <stdexcept>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace {
std::atomic<uint64_t> next_tracking_session{0};
}
Tracker::Tracker(const std::string & config_path, Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now()),
  omni_target_priority_{ArmorPriority::fifth}
{
  auto yaml = YAML::LoadFile(config_path);
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>();
  if (yaml["max_detect_lost_count"])
    max_detect_lost_count_ = yaml["max_detect_lost_count"].as<int>();
  if (yaml["max_detect_duration"])
    max_detect_duration_ = yaml["max_detect_duration"].as<double>();
  if (max_detect_lost_count_ < 0 || !std::isfinite(max_detect_duration_) ||
      max_detect_duration_ <= 0 || max_detect_duration_ > 1.0)
    throw std::invalid_argument("Invalid bounded acquisition configuration");
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>();
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>();
  normal_temp_lost_count_ = max_temp_lost_count_;
  if (yaml["ekf_v1"]) ekf_v1_ = yaml["ekf_v1"].as<double>();
  if (yaml["ekf_v2"]) ekf_v2_ = yaml["ekf_v2"].as<double>();
  if (yaml["ekf_r_yaw_pitch"]) {
    const double val = yaml["ekf_r_yaw_pitch"].as<double>();
    if (val > 0 && std::isfinite(val)) ekf_r_yaw_pitch_ = val;
  }
  if (yaml["ekf_initial_omega_std"]) {
    const double std = yaml["ekf_initial_omega_std"].as<double>();
    if (!std::isfinite(std) || std <= 0 || std > 20)
      throw std::invalid_argument("ekf_initial_omega_std must be in (0, 20] rad/s");
    ekf_initial_omega_variance_ = std * std;
  }
  if (yaml["ekf_r_p0"]) {
    const double val = yaml["ekf_r_p0"].as<double>();
    if (val > 0 && std::isfinite(val)) ekf_r_p0_ = val;
  }
  if (yaml["ekf_single_plate_omega_thresh"]) {
    const double val = yaml["ekf_single_plate_omega_thresh"].as<double>();
    if (val >= 0 && std::isfinite(val)) ekf_single_plate_omega_thresh_ = val;
  }
  if (yaml["ekf_fix_single_plate_radius"]) {
    ekf_fix_single_plate_radius_ = yaml["ekf_fix_single_plate_radius"].as<bool>();
  }
}

std::string Tracker::state() const { return state_; }

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, bool use_enemy_color,
  ArmorName preferred_target)
{
  diagnostics_ = {};
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }
  // 过滤掉非我方装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });

  // 过滤前哨站顶部装甲板
  armors.remove_if([this](const auto_aim::Armor & a) {
    return a.name == ArmorName::outpost &&
           solver_.oupost_reprojection_error(a, 27.5 * CV_PI / 180.0) <
             solver_.oupost_reprojection_error(a, -15 * CV_PI / 180.0);
  });

  // 优先选择靠近图像中心的装甲板
  armors.sort([](const Armor & a, const Armor & b) {
    cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
    auto distance_1 = cv::norm(a.center - img_center);
    auto distance_2 = cv::norm(b.center - img_center);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort(
    [](const auto_aim::Armor & a, const auto_aim::Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t, preferred_target);
  }

  else {
    found = update_target(armors, t);
  }

  state_machine(found, t);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {};
  }

  // 收敛效果检测：
  if (
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
    (0.4 * target_.ekf().window_size)) {
    tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {};
  }

  if (state_ == "lost") return {};

  std::list<Target> targets = {target_};
  return targets;
}

std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  omniperception::DetectionResult switch_target{std::list<Armor>(), t, 0, 0};
  omniperception::DetectionResult temp_target{std::list<Armor>(), t, 0, 0};
  if (!detection_queue.empty()) {
    temp_target = detection_queue.front();
  }

  diagnostics_ = {};
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  // 优先选择靠近图像中心的装甲板
  armors.sort([](const Armor & a, const Armor & b) {
    cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
    auto distance_1 = cv::norm(a.center - img_center);
    auto distance_2 = cv::norm(b.center - img_center);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort([](const Armor & a, const Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  // 此时主相机画面中出现了优先级更高的装甲板，切换目标
  else if (state_ == "tracking" && !armors.empty() && armors.front().priority < target_.priority) {
    found = set_target(armors, t);
    tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[armors.front().name]);
  }

  // 此时全向感知相机画面中出现了优先级更高的装甲板，切换目标
  else if (
    state_ == "tracking" && !temp_target.armors.empty() &&
    temp_target.armors.front().priority < target_.priority && target_.convergened()) {
    state_ = "switching";
    switch_target = omniperception::DetectionResult{
      temp_target.armors, t, temp_target.delta_yaw, temp_target.delta_pitch};
    omni_target_priority_ = temp_target.armors.front().priority;
    found = false;
    tools::logger()->debug("omniperception find higher priority target");
  }

  else if (state_ == "switching") {
    found = !armors.empty() && armors.front().priority == omni_target_priority_;
  }

  else if (state_ == "detecting" && pre_state_ == "switching") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  pre_state_ = state_;
  // 更新状态机
  state_machine(found, t);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {switch_target, {}};  // 返回switch_target和空的targets
  }

  if (state_ == "lost") return {switch_target, {}};  // 返回switch_target和空的targets

  std::list<Target> targets = {target_};
  return {switch_target, targets};
}

void Tracker::state_machine(bool found, std::chrono::steady_clock::time_point t)
{
  if (state_ == "lost") {
    if (!found) return;

    state_ = "detecting";
    detect_count_ = 1;
    detect_lost_count_ = 0;
    detect_start_time_ = t;
  }

  else if (state_ == "detecting") {
    // Retain the filter through brief misses, while bounding the age of all
    // confirmation evidence. Missing/rejected observations never confirm a target.
    const bool expired = max_detect_lost_count_ > 0 &&
      std::chrono::duration<double>(t - detect_start_time_).count() > max_detect_duration_;
    if (expired) {
      detect_count_ = 0;
      state_ = "lost";
      return;
    }
    if (found) {
      detect_lost_count_ = 0;
      detect_count_++;
      if (detect_count_ >= min_detect_count_) state_ = "tracking";
    } else if (++detect_lost_count_ > max_detect_lost_count_) {
      detect_count_ = 0;
      state_ = "lost";
    }
  }

  else if (state_ == "tracking") {
    if (found) return;

    temp_lost_count_ = 1;
    state_ = "temp_lost";
  }

  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
      detect_count_ = 0;
      detect_lost_count_ = 0;
      detect_start_time_ = t;
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) state_ = "lost";
    }
  }

  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
    } else {
      temp_lost_count_++;
      if (target_.name == ArmorName::outpost)
        //前哨站的temp_lost_count需要设置的大一些
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      else
        max_temp_lost_count_ = normal_temp_lost_count_;

      if (temp_lost_count_ > max_temp_lost_count_) state_ = "lost";
    }
  }
}

bool Tracker::set_target(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, ArmorName preferred_target)
{
  if (armors.empty()) return false;

  // A requested identity is a restriction, not merely a sorting preference.
  // Its brief absence must not silently initialize a different robot.
  auto selected = armors.begin();
  if (preferred_target != ArmorName::not_armor) {
    selected = std::find_if(armors.begin(), armors.end(),
      [&](const Armor & armor) { return armor.name == preferred_target; });
    if (selected == armors.end()) return false;
    const double age = std::chrono::duration<double>(t - last_accepted_time_).count();
    if (session_id_ != 0 && target_.name == preferred_target && age >= 0.0) {
      // Retain the spatial identity for as long as the caller retains its class
      // lock. A timeout must not silently turn this into a class-only acquisition;
      // the selector explicitly releases the preference for a confirmed handover.
      auto anchor = target_;
      anchor.predict(t);
      selected = armors.end();
      double best_score = std::numeric_limits<double>::infinity();
      for (auto it = armors.begin(); it != armors.end(); ++it) {
        if (it->name != preferred_target || it->type != target_.armor_type) continue;
        solver_.solve(*it);
        if (const auto association = anchor.associate(*it)) {
          if (association->score < best_score) {
            best_score = association->score;
            selected = it;
          }
        }
      }
      if (selected == armors.end()) return false;
    }
  }
  auto & armor = *selected;
  solver_.solve(armor);

  // 根据兵种优化初始化参数
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, ekf_initial_omega_variance_, ekf_r_p0_, ekf_r_p0_, ekf_r_p0_}};
    target_ = Target(armor, t, 0.2, 2, P0_dig);
    target_.set_process_noise(ekf_v1_, ekf_v2_);
    target_.set_hero_ekf_params(
      ekf_r_yaw_pitch_, ekf_single_plate_omega_thresh_, ekf_fix_single_plate_radius_);
  }

  else if (armor.name == ArmorName::outpost) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.2765, 3, P0_dig);
  }

  else if (armor.name == ArmorName::base) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, ekf_initial_omega_variance_, 1e-4, 0, 0}};
    target_ = Target(armor, t, 0.3205, 3, P0_dig);
    target_.set_process_noise(ekf_v1_, ekf_v2_);
    target_.set_hero_ekf_params(
      ekf_r_yaw_pitch_, ekf_single_plate_omega_thresh_, ekf_fix_single_plate_radius_);
  }

  else {
    const double init_r = (armor.name == ArmorName::one) ? 0.26 : 0.2;
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, ekf_initial_omega_variance_, ekf_r_p0_, ekf_r_p0_, ekf_r_p0_}};
    target_ = Target(armor, t, init_r, 4, P0_dig);
    target_.set_process_noise(ekf_v1_, ekf_v2_);
    target_.set_hero_ekf_params(
      ekf_r_yaw_pitch_, ekf_single_plate_omega_thresh_, ekf_fix_single_plate_radius_);
  }

  session_id_ = ++next_tracking_session;
  last_accepted_time_ = t;
  diagnostics_.candidate_count = static_cast<int>(std::count_if(armors.begin(), armors.end(),
    [&](const Armor & candidate) { return candidate.name == armor.name && candidate.type == armor.type; }));
  diagnostics_.accepted_count = 1;
  diagnostics_.rejected_count = diagnostics_.candidate_count - 1;
  diagnostics_.best_association_score = 0;
  diagnostics_.accepted_plate_ids = {0};
  diagnostics_.accepted_positions = {armor.xyz_in_world};
  return true;
}

bool Tracker::update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  target_.predict(t);
  // Match every candidate against the same predicted state, before any observation
  // can move it. Multiple detections may update distinct plates, never the same
  // plate twice in one image (duplicates or another same-labelled robot).
  const auto prior = target_;
  struct Candidate {
    Armor * armor;
    ArmorAssociation association;
  };
  std::vector<Candidate> candidates;
  for (auto & armor : armors) {
    if (armor.name != target_.name || armor.type != target_.armor_type) continue;
    ++diagnostics_.candidate_count;
    solver_.solve(armor);
    if (const auto match = prior.associate(armor)) {
      diagnostics_.best_association_score = std::min(diagnostics_.best_association_score, match->score);
      candidates.push_back({&armor, *match});
    }
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
    if (a.association.score != b.association.score) return a.association.score < b.association.score;
    if (a.armor->confidence != b.armor->confidence) return a.armor->confidence > b.armor->confidence;
    return a.armor->center.x < b.armor->center.x;
  });
  std::set<int> used_plates;
  for (const auto & candidate : candidates) {
    const int plate_id = candidate.association.plate_id;
    if (used_plates.count(plate_id)) continue;
    if (target_.update_associated(*candidate.armor, plate_id)) {
      used_plates.insert(plate_id);
      ++diagnostics_.accepted_count;
      diagnostics_.accepted_plate_ids.push_back(plate_id);
      diagnostics_.accepted_positions.push_back(candidate.armor->xyz_in_world);
    }
  }
  diagnostics_.rejected_count = diagnostics_.candidate_count - diagnostics_.accepted_count;
  if (diagnostics_.accepted_count > 0) last_accepted_time_ = t;
  return diagnostics_.accepted_count > 0;
}

}  // namespace auto_aim
