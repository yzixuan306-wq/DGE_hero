#ifndef AUTO_AIM__TRACKER_HPP
#define AUTO_AIM__TRACKER_HPP

#include <Eigen/Dense>
#include <chrono>
#include <list>
#include <cstdint>
#include <limits>
#include <vector>
#include <string>

#include "armor.hpp"
#include "solver.hpp"
#include "target.hpp"
#include "tasks/omniperception/perceptron.hpp"
#include "tools/thread_safe_queue.hpp"

namespace auto_aim
{
struct TrackingDiagnostics
{
  int candidate_count = 0;
  int accepted_count = 0;
  int rejected_count = 0;
  double best_association_score = std::numeric_limits<double>::infinity();
  std::vector<int> accepted_plate_ids;
  std::vector<Eigen::Vector3d> accepted_positions;
};

class Tracker
{
public:
  Tracker(const std::string & config_path, Solver & solver);

  std::string state() const;
  uint64_t session_id() const { return session_id_; }
  std::chrono::steady_clock::time_point last_accepted_time() const { return last_accepted_time_; }
  const TrackingDiagnostics & diagnostics() const { return diagnostics_; }

  // preferred_target restricts lost-state acquisition only; a missing match returns no target.
  std::list<Target> track(
    std::list<Armor> & armors, std::chrono::steady_clock::time_point t,
    bool use_enemy_color = true,
    ArmorName preferred_target = ArmorName::not_armor);

  std::tuple<omniperception::DetectionResult, std::list<Target>> track(
    const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
    std::chrono::steady_clock::time_point t, bool use_enemy_color = true);

private:
  uint64_t session_id_ = 0;
  std::chrono::steady_clock::time_point last_accepted_time_{};
  TrackingDiagnostics diagnostics_;
  Solver & solver_;
  Color enemy_color_;
  int min_detect_count_;
  int max_temp_lost_count_;
  int detect_count_;
  int detect_lost_count_ = 0;
  int max_detect_lost_count_ = 0;  // Opt in per profile; other robots keep consecutive confirmation.
  double max_detect_duration_ = 0.5;
  std::chrono::steady_clock::time_point detect_start_time_{};
  int temp_lost_count_;
  int outpost_max_temp_lost_count_;
  int normal_temp_lost_count_;
  double ekf_v1_ = 100.0;
  double ekf_v2_ = 400.0;
  double ekf_r_yaw_pitch_ = 4e-3;
  double ekf_r_p0_ = 1.0;
  double ekf_initial_omega_variance_ = 100.0;
  double ekf_single_plate_omega_thresh_ = 0.0;
  bool ekf_fix_single_plate_radius_ = false;
  std::string state_, pre_state_;
  Target target_;
  std::chrono::steady_clock::time_point last_timestamp_;
  ArmorPriority omni_target_priority_;

  void state_machine(bool found, std::chrono::steady_clock::time_point t);

  bool set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t,
                  ArmorName preferred_target = ArmorName::not_armor);

  bool update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TRACKER_HPP
