#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "armor.hpp"
#include "tools/extended_kalman_filter.hpp"

namespace auto_aim
{

struct ArmorAssociation
{
  int plate_id = -1;
  double score = 0;
};

class Target
{
public:
  ArmorName name = ArmorName::not_armor;
  ArmorType armor_type = ArmorType::small;
  ArmorPriority priority = ArmorPriority::fifth;
  bool jumped = false;
  int last_id = 0;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig);
  Target(double x, double vyaw, double radius, double h);

  void predict(std::chrono::steady_clock::time_point t);
  void predict(double dt);
  bool update(const Armor & armor);
  // A geometric gate independent of EKF covariance prevents a second same-name
  // robot from dragging the current model toward itself.
  std::optional<ArmorAssociation> associate(const Armor & armor) const;
  bool update_associated(const Armor & armor, int plate_id);

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  bool diverged() const;

  bool convergened();

  void set_process_noise(double v1, double v2);

  void set_hero_ekf_params(
    double r_yaw_pitch, double single_plate_omega_thresh, bool fix_single_plate_radius);

  bool isinit = false;

  bool checkinit();

private:
  int armor_num_;
  int switch_count_;
  int update_count_;

  bool is_switch_, is_converged_;
  double process_noise_v1_ = 100.0;
  double process_noise_v2_ = 400.0;
  double r_yaw_pitch_ = 4e-3;
  double single_plate_omega_thresh_ = 0.0;
  bool fix_single_plate_radius_ = false;

  tools::ExtendedKalmanFilter ekf_;
  std::chrono::steady_clock::time_point t_;

  bool update_ypda(const Armor & armor, int id, bool rotation_observed);  // yaw pitch distance angle

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP
