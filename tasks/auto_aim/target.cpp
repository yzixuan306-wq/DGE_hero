#include "target.hpp"

#include <algorithm>
#include <numeric>
#include <limits>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
  Eigen::VectorXd P0_dig)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(armor_num),
  t_(t),
  is_switch_(false),
  is_converged_(false),
  switch_count_(0)
{
  auto r = radius;
  priority = armor.priority;
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  // 旋转中心的坐标
  auto center_x = xyz[0] + r * std::cos(ypr[0]);
  auto center_y = xyz[1] + r * std::sin(ypr[0]);
  auto center_z = xyz[2];

  // x vx y vy z vz a w r l h
  // a: angle
  // w: angular velocity
  // l: r2 - r1
  // h: z2 - z1
  Eigen::VectorXd x0{{center_x, 0, center_y, 0, center_z, 0, ypr[0], 0, r, 0, 0}};  //初始化预测量
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

Target::Target(double x, double vyaw, double radius, double h) : armor_num_(4)
{
  Eigen::VectorXd x0{{x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h}};
  Eigen::VectorXd P0_dig{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  predict(dt);
  t_ = t;
}

void Target::predict(double dt)
{
  // 状态转移矩阵
  // clang-format off
  Eigen::MatrixXd F{
    {1, dt,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  1, dt,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  1, dt,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  1, dt,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1}
  };
  // clang-format on

  // Piecewise White Noise Model
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  double v1, v2;
  if (name == ArmorName::outpost) {
    v1 = 10;   // 前哨站加速度方差
    v2 = 0.1;  // 前哨站角加速度方差
  } else {
    v1 = process_noise_v1_;  // 加速度方差
    v2 = process_noise_v2_;  // 角加速度方差
    if (fix_single_plate_radius_ && !jumped &&
        std::abs(ekf_.x[7]) < single_plate_omega_thresh_) {
      // 单板低转速阶段收紧角加速度过程噪声 Q，抑制 PnP yaw 抖动导致的角速度与中心点漂移
      v2 *= 0.25;
    }
  }
  const double vz = std::min(v1 * 0.05, 2.0);  // 地面目标几乎无竖直加速度，按比例压低 z/vz 过程噪声以抑制 Pitch 抖动并保持与 R_pitch 量纲一致
  auto a = dt * dt * dt * dt / 4;
  auto b = dt * dt * dt / 2;
  auto c = dt * dt;
  // 预测过程噪声偏差的方差
  // clang-format off
  Eigen::MatrixXd Q{
    {a * v1, b * v1,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {b * v1, c * v1,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0, a * v1, b * v1,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0, b * v1, c * v1,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0, a * vz, b * vz,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0, b * vz, c * vz,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0, a * v2, b * v2, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0, b * v2, c * v2, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0}
  };
  // clang-format on

  // 防止夹角求和出现异常值
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    x_prior[6] = tools::limit_rad(x_prior[6]);
    return x_prior;
  };

  // 前哨站恒定转速先验约束 (0.4 r/s ≈ 2.51327 rad/s)
  if (this->convergened() && this->name == ArmorName::outpost && std::abs(this->ekf_.x[7]) > 2.0)
    this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.5132741228718345 : -2.5132741228718345;

  ekf_.predict(F, Q, f);
}

std::optional<ArmorAssociation> Target::associate(const Armor & armor) const
{
  if (!armor.xyz_in_world.allFinite() || !armor.ypr_in_world.allFinite() ||
      !armor.ypd_in_world.allFinite() || armor.ypd_in_world[2] <= 0) return {};

  // Normal yaw alone is ambiguous on a distant frontal plate. Associate using the
  // observed bearing as well: the adjacent plate is a different physical point.
  int id = 0;
  double best_score = std::numeric_limits<double>::infinity();
  const auto plates = armor_xyza_list();
  const double range = armor.ypd_in_world[2];
  for (int i = 0; i < armor_num_; ++i) {
    const auto predicted = tools::xyz2ypd(plates[i].head<3>());
    const double dyaw = tools::limit_rad(armor.ypd_in_world[0] - predicted[0]);
    const double dpitch = tools::limit_rad(armor.ypd_in_world[1] - predicted[1]);
    const double normal = tools::limit_rad(armor.ypr_in_world[0] - plates[i][3]);
    const double bearing_error = range * std::hypot(dyaw, dpitch);
    const double depth_std = std::max(0.10, 0.03 * range * range);
    const double depth_error = (range - predicted[2]) / depth_std;
    const double score = tools::square(bearing_error / 0.03) +
      tools::square(normal / 0.5) + depth_error * depth_error;
    if (score < best_score) { best_score = score; id = i; }
  }
  // The score's transverse term uses a fixed 3 cm scale. This absolute gate is
  // intentionally not widened by large initial/temporary-loss EKF covariance.
  constexpr double max_association_score = 64.0;
  if (!std::isfinite(best_score) || best_score > max_association_score) return {};
  return ArmorAssociation{id, best_score};
}

bool Target::update(const Armor & armor)
{
  const auto match = associate(armor);
  return match && update_associated(armor, match->plate_id);
}

bool Target::update_associated(const Armor & armor, int id)
{
  if (id < 0 || id >= armor_num_ || !armor.xyz_in_world.allFinite() ||
      !armor.ypr_in_world.allFinite() || !armor.ypd_in_world.allFinite() ||
      armor.ypd_in_world[2] <= 0) return false;
  const bool rotation_observed = jumped || id != 0;
  if (!update_ypda(armor, id, rotation_observed)) return false;

  jumped = rotation_observed;
  is_switch_ = id != last_id;
  if (is_switch_) ++switch_count_;
  last_id = id;
  ++update_count_;
  return true;
}

bool Target::update_ypda(const Armor & armor, int id, bool rotation_observed)
{
  //观测jacobi
  Eigen::MatrixXd H = h_jacobian(ekf_.x, id);
  if (fix_single_plate_radius_ && !rotation_observed && name != ArmorName::outpost) {
    // A single plate does not observe the radius, even when noisy yaw suggests spin.
    // Keep its prior until a spatially consistent second plate has been observed.
    H.col(8).setZero();
    H.col(9).setZero();
    H.col(10).setZero();
  }
  // Eigen::VectorXd R_dig{{4e-3, 4e-3, 1, 9e-2}};
  auto center_yaw = std::atan2(armor.xyz_in_world[1], armor.xyz_in_world[0]);
  auto delta_angle = tools::limit_rad(armor.ypr_in_world[0] - center_yaw);
  const double dist = std::abs(armor.ypd_in_world[2]);
  // 远距离 PnP 测距误差随距离近似二次增长，同时角度误差在斜视角放大
  const double r_dist = std::log(std::abs(delta_angle) + 1.0) + 1.0 + 0.002 * dist * dist;
  const double r_angle = std::log(dist + 1.0) / 200.0 + 9e-2;
  Eigen::VectorXd R_dig{{r_yaw_pitch_, r_yaw_pitch_, r_dist, r_angle}};

  //测量过程噪声偏差的方差
  Eigen::MatrixXd R = R_dig.asDiagonal();

  // 定义非线性转换函数h: x -> z
  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd ypd = tools::xyz2ypd(xyz);
    auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return {ypd[0], ypd[1], ypd[2], angle};
  };

  // 防止夹角求差出现异常值
  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  Eigen::VectorXd z{{ypd[0], ypd[1], ypd[2], ypr[0]}};  //获得观测量

  // Reject a bad observation before it changes the state or marks a plate switch.
  const Eigen::VectorXd innovation = z_subtract(z, h(ekf_.x));
  const Eigen::MatrixXd S = H * ekf_.P * H.transpose() + R;
  const auto decomposition = S.ldlt();
  if (decomposition.info() != Eigen::Success || !decomposition.isPositive()) return false;
  const double nis = innovation.dot(decomposition.solve(innovation));
  if (!std::isfinite(nis) || (update_count_ >= 3 && nis > 25.0)) {
    ekf_.data["observation_rejected"] = 1;
    ekf_.data["rejected_nis"] = nis;
    return false;
  }
  const auto prior = ekf_;
  ekf_.update(z, H, R, h, z_subtract);
  const auto & x = ekf_.x;
  const bool valid_geometry = x.allFinite() && ekf_.P.allFinite() &&
    x[8] > 0.05 && x[8] < 0.5 &&
    (armor_num_ != 4 || (x[8] + x[9] > 0.05 && x[8] + x[9] < 0.5));
  if (!valid_geometry) {
    ekf_ = prior;
    ekf_.data["observation_rejected"] = 1;
    return false;
  }
  ekf_.data["observation_rejected"] = 0;
  return true;
}

Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

const tools::ExtendedKalmanFilter & Target::ekf() const { return ekf_; }

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;

  for (int i = 0; i < armor_num_; i++) {
    auto angle = tools::limit_rad(ekf_.x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(ekf_.x, i);
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], angle});
  }
  return _armor_xyza_list;
}

bool Target::diverged() const
{
  auto r_ok = ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5;
  auto l_ok = ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5;

  if (r_ok && l_ok) return false;

  tools::logger()->debug("[Target] r={:.3f}, l={:.3f}", ekf_.x[8], ekf_.x[9]);
  return true;
}

bool Target::convergened()
{
  if (this->name != ArmorName::outpost && update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  // 前哨站特殊判断
  if (this->name == ArmorName::outpost && update_count_ > 10 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}

void Target::set_process_noise(double v1, double v2)
{
  if (v1 > 0 && std::isfinite(v1)) process_noise_v1_ = v1;
  if (v2 > 0 && std::isfinite(v2)) process_noise_v2_ = v2;
}

void Target::set_hero_ekf_params(
  double r_yaw_pitch, double single_plate_omega_thresh, bool fix_single_plate_radius)
{
  if (r_yaw_pitch > 0 && std::isfinite(r_yaw_pitch)) r_yaw_pitch_ = r_yaw_pitch;
  if (single_plate_omega_thresh >= 0 && std::isfinite(single_plate_omega_thresh)) {
    single_plate_omega_thresh_ = single_plate_omega_thresh;
  }
  fix_single_plate_radius_ = fix_single_plate_radius;
}

// 计算出装甲板中心的坐标（考虑长短轴）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto armor_x = x[0] - r * std::cos(angle);
  auto armor_y = x[2] - r * std::sin(angle);
  auto armor_z = (use_l_h) ? x[4] + x[10] : x[4];

  return {armor_x, armor_y, armor_z};
}

Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto dx_da = r * std::sin(angle);
  auto dy_da = -r * std::cos(angle);

  auto dx_dr = -std::cos(angle);
  auto dy_dr = -std::sin(angle);
  auto dx_dl = (use_l_h) ? -std::cos(angle) : 0.0;
  auto dy_dl = (use_l_h) ? -std::sin(angle) : 0.0;

  auto dz_dh = (use_l_h) ? 1.0 : 0.0;

  // clang-format off
  Eigen::MatrixXd H_armor_xyza{
    {1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,     0},
    {0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,     0},
    {0, 0, 0, 0, 1, 0,     0, 0,     0,     0, dz_dh},
    {0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0}
  };
  // clang-format on

  Eigen::VectorXd armor_xyz = h_armor_xyz(x, id);
  Eigen::MatrixXd H_armor_ypd = tools::xyz2ypd_jacobian(armor_xyz);
  // clang-format off
  Eigen::MatrixXd H_armor_ypda{
    {H_armor_ypd(0, 0), H_armor_ypd(0, 1), H_armor_ypd(0, 2), 0},
    {H_armor_ypd(1, 0), H_armor_ypd(1, 1), H_armor_ypd(1, 2), 0},
    {H_armor_ypd(2, 0), H_armor_ypd(2, 1), H_armor_ypd(2, 2), 0},
    {                0,                 0,                 0, 1}
  };
  // clang-format on

  return H_armor_ypda * H_armor_xyza;
}

bool Target::checkinit() { return isinit; }

}  // namespace auto_aim
