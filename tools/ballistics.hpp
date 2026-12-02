#ifndef TOOLS__BALLISTICS_HPP
#define TOOLS__BALLISTICS_HPP

#include <limits>

namespace tools
{
// SI units; pitch is positive upwards. drag = rho * Cd * area / (2 * mass), in 1/m.
struct BallisticConfig
{
  double gravity = 9.7833;
  double drag = 0.0;  // Must be calibrated; zero provides a vacuum baseline.
  double min_pitch = -0.35;
  double max_pitch = 0.70;
  double max_time = 3.0;
  double step = 0.002;
  double muzzle_length = 0.0;    // m, forward barrel length from gimbal pivot
  double muzzle_offset_z = 0.0;  // m, vertical muzzle offset from gimbal pivot (upwards positive)
};

struct BallisticSolution
{
  bool valid = false;
  double pitch = 0;
  double time = 0;
};

// Bounded RK4 integration of quadratic drag in both axes; selects the first (low) arc.
// Optional pitch_hint warm-starts secant search for faster convergence.
BallisticSolution solve_ballistic(
  double speed, double distance, double height, const BallisticConfig & config,
  double pitch_hint = std::numeric_limits<double>::quiet_NaN());
bool valid_ballistic_config(const BallisticConfig & config);
}  // namespace tools
#endif
