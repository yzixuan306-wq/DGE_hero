#include "ballistics.hpp"

#include <array>
#include <algorithm>
#include <cmath>

namespace tools
{
namespace
{
using State = std::array<double, 4>;  // horizontal position, height, horizontal/vertical speed
State derivative(const State & s, const BallisticConfig & c)
{
  const double v = std::hypot(s[2], s[3]);
  return {s[2], s[3], -c.drag * v * s[2], -c.gravity - c.drag * v * s[3]};
}
State add(const State & a, const State & b, double scale)
{
  return {a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2],
          a[3] + scale * b[3]};
}
struct Crossing
{
  bool valid = false;
  double height = 0;
  double time = 0;
};
Crossing integrate(double speed, double pitch, double distance, const BallisticConfig & c)
{
  const double cos_p = std::cos(pitch);
  const double sin_p = std::sin(pitch);
  const double x0 = c.muzzle_length * cos_p;
  const double z0 = c.muzzle_length * sin_p + c.muzzle_offset_z;
  if (x0 >= distance) {
    return {true, z0, 0.0};
  }
  State s{x0, z0, speed * cos_p, speed * sin_p};
  const int steps = static_cast<int>(std::ceil(c.max_time / c.step));
  for (int i = 0; i < steps; ++i) {
    const double elapsed = i * c.step;
    const double dt = std::min(c.step, c.max_time - elapsed);
    auto k1 = derivative(s, c);
    auto k2 = derivative(add(s, k1, dt / 2), c);
    auto k3 = derivative(add(s, k2, dt / 2), c);
    auto k4 = derivative(add(s, k3, dt), c);
    State next{};
    for (int j = 0; j < 4; ++j)
      next[j] = s[j] + dt * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) / 6;
    if (!std::isfinite(next[0]) || !std::isfinite(next[1]) || next[2] <= 0) return {};
    if (next[0] >= distance) {
      const double fraction = (distance - s[0]) / (next[0] - s[0]);
      return {true, s[1] + fraction * (next[1] - s[1]), elapsed + fraction * dt};
    }
    s = next;
  }
  return {};
}

double vacuum_low_pitch_guess(double speed, double distance, double height, const BallisticConfig & c)
{
  const double d_eff = std::max(0.05, distance - c.muzzle_length);
  const double h_eff = height - c.muzzle_offset_z;
  const double a = c.gravity * d_eff * d_eff / (2.0 * speed * speed);
  const double disc = d_eff * d_eff - 4.0 * a * (h_eff + a);
  if (disc >= 0.0 && a > 1e-12) {
    const double tan_p = (d_eff - std::sqrt(disc)) / (2.0 * a);
    return std::clamp(std::atan(tan_p), c.min_pitch, c.max_pitch);
  }
  return std::clamp(std::atan2(h_eff, d_eff), c.min_pitch, c.max_pitch);
}
}  // namespace

bool valid_ballistic_config(const BallisticConfig & c)
{
  return std::isfinite(c.gravity) && c.gravity > 0 && c.gravity <= 30 &&
         std::isfinite(c.drag) && c.drag >= 0 && c.drag <= 1 &&
         std::isfinite(c.min_pitch) && std::isfinite(c.max_pitch) &&
         c.min_pitch > -1.5 && c.max_pitch < 1.5 && c.min_pitch < c.max_pitch &&
         std::isfinite(c.max_time) && c.max_time > 0 && c.max_time <= 10 &&
         std::isfinite(c.step) && c.step >= 0.0005 && c.step <= 0.02 &&
         std::isfinite(c.muzzle_length) && c.muzzle_length >= 0 && c.muzzle_length <= 2.0 &&
         std::isfinite(c.muzzle_offset_z) && std::abs(c.muzzle_offset_z) <= 1.0;
}

BallisticSolution solve_ballistic(
  double speed, double distance, double height, const BallisticConfig & c, double pitch_hint)
{
  if (!valid_ballistic_config(c) || !std::isfinite(speed) || speed <= 0 || speed > 100 ||
      !std::isfinite(distance) || distance <= 0.001 || !std::isfinite(height)) return {};

  // Fast path: warm-started secant solver on the ascending (low-arc) branch.
  double p0 = (std::isfinite(pitch_hint) && pitch_hint >= c.min_pitch && pitch_hint <= c.max_pitch)
    ? pitch_hint
    : vacuum_low_pitch_guess(speed, distance, height, c);
  Crossing c0 = integrate(speed, p0, distance, c);
  if (c0.valid) {
    constexpr double delta_p = 1e-3;
    double p_probe = (p0 + delta_p <= c.max_pitch) ? (p0 + delta_p) : (p0 - delta_p);
    Crossing c_probe = integrate(speed, p_probe, distance, c);
    if (c_probe.valid) {
      double slope = (c_probe.height - c0.height) / (p_probe - p0);
      if (std::abs(c0.height - height) < 1e-5 && slope > 0) {
        return {true, p0, c0.time};
      }
      if (slope > 1e-3) {
        double prev_p = p0;
        double prev_err = c0.height - height;
        double curr_p = std::clamp(p0 - prev_err / slope, c.min_pitch, c.max_pitch);
        for (int iter = 0; iter < 12; ++iter) {
          Crossing cc = integrate(speed, curr_p, distance, c);
          if (!cc.valid) break;
          const double curr_err = cc.height - height;
          if (std::abs(curr_err) < 1e-5) {
            // Confirm ascending (low-arc) branch before accepting.
            double p_check = std::min(c.max_pitch, curr_p + 1e-3);
            if (p_check <= curr_p) p_check = std::max(c.min_pitch, curr_p - 1e-3);
            Crossing c_chk = integrate(speed, p_check, distance, c);
            if (c_chk.valid && ((c_chk.height - cc.height) / (p_check - curr_p)) > 0) {
              return {true, curr_p, cc.time};
            }
            break;
          }
          const double denom = curr_err - prev_err;
          if (std::abs(denom) < 1e-12) break;
          const double secant_slope = denom / (curr_p - prev_p);
          if (secant_slope <= 0) break;  // Crossed apex; fall back to bracket scan.
          double next_p = curr_p - curr_err / secant_slope;
          if (next_p < c.min_pitch || next_p > c.max_pitch) break;
          prev_p = curr_p;
          prev_err = curr_err;
          curr_p = next_p;
        }
      }
    }
  }

  // Fallback: guaranteed bounded scan + bisection for the first ascending (low-arc) root.
  double previous_pitch = c.min_pitch;
  Crossing previous = integrate(speed, previous_pitch, distance, c);
  if (previous.valid && std::abs(previous.height - height) < 1e-5)
    return {true, previous_pitch, previous.time};
  constexpr int samples = 48;
  for (int i = 1; i <= samples; ++i) {
    double pitch = c.min_pitch + (c.max_pitch - c.min_pitch) * i / samples;
    Crossing current = integrate(speed, pitch, distance, c);
    if (previous.valid && current.valid && previous.height <= height && current.height >= height) {
      double low = previous_pitch, high = pitch;
      for (int n = 0; n < 28; ++n) {
        const double mid = (low + high) / 2;
        Crossing crossing = integrate(speed, mid, distance, c);
        if (!crossing.valid) return {};
        if (std::abs(crossing.height - height) < 1e-5) return {true, mid, crossing.time};
        if (crossing.height < height) low = mid;
        else high = mid;
      }
      const double mid = (low + high) / 2;
      Crossing crossing = integrate(speed, mid, distance, c);
      if (crossing.valid && std::abs(crossing.height - height) < 1e-4)
        return {true, mid, crossing.time};
      return {};
    }
    previous_pitch = pitch;
    previous = current;
  }
  return {};
}
}  // namespace tools
