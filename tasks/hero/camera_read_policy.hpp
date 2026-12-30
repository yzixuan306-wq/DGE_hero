#ifndef TASKS__HERO__CAMERA_READ_POLICY_HPP
#define TASKS__HERO__CAMERA_READ_POLICY_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>

namespace hero
{

enum class EmptyReadAction
{
  kExit,
  kWait,
  kInvalidate,
};

inline constexpr std::chrono::milliseconds kCameraReadPollTimeout{50};

// Decide how Hero's real-camera vision loop handles an empty or timed-out read:
// - Exit (stop_all / SIGINT) always takes highest priority.
// - Before any valid frame arrives (or with an invalid timestamp/age), invalidate immediately.
// - While the last valid frame's age is within [0, max_frame_age_sec], keep waiting without
//   replaying the old frame, refreshing its timestamp, or resetting the tracker.
// - Once age exceeds max_frame_age_sec, invalidate promptly without extending frame validity.
inline EmptyReadAction classify_empty_camera_read(
  bool stop_requested,
  const std::optional<std::chrono::steady_clock::time_point> & last_valid_frame_time,
  std::chrono::steady_clock::time_point now,
  double max_frame_age_sec)
{
  if (stop_requested) {
    return EmptyReadAction::kExit;
  }
  if (!last_valid_frame_time.has_value() ||
      *last_valid_frame_time == std::chrono::steady_clock::time_point{} ||
      !std::isfinite(max_frame_age_sec) || max_frame_age_sec < 0.0) {
    return EmptyReadAction::kInvalidate;
  }
  const double age_sec =
    std::chrono::duration<double>(now - *last_valid_frame_time).count();
  if (age_sec >= 0.0 && age_sec <= max_frame_age_sec) {
    return EmptyReadAction::kWait;
  }
  return EmptyReadAction::kInvalidate;
}

// Compute the bounded read timeout for the next camera.read() call.
// Always stays within [1ms, max_poll_timeout] to avoid busy-wait while keeping exit responsive.
// When a valid frame has less than max_poll_timeout of remaining validity, wake just past
// max_frame_age_sec so sustained stream loss invalidates promptly without extending validity.
inline std::chrono::milliseconds next_camera_read_timeout(
  const std::optional<std::chrono::steady_clock::time_point> & last_valid_frame_time,
  std::chrono::steady_clock::time_point now,
  double max_frame_age_sec,
  std::chrono::milliseconds max_poll_timeout = kCameraReadPollTimeout)
{
  if (max_poll_timeout <= std::chrono::milliseconds{1}) {
    return std::chrono::milliseconds{1};
  }
  if (!last_valid_frame_time.has_value() ||
      *last_valid_frame_time == std::chrono::steady_clock::time_point{} ||
      !std::isfinite(max_frame_age_sec) || max_frame_age_sec < 0.0) {
    return max_poll_timeout;
  }
  const double age_sec =
    std::chrono::duration<double>(now - *last_valid_frame_time).count();
  if (age_sec < 0.0 || age_sec > max_frame_age_sec) {
    return max_poll_timeout;
  }
  const double remaining_ms = (max_frame_age_sec - age_sec) * 1000.0;
  const double max_ms = static_cast<double>(max_poll_timeout.count());
  if (remaining_ms + 1.0 >= max_ms) {
    return max_poll_timeout;
  }
  const auto wake_ms = static_cast<int64_t>(std::floor(remaining_ms)) + 1;
  return std::chrono::milliseconds(
    std::clamp<int64_t>(wake_ms, 1, max_poll_timeout.count()));
}

}  // namespace hero

#endif  // TASKS__HERO__CAMERA_READ_POLICY_HPP
