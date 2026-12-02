#include "talos_client.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <opencv2/imgproc.hpp>

namespace simulation {
namespace {
template<class T> T read(const uint8_t * p) { T result; std::memcpy(&result, p, sizeof(T)); return result; }
uint8_t load8(const uint8_t * p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
uint64_t load64(const uint8_t * p) { return __atomic_load_n(reinterpret_cast<const uint64_t *>(p), __ATOMIC_ACQUIRE); }
template<class T> std::optional<T> consume(uint8_t * p) {
  auto expected = load8(p);
  while (expected & 0x80) {
    const uint8_t index = expected & 3, previous = p[2];
    if (index > 2 || previous > 2) throw std::runtime_error("Corrupt Talos triple buffer");
    if (__atomic_compare_exchange_n(p, &expected, previous, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      p[2] = index;
      return read<T>(p + 64 + index * sizeof(T));
    }
  }
  return {};
}
Eigen::Quaterniond quaternion(const wire::Pose & p) {
  Eigen::Quaterniond q(p.quaternion[0], p.quaternion[1], p.quaternion[2], p.quaternion[3]);
  if (!q.coeffs().allFinite() || std::abs(q.norm() - 1) > 0.01)
    throw std::runtime_error("Invalid Talos quaternion");
  return q.normalized();
}
Eigen::Vector3d position(const wire::Pose & p) {
  Eigen::Vector3d v(p.position[0], p.position[1], p.position[2]);
  if (!v.allFinite()) throw std::runtime_error("Invalid Talos position");
  return v;
}
bool fresh(uint64_t t, uint64_t now, double timeout) {
  return t && now >= t && (now - t) * 1e-9 <= timeout;
}
}
wire::Command wire::encode(const io::Command & c, double distance, uint64_t timestamp) {
  wire::Command out{};
  out.timestamp_ns = timestamp;
  out.distance_m = -1;
  if (!c.control) return out;
  if (!std::isfinite(c.yaw) || !std::isfinite(c.pitch) || !std::isfinite(distance) || distance <= 0)
    throw std::invalid_argument("Invalid simulation command");
  constexpr double degrees = 180.0 / 3.14159265358979323846;
  out.yaw_deg = std::remainder(c.yaw, 2 * 3.14159265358979323846) * degrees;
  // Talos receiver converts the down-positive horizontal-zero angle into its muzzle +Y axis.
  // It applies -pitch-90 internally; do not apply that mount-axis offset a second time here.
  out.pitch_deg = c.pitch * degrees;
  out.distance_m = distance;
  out.fire = c.shoot;
  if (!std::isfinite(out.yaw_deg) || !std::isfinite(out.pitch_deg) || !std::isfinite(out.distance_m))
    throw std::invalid_argument("Simulation command exceeds wire range");
  return out;
}
TalosClient::TalosClient(std::string prefix, double timeout) : prefix_(std::move(prefix)), timeout_(timeout) {
  if (!std::isfinite(timeout) || timeout <= 0 || timeout > 1)
    throw std::invalid_argument("Invalid Talos timeout");
}
TalosClient::~TalosClient() {
  try { clear(); } catch (...) { /* Preserve an in-flight protocol exception. */ }
  disconnect();
}
uint64_t TalosClient::now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}
void TalosClient::disconnect() {
  if (meta_) munmap(meta_, wire::meta_bytes);
  if (pool_) munmap(pool_, wire::pool_bytes);
  if (meta_fd_ >= 0) close(meta_fd_);
  if (pool_fd_ >= 0) close(pool_fd_);
  meta_ = pool_ = nullptr;
  meta_fd_ = pool_fd_ = -1;
  last_timestamp_ = 0;
}
bool TalosClient::valid() const {
  if (!meta_ || !pool_) return false;
  struct stat a{}, b{};
  if (stat((prefix_ + "_meta").c_str(), &a) || stat((prefix_ + "_image_pool").c_str(), &b) ||
      a.st_size != wire::meta_bytes || b.st_size != wire::pool_bytes ||
      uint64_t(a.st_ino) != meta_inode_ || uint64_t(b.st_ino) != pool_inode_) return false;
  return read<uint32_t>(meta_) == wire::magic && read<uint32_t>(meta_ + 4) == wire::version &&
    load64(meta_ + 8) == created_ && fresh(load64(meta_ + 16), now_ns(), timeout_);
}
bool TalosClient::connect() {
  disconnect();
  meta_fd_ = open((prefix_ + "_meta").c_str(), O_RDWR | O_CLOEXEC);
  pool_fd_ = open((prefix_ + "_image_pool").c_str(), O_RDONLY | O_CLOEXEC);
  struct stat a{}, b{};
  if (meta_fd_ < 0 || pool_fd_ < 0) { status_ = "waiting for simulator"; disconnect(); return false; }
  if (flock(meta_fd_, LOCK_EX | LOCK_NB)) {
    status_ = "another hero_sim owns this Talos connection"; disconnect(); return false;
  }
  if (fstat(meta_fd_, &a) || fstat(pool_fd_, &b) || a.st_size != wire::meta_bytes || b.st_size != wire::pool_bytes) {
    status_ = "unsupported Talos region size"; disconnect(); return false;
  }
  auto m = mmap(nullptr, wire::meta_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, meta_fd_, 0);
  auto p = mmap(nullptr, wire::pool_bytes, PROT_READ, MAP_SHARED, pool_fd_, 0);
  if (m == MAP_FAILED || p == MAP_FAILED) {
    if (m != MAP_FAILED) munmap(m, wire::meta_bytes);
    if (p != MAP_FAILED) munmap(p, wire::pool_bytes);
    status_ = "Talos mmap failed"; disconnect(); return false;
  }
  meta_ = static_cast<uint8_t *>(m); pool_ = static_cast<uint8_t *>(p);
  meta_inode_ = a.st_ino; pool_inode_ = b.st_ino;
  created_ = load64(meta_ + 8);
  if (!valid() || read<uint32_t>(meta_ + 24) != 1440 || read<uint32_t>(meta_ + 28) != 1080) {
    status_ = "unsupported ABI or stale Talos publisher"; disconnect(); return false;
  }
  if (read<uint32_t>(meta_ + 32) != 0x4F505431) {
    status_ = "Daedalus needs OPT1 optical geometry update (see docs/hero/SIMULATION.md)";
    disconnect(); return false;
  }
  // Drop pending control from a previous process before accepting frames.
  clear(); status_ = "connected"; return true;
}
bool TalosClient::following() const {
  return valid() && fresh(load64(meta_ + wire::runtime), now_ns(), timeout_) &&
    load8(meta_ + wire::runtime + 8) == 1;
}
std::optional<Frame> TalosClient::poll() {
  if (!valid() && !connect()) return {};
  const auto image = consume<wire::Image>(meta_ + wire::image);
  if (!image) return {};
  Frame frame;
  std::array<std::optional<wire::Pose>, 4> poses;
  // Copy pixels while pose NEW flags still hold the publisher's synchronized-frame gate.
  if (image->width == 1440 && image->height == 1080 && image->buffer_id < 3 && image->format <= 1) {
    cv::Mat pixels(1080, 1440, CV_8UC3, pool_ + image->buffer_id * wire::image_bytes);
    if (image->format == 0) cv::cvtColor(pixels, frame.bgr, cv::COLOR_RGB2BGR);
    else frame.bgr = pixels.clone();
  }
  // Always drain all four channels, including invalid images, or publication stalls.
  for (size_t i = 0; i < 4; ++i) poses[i] = consume<wire::Pose>(meta_ + wire::poses + i * 256);
  if (frame.bgr.empty()) { clear(); status_ = "invalid Talos image"; return {}; }
  for (const auto & pose : poses)
    if (!pose || pose->seq != image->seq || pose->timestamp_ns != image->timestamp_ns) {
      clear(); status_ = "unsynchronized Talos image/pose bundle"; return {};
    }
  const auto now = now_ns();
  if (!fresh(image->timestamp_ns, now, timeout_) || image->timestamp_ns <= last_timestamp_) {
    clear(); status_ = "stale or reordered Talos frame"; return {};
  }
  last_timestamp_ = image->timestamp_ns;
  const auto c = read<wire::Camera>(meta_ + wire::camera);
  if (c.width != image->width || c.height != image->height || c.fx <= 0 || c.fy <= 0)
    throw std::runtime_error("Invalid Talos camera intrinsics");
  frame.K << c.fx, 0, c.cx, 0, c.fy, c.cy, 0, 0, 1;
  for (int i = 0; i < 5; ++i) frame.D(i) = c.distortion[i];
  frame.gun_to_world = quaternion(*poses[0]);
  frame.camera_to_gun = quaternion(*poses[3]).toRotationMatrix();
  frame.camera_relative_muzzle = position(*poses[3]) - position(*poses[2]);
  frame.muzzle_world = position(*poses[1]) + frame.gun_to_world * position(*poses[2]);
  frame.seq = image->seq; frame.timestamp_ns = image->timestamp_ns; frame.generation = created_;
  frame.capture_time = std::chrono::steady_clock::now() - std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>((now - frame.timestamp_ns) * 1e-9));
  status_ = "connected";
  return frame;
}
bool TalosClient::send(const io::Command & c, double distance) {
  if (!valid()) return false;
  auto out = wire::encode(c, distance, now_ns());
  if (!following()) out = wire::encode({false, false, 0, 0}, 0, out.timestamp_ns);
  auto p = meta_ + wire::command;
  // Preserve an unread single-shot pulse. A clear always cancels it.
  const auto pending = load8(p);
  if (out.distance_m > 0 && (pending & 0x80) && (pending & 3) < 3) {
    const auto old = read<wire::Command>(p + 64 + (pending & 3) * sizeof(out));
    if (old.fire && fresh(old.timestamp_ns, out.timestamp_ns, 0.1)) return false;
  }
  const auto index = p[1];
  if (index > 2 || (load8(p) & 3) > 2) throw std::runtime_error("Corrupt Talos command buffer");
  std::memcpy(p + 64 + index * sizeof(out), &out, sizeof(out));
  p[1] = __atomic_exchange_n(p, uint8_t(index | 0x80), __ATOMIC_ACQ_REL) & 3;
  return !c.control || out.distance_m > 0;
}
void TalosClient::clear() { if (valid()) send({false, false, 0, 0}, 0); }
} // namespace simulation
