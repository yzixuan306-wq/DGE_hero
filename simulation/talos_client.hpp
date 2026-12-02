#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include "io/command.hpp"

namespace simulation {
// ABI of the local Daedalus crates/talos-ipc v2 (Linux, little endian).
namespace wire {
constexpr uint32_t magic = 0x54414C05, version = 2;
constexpr size_t image_bytes = 1440 * 1080 * 3, pool_bytes = image_bytes * 3;
struct alignas(32) Image {
  uint64_t seq, timestamp_ns;
  uint32_t width, height;
  uint8_t buffer_id, format, pad[6];
};
struct alignas(64) Pose {
  uint64_t seq;
  float position[3], quaternion[4]; // quaternion w,x,y,z
  uint64_t timestamp_ns;
  uint8_t pad[16];
};
struct alignas(32) Command {
  uint64_t timestamp_ns;
  float yaw_deg, pitch_deg, distance_m;
  uint8_t fire, pad[11];
};
struct alignas(64) Camera {
  uint64_t timestamp_ns;
  double fx, fy, cx, cy, distortion[5];
  uint32_t width, height;
  uint8_t pad[24];
};
static_assert(sizeof(Image) == 32 && sizeof(Pose) == 64 && sizeof(Command) == 32);
static_assert(offsetof(Pose, timestamp_ns) == 40 && sizeof(Camera) == 128);
constexpr size_t meta_bytes = 3712, image = 64, poses = 256, command = 1536;
constexpr size_t camera = 1728, runtime = 3648;
Command encode(const io::Command & command, double distance, uint64_t timestamp);
}
struct Frame {
  uint64_t seq = 0, timestamp_ns = 0, generation = 0;
  cv::Mat bgr;
  Eigen::Quaterniond gun_to_world;
  Eigen::Matrix3d K, camera_to_gun;
  Eigen::Matrix<double, 1, 5> D;
  Eigen::Vector3d camera_relative_muzzle, muzzle_world;
  std::chrono::steady_clock::time_point capture_time;
};
class TalosClient {
public:
  explicit TalosClient(std::string prefix = "/tmp/talos_ipc", double timeout = 0.2);
  ~TalosClient();
  TalosClient(const TalosClient &) = delete;
  TalosClient & operator=(const TalosClient &) = delete;
  std::optional<Frame> poll();
  bool following() const;
  bool send(const io::Command & command, double distance);
  void clear();
  const std::string & status() const { return status_; }
  static uint64_t now_ns();
private:
  bool connect();
  bool valid() const;
  void disconnect();
  std::string prefix_, status_ = "waiting for simulator";
  double timeout_;
  int meta_fd_ = -1, pool_fd_ = -1;
  uint8_t * meta_ = nullptr, * pool_ = nullptr;
  uint64_t created_ = 0, last_timestamp_ = 0;
  uint64_t meta_inode_ = 0, pool_inode_ = 0;
};
} // namespace simulation
