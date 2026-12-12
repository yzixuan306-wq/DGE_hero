#ifndef IO__CBOARD_HPP
#define IO__CBOARD_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <deque>   // Added for queue implementation
#include <mutex>   // Added for thread safety

#include "io/command.hpp"
#include "io/cboard_state.hpp"
#include "io/socketserial.hpp" 
#include "tools/logger.hpp"

namespace io
{
//没有双射单位
// enum ShootMode
// {
//   left_shoot,
//   right_shoot,
//   both_shoot
// };
// const std::vector<std::string> SHOOT_MODES = {"left_shoot", "right_shoot", "both_shoot"};

#pragma pack(push, 1)
struct IMUDataFrame {
    uint8_t header;
    int16_t w;
    int16_t x;
    int16_t y;
    int16_t z;
    uint8_t tail;
    // int16_t w;
};

struct StatusDataFrame {
    uint8_t header;
    int16_t bullet_speed;
    int16_t mode;
    int16_t ShootMode;
    int16_t ft_angle;
};

struct ControlDataFrame {
    uint8_t header;
    uint8_t control;//控制
    uint8_t shoot;//射击
    int16_t yaw;
    int16_t pitch;
    uint8_t tail;
    // int16_t yaw_vel;        // x1000 (单位 rad/s)
    // int16_t pitch_vel;
    // int16_t horizon_distance;//无人机水平距离
};

// Optional extended Hero protocol (CRC8-protected, backwards compatible when disabled).
struct ExtendedStatusDataFrame {
    uint8_t header;         // 0xBC
    int16_t bullet_speed;   // x100 m/s
    uint8_t mode;           // Mode enum
    uint8_t shooter_ready;  // 0/1
    uint16_t shot_count;    // Hardware confirmed shot counter
    int16_t vx_self;        // x1000 m/s (world frame)
    int16_t vy_self;        // x1000 m/s (world frame)
    int16_t ft_angle;       // x10000 rad
    uint8_t reserved;
    uint8_t crc8;           // tools::get_crc8 over bytes [0..13]
    uint8_t tail;           // 0xEE
};

struct ExtendedControlDataFrame {
    uint8_t header;      // 0xCD
    uint8_t control;     // 0/1
    uint8_t shoot;       // 0/1
    uint8_t shoot_seq;   // Increments on each shoot==1 pulse
    int16_t yaw;         // x10000 rad
    int16_t pitch;       // x10000 rad
    int16_t yaw_vel;     // x1000 rad/s
    int16_t pitch_vel;   // x1000 rad/s
    uint8_t crc8;        // tools::get_crc8 over bytes [0..11]
    uint8_t tail;        // 0xEE
};
#pragma pack(pop)

class CBoard
{
public:
  double bullet_speed;
  Mode mode;
  // ShootMode shoot_mode;
  double ft_angle;

  CBoard(const std::string & config_path);

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

  void send(Command command, bool replace_pending = false) const;
  CBoardState state() const;

private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  
  std::deque<IMUData> queue_;
  mutable std::mutex queue_mutex_;
  const size_t queue_capacity_ = 5000;

  mutable std::mutex state_mutex_;
  CBoardState state_;
  Eigen::Matrix3d R_gimbal2imubody_ = Eigen::Matrix3d::Identity();
  mutable SerialPortMultithread serial_;
  IMUData data_ahead_;
  IMUData data_behind_;
  bool use_extended_protocol_ = false;
  mutable std::atomic<uint8_t> shoot_seq_{0};
  bool has_prev_imu_ = false;
  double prev_imu_yaw_ = 0.0;
  double prev_imu_pitch_ = 0.0;
  std::chrono::steady_clock::time_point prev_imu_time_{};

  void callback(const std::vector<uint8_t> & frame);

  std::string read_yaml(const std::string & config_path);
  int read_baudrate(const std::string & config_path);
  bool read_extended_protocol(const std::string & config_path);
  Eigen::Matrix3d read_gimbal_to_imubody(const std::string & config_path);
};

}  // namespace io

#endif  // IO__CBOARD_HPP
