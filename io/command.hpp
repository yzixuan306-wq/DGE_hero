#ifndef IO__COMMAND_HPP
#define IO__COMMAND_HPP

namespace io
{
struct Command
{
  bool control;
  bool shoot;
  double yaw;
  double pitch;
  double horizon_distance = 0;  //无人机专有
  double yaw_vel = 0;           // rad/s, 云台前馈角速度
  double pitch_vel = 0;         // rad/s, 云台前馈角速度
};

}  // namespace io

#endif  // IO__COMMAND_HPP