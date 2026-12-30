#ifndef IO__CAMERA_HPP
#define IO__CAMERA_HPP

#include <chrono>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

namespace io
{
class CameraBase
{
public:
  virtual ~CameraBase() = default;
  virtual void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) = 0;
  virtual bool read(
    cv::Mat & img, std::chrono::steady_clock::time_point & timestamp,
    std::chrono::milliseconds timeout)
  {
    (void)timeout;
    img.release();
    timestamp = {};
    read(img, timestamp);
    return !img.empty();
  }
  virtual void stop() {}
};

class Camera
{
public:
  Camera(const std::string & config_path);
  explicit Camera(std::unique_ptr<CameraBase> camera);
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);
  bool read(
    cv::Mat & img, std::chrono::steady_clock::time_point & timestamp,
    std::chrono::milliseconds timeout);
  void stop();

private:
  std::unique_ptr<CameraBase> camera_;
};

}  // namespace io

#endif  // IO__CAMERA_HPP