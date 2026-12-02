#include "mt_detector.hpp"

#include <yaml-cpp/yaml.h>

namespace auto_aim
{
namespace multithread
{

MultiThreadDetector::MultiThreadDetector(const std::string & config_path, bool debug)
: yolo_(config_path, debug)
{
  auto yaml = YAML::LoadFile(config_path);
  device_ = yaml["device"] ? yaml["device"].as<std::string>() : "NPU";
  tools::logger()->info("[MultiThreadDetector] initialized on Zhouyi NPU!");
}

void MultiThreadDetector::push(cv::Mat img, std::chrono::steady_clock::time_point t)
{
  cv::Mat cloned = img.clone();
  auto fut = std::async(std::launch::async, [this, cloned]() {
    return yolo_.detect(cloned);
  }).share();
  queue_.push({std::move(cloned), t, std::move(fut)});
}

std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> MultiThreadDetector::pop()
{
  auto [img, t, fut] = queue_.pop();
  auto armors = fut.get();
  return {std::move(armors), t};
}

std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point>
MultiThreadDetector::debug_pop()
{
  auto [img, t, fut] = queue_.pop();
  auto armors = fut.get();
  return {img, std::move(armors), t};
}

}  // namespace multithread

}  // namespace auto_aim
