#include "tasks/auto_aim/yolo.hpp"
#include "simulation/inference/yolov8.hpp"
#include <yaml-cpp/yaml.h>
namespace auto_aim {
YOLO::YOLO(const std::string & path, bool debug) {
  if (YAML::LoadFile(path)["yolo_name"].as<std::string>() != "yolov8")
    throw std::invalid_argument("Simulation OpenVINO backend requires yolo_name: yolov8");
  yolo_ = std::make_unique<YOLOV8>(path, debug);
}
std::list<Armor> YOLO::detect(const cv::Mat & image, int count) { return yolo_->detect(image, count); }
std::list<Armor> YOLO::postprocess(double scale, cv::Mat & output, const cv::Mat & image, int count) {
  return yolo_->postprocess(scale, output, image, count);
}
}
