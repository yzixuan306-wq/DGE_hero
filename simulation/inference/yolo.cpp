#include "tasks/auto_aim/yolo.hpp"
#include "simulation/inference/yolo11.hpp"
#include "simulation/inference/yolov5.hpp"
#include "simulation/inference/yolov8.hpp"
#include "tools/logger.hpp"
#include <yaml-cpp/yaml.h>
namespace auto_aim {
YOLO::YOLO(const std::string & path, bool debug) {
  const auto yolo_name = YAML::LoadFile(path)["yolo_name"].as<std::string>();
  if (yolo_name == "yolov5") {
    yolo_ = std::make_unique<SimYOLOv5>(path, debug);
  } else if (yolo_name == "yolo11" || yolo_name == "yolov11") {
    yolo_ = std::make_unique<YOLO11>(path, debug);
  } else if (yolo_name == "yolov8") {
    yolo_ = std::make_unique<YOLOV8>(path, debug);
  } else {
    throw std::invalid_argument(
      "Simulation OpenVINO backend requires yolo_name: yolov5, yolo11 or yolov8");
  }
  tools::logger()->info("[Hero][Sim] OpenVINO model={}", yolo_name);
}
std::list<Armor> YOLO::detect(const cv::Mat & image, int count) { return yolo_->detect(image, count); }
std::list<Armor> YOLO::postprocess(double scale, cv::Mat & output, const cv::Mat & image, int count) {
  return yolo_->postprocess(scale, output, image, count);
}
}
