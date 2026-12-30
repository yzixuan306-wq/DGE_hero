#pragma once

#include <memory>
#include <openvino/openvino.hpp>

#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{
// The simulation IR exports decoded rows. The CIX backend has separate raw heads.
class SimYOLOv5 final : public YOLOBase
{
public:
  SimYOLOv5(const std::string & config_path, bool debug);
  std::list<Armor> detect(const cv::Mat & image, int frame_count) override;
  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & image, int frame_count) override;

private:
  bool debug_;
  float score_threshold_;
  cv::Rect roi_;
  std::unique_ptr<Detector> refiner_;
  ov::Core core_;
  ov::CompiledModel model_;
  ov::InferRequest request_;
};
}  // namespace auto_aim
