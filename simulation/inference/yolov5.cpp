#include "yolov5.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "tools/img_tools.hpp"

namespace auto_aim
{
namespace
{
constexpr int kSize = 640;
constexpr int kColumns = 22;
constexpr float kNmsIoU = 0.30f;
}  // namespace

SimYOLOv5::SimYOLOv5(const std::string & config_path, bool debug) : debug_(debug)
{
  const auto config = YAML::LoadFile(config_path);
  score_threshold_ = config["score_threshold"] ? config["score_threshold"].as<float>() : 0.70f;
  if (!(score_threshold_ > 0 && score_threshold_ < 1))
    throw std::invalid_argument("YOLOv5 score_threshold must be in (0, 1)");
  if (config["use_roi"].as<bool>(false)) {
    const auto roi = config["roi"];
    roi_ = {roi["x"].as<int>(), roi["y"].as<int>(), roi["width"].as<int>(), roi["height"].as<int>()};
    if (roi_.x < 0 || roi_.y < 0 || roi_.width <= 0 || roi_.height <= 0)
      throw std::invalid_argument("Invalid YOLOv5 ROI");
  }
  if (config["use_traditional"].as<bool>(false))
    refiner_ = std::make_unique<Detector>(config_path, false);

  auto ir = core_.read_model(config["yolov5_model_path"].as<std::string>());
  if (ir->inputs().size() != 1 || ir->input().get_shape() != ov::Shape{1, 3, kSize, kSize} ||
      ir->outputs().size() != 1 || ir->output().get_shape() != ov::Shape{1, 25200, kColumns} ||
      ir->output().get_element_type() != ov::element::f32)
    throw std::invalid_argument("Expected YOLOv5 IR [1,3,640,640] -> FP32 [1,25200,22]");

  ov::preprocess::PrePostProcessor ppp(ir);
  auto & input = ppp.input();
  input.tensor().set_element_type(ov::element::u8).set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);
  input.model().set_layout("NCHW");
  input.preprocess().convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB).scale(255.0f);
  model_ = core_.compile_model(
    ppp.build(), config["device"].as<std::string>(),
    ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
  request_ = model_.create_infer_request();
}

std::list<Armor> SimYOLOv5::detect(const cv::Mat & image, int frame_count)
{
  if (image.empty()) return {};
  if (roi_.x > image.cols - roi_.width || roi_.y > image.rows - roi_.height)
    throw std::invalid_argument("YOLOv5 ROI outside input image");
  const auto view = roi_.empty() ? image : image(roi_);
  const double scale = static_cast<double>(kSize) / std::max(view.cols, view.rows);
  const cv::Size size(std::max(1, cvRound(view.cols * scale)), std::max(1, cvRound(view.rows * scale)));
  auto tensor = request_.get_input_tensor();
  cv::Mat input(kSize, kSize, CV_8UC3, tensor.data<uint8_t>());
  input.setTo(cv::Scalar::all(0));
  cv::resize(view, input(cv::Rect(cv::Point(), size)), size);
  request_.infer();

  auto result = request_.get_output_tensor();
  cv::Mat rows(static_cast<int>(result.get_shape()[1]), kColumns, CV_32F, result.data<float>());
  return postprocess(scale, rows, image, frame_count);
}

std::list<Armor> SimYOLOv5::postprocess(
  double scale, cv::Mat & output, const cv::Mat & image, int frame_count)
{
  if (output.empty() || image.empty()) return {};
  if (output.cols != kColumns || output.type() != CV_32FC1 || !(scale > 0) || !std::isfinite(scale))
    throw std::invalid_argument("YOLOv5 requires FP32 rows of 22 values and a positive scale");

  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
  std::vector<Armor> candidates;
  for (int i = 0; i < output.rows; ++i) {
    // Eight decoded coordinates, one objectness logit, four colors and nine numbers.
    const float * row = output.ptr<float>(i);
    const float score = static_cast<float>(1.0 / (1.0 + std::exp(-double(row[8]))));
    if (!(score > score_threshold_)) continue;
    if (!std::all_of(row, row + kColumns, [](float v) { return std::isfinite(v); })) continue;
    const int color = std::max_element(row + 9, row + 13) - (row + 9);
    const int number = std::max_element(row + 13, row + 22) - (row + 13);
    if (number == 8) continue;  // not_armor

    // Convert TL, BL, BR, TR to the solver's TL, TR, BR, BL in full-image coordinates.
    std::vector<cv::Point2f> points;
    points.reserve(4);
    for (int j : {0, 6, 4, 2})
      points.emplace_back(row[j] / scale + roi_.x, row[j + 1] / scale + roi_.y);
    const auto box = cv::boundingRect(points);
    if (box.width <= 1 || box.height <= 1) continue;
    boxes.push_back(box);
    scores.push_back(score);
    candidates.emplace_back(color, number, score, box, points);
  }

  std::vector<int> keep;
  cv::dnn::NMSBoxes(boxes, scores, score_threshold_, kNmsIoU, keep);
  std::list<Armor> armors;
  for (int i : keep) {
    auto & armor = candidates[i];
    if (armor.name == ArmorName::base) armor.type = ArmorType::big;
    if (refiner_) refiner_->detect(armor, image);
    armor.center_norm = {armor.center.x / image.cols, armor.center.y / image.rows};
    armors.push_back(std::move(armor));
  }
  if (debug_) {
    auto overlay = image.clone();
    tools::draw_text(overlay, std::to_string(frame_count), {10, 30});
    for (const auto & armor : armors) {
      tools::draw_points(overlay, armor.points);
      tools::draw_text(overlay, ARMOR_NAMES[armor.name], armor.center);
    }
    cv::imshow("detection", overlay);
  }
  return armors;
}
}  // namespace auto_aim
