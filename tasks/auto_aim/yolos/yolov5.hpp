#ifndef AUTO_AIM__YOLOV5_HPP
#define AUTO_AIM__YOLOV5_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/yolos/noe_engine.hpp"

namespace YAML
{
class Node;
}

namespace auto_aim
{
class YOLOV5 : public YOLOBase
{
public:
  YOLOV5(const std::string & config_path, bool debug);

  static float parse_confidence_threshold(const YAML::Node & yaml);
  float confidence_threshold() const { return score_threshold_; }
  float nms_threshold() const { return nms_threshold_; }

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  std::string device_, model_path_;
  std::string save_path_, debug_path_;
  bool debug_, use_roi_, use_traditional_;
  bool head_nhwc_ = true;

  const int class_num_ = 13;
  const float nms_threshold_ = 0.3f;
  float score_threshold_ = 0.7f;
  double min_confidence_, binary_threshold_;

  NoeEngine engine_;
  std::vector<float> out_f32_;
  cv::Mat input_buf_;
  int last_resized_w_ = 0;
  int last_resized_h_ = 0;

  cv::Rect roi_;
  cv::Point2f offset_;
  cv::Mat tmp_img_;

  Detector detector_;
  friend class MultiThreadDetector;

  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  std::list<Armor> parse(double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);
  std::list<Armor> parse_3head(double scale, const cv::Mat & bgr_img, int frame_count);
  std::list<Armor> parse_6head(double scale, const cv::Mat & bgr_img, int frame_count);
  std::list<Armor> finalize_detections(
    std::vector<int> & color_ids, std::vector<int> & num_ids, std::vector<float> & confidences,
    std::vector<cv::Rect> & boxes, std::vector<std::vector<cv::Point2f>> & armors_key_points,
    const cv::Mat & bgr_img, int frame_count);

  void save(const Armor & armor) const;
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
  double sigmoid(double x);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLOV5_HPP
