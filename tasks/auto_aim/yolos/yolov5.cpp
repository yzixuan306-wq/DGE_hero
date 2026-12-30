#include "yolov5.hpp"

#include <fmt/chrono.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{
struct HeadSpec
{
  int grid;
  float stride;
  float anchors[3][2];
};

constexpr HeadSpec kYolov5Heads[3] = {
  {80, 8.0f, {{10.0f, 13.0f}, {16.0f, 30.0f}, {33.0f, 23.0f}}},
  {40, 16.0f, {{30.0f, 61.0f}, {62.0f, 45.0f}, {59.0f, 119.0f}}},
  {20, 32.0f, {{116.0f, 90.0f}, {156.0f, 198.0f}, {373.0f, 326.0f}}},
};

const HeadSpec * match_head_spec(size_t elem_count)
{
  for (const auto & spec : kYolov5Heads) {
    if (elem_count == static_cast<size_t>(spec.grid) * static_cast<size_t>(spec.grid) * 66U) {
      return &spec;
    }
  }
  return nullptr;
}

inline float fp16_to_f32(uint16_t h)
{
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else {
    bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
}  // namespace

float YOLOV5::parse_confidence_threshold(const YAML::Node & yaml)
{
  const auto node = yaml["min_confidence"];
  if (!node || !node.IsScalar()) {
    throw std::invalid_argument("[YOLOV5] Missing or invalid 'min_confidence' in config");
  }

  double raw_value = 0.0;
  try {
    raw_value = node.as<double>();
  } catch (const YAML::Exception & e) {
    throw std::invalid_argument(
      std::string("[YOLOV5] Failed to parse 'min_confidence': ") + e.what());
  }

  if (!std::isfinite(raw_value) || raw_value <= 0.0 || raw_value >= 1.0) {
    throw std::invalid_argument(
      "[YOLOV5] Invalid 'min_confidence': expected finite value in (0, 1)");
  }

  const float threshold = static_cast<float>(raw_value);
  if (!std::isfinite(threshold) || threshold <= 0.0f || threshold >= 1.0f) {
    throw std::invalid_argument(
      "[YOLOV5] Invalid 'min_confidence': value collapses outside float (0, 1)");
  }
  return threshold;
}

YOLOV5::YOLOV5(const std::string & config_path, bool debug)
: debug_(debug),
  score_threshold_(parse_confidence_threshold(YAML::LoadFile(config_path))),
  min_confidence_(static_cast<double>(score_threshold_)),
  detector_(config_path, false)
{
  auto yaml = YAML::LoadFile(config_path);

  model_path_ = yaml["yolov5_model_path"].as<std::string>();
  device_ = yaml["device"] ? yaml["device"].as<std::string>() : "NPU";
  binary_threshold_ = yaml["threshold"].as<double>();
  int x = 0, y = 0, width = 0, height = 0;
  x = yaml["roi"]["x"].as<int>();
  y = yaml["roi"]["y"].as<int>();
  width = yaml["roi"]["width"].as<int>();
  height = yaml["roi"]["height"].as<int>();
  use_roi_ = yaml["use_roi"].as<bool>();
  use_traditional_ = yaml["use_traditional"].as<bool>();
  roi_ = cv::Rect(x, y, width, height);
  offset_ = cv::Point2f(x, y);

  save_path_ = "imgs";
  std::filesystem::create_directory(save_path_);

  const bool input_nhwc = yaml["npu_input_nhwc"] ? yaml["npu_input_nhwc"].as<bool>() : false;
  head_nhwc_ = yaml["npu_output_nhwc"] ? yaml["npu_output_nhwc"].as<bool>() : false;
  engine_.load(model_path_, input_nhwc);
  input_buf_ = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
}

std::list<Armor> YOLOV5::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("Empty img!, camera drop!");
    return std::list<Armor>();
  }

  cv::Mat bgr_img;
  if (use_roi_) {
    if (roi_.width == -1) {
      roi_.width = raw_img.cols;
    }
    if (roi_.height == -1) {
      roi_.height = raw_img.rows;
    }
    bgr_img = raw_img(roi_);
  } else {
    bgr_img = raw_img;
  }

  auto x_scale = static_cast<double>(640) / bgr_img.rows;
  auto y_scale = static_cast<double>(640) / bgr_img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(bgr_img.rows * scale);
  auto w = static_cast<int>(bgr_img.cols * scale);

  if (w != last_resized_w_ || h != last_resized_h_) {
    input_buf_.setTo(cv::Scalar(0, 0, 0));
    last_resized_w_ = w;
    last_resized_h_ = h;
  }
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(bgr_img, input_buf_(roi), {w, h});

  engine_.infer_bgr(input_buf_);

  if (engine_.output_count() == 6) {
    return parse_6head(scale, raw_img, frame_count);
  }
  if (engine_.output_count() == 3) {
    return parse_3head(scale, raw_img, frame_count);
  }

  engine_.dequantize_output(0, out_f32_);
  const int rows = static_cast<int>(out_f32_.size() / 22);
  cv::Mat output(rows, 22, CV_32F, out_f32_.data());
  return parse(scale, output, raw_img, frame_count);
}

std::list<Armor> YOLOV5::parse_3head(double scale, const cv::Mat & bgr_img, int frame_count)
{
  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  const double p_thresh = static_cast<double>(score_threshold_);
  const double logit_thresh = std::log(p_thresh / (1.0 - p_thresh));
  const float inv_img_scale = static_cast<float>(1.0 / scale);

  for (uint32_t out_idx = 0; out_idx < 3; ++out_idx) {
    const size_t n_elem = engine_.output_elem_count(out_idx);
    const HeadSpec * spec = match_head_spec(n_elem);
    if (spec == nullptr) {
      throw std::runtime_error(
        "[YOLOV5] Unexpected 3-head output element count: " + std::to_string(n_elem));
    }

    const auto & desc = engine_.output_desc(out_idx);
    const auto & raw = engine_.raw_output(out_idx);
    const int G = spec->grid;
    const int HW = G * G;
    const float stride = spec->stride;
    const float out_inv_scale = 1.0f / desc.scale;
    const float out_zp = static_cast<float>(desc.zero_point);

    auto decode_hit = [&](auto read_chan, int gy, int gx, int a, float raw_obj_logit) {
      const float score = static_cast<float>(sigmoid(raw_obj_logit));
      if (!(score > score_threshold_)) return;

      const int base_c = a * 22;
      int best_color = 0;
      float best_color_v = read_chan(base_c + 9);
      for (int c = 1; c < 4; ++c) {
        const float v = read_chan(base_c + 9 + c);
        if (v > best_color_v) {
          best_color_v = v;
          best_color = c;
        }
      }

      int best_class = 0;
      float best_class_v = read_chan(base_c + 13);
      for (int c = 1; c < 9; ++c) {
        const float v = read_chan(base_c + 13 + c);
        if (v > best_class_v) {
          best_class_v = v;
          best_class = c;
        }
      }

      const float aw = spec->anchors[a][0];
      const float ah = spec->anchors[a][1];
      const float gx_off = static_cast<float>(gx) * stride;
      const float gy_off = static_cast<float>(gy) * stride;

      auto kp_pt = [&](int col_x, int col_y) -> cv::Point2f {
        const float px = (read_chan(base_c + col_x) * aw + gx_off) * inv_img_scale;
        const float py = (read_chan(base_c + col_y) * ah + gy_off) * inv_img_scale;
        return {px, py};
      };

      std::vector<cv::Point2f> kps(4);
      kps[0] = kp_pt(0, 1);
      kps[1] = kp_pt(6, 7);
      kps[2] = kp_pt(4, 5);
      kps[3] = kp_pt(2, 3);

      float min_x = kps[0].x, max_x = kps[0].x;
      float min_y = kps[0].y, max_y = kps[0].y;
      for (int i = 1; i < 4; ++i) {
        min_x = std::min(min_x, kps[i].x);
        max_x = std::max(max_x, kps[i].x);
        min_y = std::min(min_y, kps[i].y);
        max_y = std::max(max_y, kps[i].y);
      }

      color_ids.emplace_back(best_color);
      num_ids.emplace_back(best_class);
      boxes.emplace_back(
        static_cast<int>(min_x), static_cast<int>(min_y),
        static_cast<int>(max_x - min_x), static_cast<int>(max_y - min_y));
      confidences.emplace_back(score);
      armors_key_points.emplace_back(std::move(kps));
    };

    if (desc.data_type == NOE_DATA_TYPE_S8) {
      const auto * ptr = reinterpret_cast<const int8_t *>(raw.data());
      const bool can_prescreen = desc.scale > 0.0f;
      const int q_thresh =
        can_prescreen
          ? static_cast<int>(std::clamp(
              std::floor(logit_thresh * static_cast<double>(desc.scale) - static_cast<double>(out_zp)),
              -1024.0, 1024.0))
          : -1024;
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 22 + 8;
            const int8_t q_obj = head_nhwc_ ? ptr[cell * 66 + obj_c] : ptr[obj_c * HW + cell];
            if (can_prescreen && static_cast<int>(q_obj) < q_thresh) continue;
            auto read_c = [&](int c) -> float {
              const int8_t q = head_nhwc_ ? ptr[cell * 66 + c] : ptr[c * HW + cell];
              return (static_cast<float>(q) + out_zp) * out_inv_scale;
            };
            decode_hit(read_c, gy, gx, a, (static_cast<float>(q_obj) + out_zp) * out_inv_scale);
          }
        }
      }
    } else if (desc.data_type == NOE_DATA_TYPE_U8) {
      const auto * ptr = raw.data();
      const bool can_prescreen = desc.scale > 0.0f;
      const int q_thresh =
        can_prescreen
          ? static_cast<int>(std::clamp(
              std::floor(logit_thresh * static_cast<double>(desc.scale) - static_cast<double>(out_zp)),
              -1024.0, 1024.0))
          : -1024;
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 22 + 8;
            const uint8_t q_obj = head_nhwc_ ? ptr[cell * 66 + obj_c] : ptr[obj_c * HW + cell];
            if (can_prescreen && static_cast<int>(q_obj) < q_thresh) continue;
            auto read_c = [&](int c) -> float {
              const uint8_t q = head_nhwc_ ? ptr[cell * 66 + c] : ptr[c * HW + cell];
              return (static_cast<float>(q) + out_zp) * out_inv_scale;
            };
            decode_hit(read_c, gy, gx, a, (static_cast<float>(q_obj) + out_zp) * out_inv_scale);
          }
        }
      }
    } else if (desc.data_type == NOE_DATA_TYPE_F16) {
      // Fast FP16 path: scan only obj_c channel and lazily convert remaining 21 channels on hits.
      const auto * ptr = reinterpret_cast<const uint16_t *>(raw.data());
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 22 + 8;
            const uint16_t h_obj = head_nhwc_ ? ptr[cell * 66 + obj_c] : ptr[obj_c * HW + cell];
            // Only skip negative FP16 values via sign bit when logit_thresh is strictly positive (>0.5 conf).
            if (logit_thresh > 0.0 && (h_obj & 0x8000U) != 0U) continue;
            const float raw_obj = fp16_to_f32(h_obj);
            if (static_cast<double>(raw_obj) < logit_thresh) continue;
            auto read_c = [&](int c) -> float {
              const uint16_t h = head_nhwc_ ? ptr[cell * 66 + c] : ptr[c * HW + cell];
              return fp16_to_f32(h);
            };
            decode_hit(read_c, gy, gx, a, raw_obj);
          }
        }
      }
    } else {
      std::vector<float> deq;
      engine_.dequantize_output(out_idx, deq);
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 22 + 8;
            const float raw_obj = head_nhwc_ ? deq[cell * 66 + obj_c] : deq[obj_c * HW + cell];
            if (static_cast<double>(raw_obj) < logit_thresh) continue;
            auto read_c = [&](int c) -> float {
              return head_nhwc_ ? deq[cell * 66 + c] : deq[c * HW + cell];
            };
            decode_hit(read_c, gy, gx, a, raw_obj);
          }
        }
      }
    }
  }

  return finalize_detections(
    color_ids, num_ids, confidences, boxes, armors_key_points, bgr_img, frame_count);
}

std::list<Armor> YOLOV5::parse_6head(double scale, const cv::Mat & bgr_img, int frame_count)
{
  // Match 6 split outputs: 3 coord heads (24ch = 3*8) + 3 cls/obj heads (42ch = 3*14).
  int coord_out_idx[3] = {-1, -1, -1};
  int cls_out_idx[3] = {-1, -1, -1};
  for (uint32_t out_idx = 0; out_idx < 6; ++out_idx) {
    const size_t n_elem = engine_.output_elem_count(out_idx);
    bool matched = false;
    for (int h = 0; h < 3; ++h) {
      const size_t hw = static_cast<size_t>(kYolov5Heads[h].grid) *
                        static_cast<size_t>(kYolov5Heads[h].grid);
      if (n_elem == hw * 24U) {
        coord_out_idx[h] = static_cast<int>(out_idx);
        matched = true;
        break;
      }
      if (n_elem == hw * 42U) {
        cls_out_idx[h] = static_cast<int>(out_idx);
        matched = true;
        break;
      }
    }
    if (!matched) {
      throw std::runtime_error(
        "[YOLOV5] Unexpected 6-head output element count: " + std::to_string(n_elem));
    }
  }
  for (int h = 0; h < 3; ++h) {
    if (coord_out_idx[h] < 0 || cls_out_idx[h] < 0) {
      throw std::runtime_error("[YOLOV5] Incomplete 6-head coord/cls output mapping");
    }
  }

  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  const double p_thresh = static_cast<double>(score_threshold_);
  const double logit_thresh = std::log(p_thresh / (1.0 - p_thresh));
  const float inv_img_scale = static_cast<float>(1.0 / scale);

  auto read_elem = [](const tensor_desc_t & desc, const std::vector<uint8_t> & raw,
                      size_t idx) -> float {
    const float inv_s = 1.0f / desc.scale;
    const float zp = static_cast<float>(desc.zero_point);
    switch (desc.data_type) {
      case NOE_DATA_TYPE_S8:
        return (static_cast<float>(reinterpret_cast<const int8_t *>(raw.data())[idx]) + zp) * inv_s;
      case NOE_DATA_TYPE_U8:
        return (static_cast<float>(raw.data()[idx]) + zp) * inv_s;
      case NOE_DATA_TYPE_S16:
        return (static_cast<float>(reinterpret_cast<const int16_t *>(raw.data())[idx]) + zp) * inv_s;
      case NOE_DATA_TYPE_U16:
        return (static_cast<float>(reinterpret_cast<const uint16_t *>(raw.data())[idx]) + zp) * inv_s;
      case NOE_DATA_TYPE_F16:
        return fp16_to_f32(reinterpret_cast<const uint16_t *>(raw.data())[idx]);
      case NOE_DATA_TYPE_F32:
        return reinterpret_cast<const float *>(raw.data())[idx];
      default:
        throw std::runtime_error("[YOLOV5] Unsupported 6-head tensor dtype");
    }
  };

  for (int h = 0; h < 3; ++h) {
    const auto & spec = kYolov5Heads[h];
    const int G = spec.grid;
    const int HW = G * G;
    const float stride = spec.stride;

    const auto & cls_desc = engine_.output_desc(static_cast<uint32_t>(cls_out_idx[h]));
    const auto & cls_raw = engine_.raw_output(static_cast<uint32_t>(cls_out_idx[h]));
    const auto & coord_desc = engine_.output_desc(static_cast<uint32_t>(coord_out_idx[h]));
    const auto & coord_raw = engine_.raw_output(static_cast<uint32_t>(coord_out_idx[h]));

    const float cls_inv_s = 1.0f / cls_desc.scale;
    const float cls_zp = static_cast<float>(cls_desc.zero_point);

    auto decode_hit = [&](int gy, int gx, int cell, int a, float raw_obj_logit) {
      const float score = static_cast<float>(sigmoid(raw_obj_logit));
      if (!(score > score_threshold_)) return;

      auto read_cls = [&](int c) -> float {
        const size_t idx = head_nhwc_ ? static_cast<size_t>(cell * 42 + c)
                                      : static_cast<size_t>(c * HW + cell);
        return read_elem(cls_desc, cls_raw, idx);
      };
      auto read_coord = [&](int c) -> float {
        const size_t idx = head_nhwc_ ? static_cast<size_t>(cell * 24 + c)
                                      : static_cast<size_t>(c * HW + cell);
        return read_elem(coord_desc, coord_raw, idx);
      };

      const int cls_base = a * 14;
      int best_color = 0;
      float best_color_v = read_cls(cls_base + 1);
      for (int c = 1; c < 4; ++c) {
        const float v = read_cls(cls_base + 1 + c);
        if (v > best_color_v) {
          best_color_v = v;
          best_color = c;
        }
      }

      int best_class = 0;
      float best_class_v = read_cls(cls_base + 5);
      for (int c = 1; c < 9; ++c) {
        const float v = read_cls(cls_base + 5 + c);
        if (v > best_class_v) {
          best_class_v = v;
          best_class = c;
        }
      }

      const int coord_base = a * 8;
      const float aw = spec.anchors[a][0];
      const float ah = spec.anchors[a][1];
      const float gx_off = static_cast<float>(gx) * stride;
      const float gy_off = static_cast<float>(gy) * stride;

      auto kp_pt = [&](int col_x, int col_y) -> cv::Point2f {
        const float px = (read_coord(coord_base + col_x) * aw + gx_off) * inv_img_scale;
        const float py = (read_coord(coord_base + col_y) * ah + gy_off) * inv_img_scale;
        return {px, py};
      };

      std::vector<cv::Point2f> kps(4);
      kps[0] = kp_pt(0, 1);
      kps[1] = kp_pt(6, 7);
      kps[2] = kp_pt(4, 5);
      kps[3] = kp_pt(2, 3);

      float min_x = kps[0].x, max_x = kps[0].x;
      float min_y = kps[0].y, max_y = kps[0].y;
      for (int i = 1; i < 4; ++i) {
        min_x = std::min(min_x, kps[i].x);
        max_x = std::max(max_x, kps[i].x);
        min_y = std::min(min_y, kps[i].y);
        max_y = std::max(max_y, kps[i].y);
      }

      color_ids.emplace_back(best_color);
      num_ids.emplace_back(best_class);
      boxes.emplace_back(
        static_cast<int>(min_x), static_cast<int>(min_y),
        static_cast<int>(max_x - min_x), static_cast<int>(max_y - min_y));
      confidences.emplace_back(score);
      armors_key_points.emplace_back(std::move(kps));
    };

    if (cls_desc.data_type == NOE_DATA_TYPE_S8) {
      const auto * ptr = reinterpret_cast<const int8_t *>(cls_raw.data());
      const bool can_prescreen = cls_desc.scale > 0.0f;
      const int q_thresh =
        can_prescreen
          ? static_cast<int>(std::clamp(
              std::floor(logit_thresh * static_cast<double>(cls_desc.scale) - static_cast<double>(cls_zp)),
              -1024.0, 1024.0))
          : -1024;
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 14;
            const int8_t q_obj = head_nhwc_ ? ptr[cell * 42 + obj_c] : ptr[obj_c * HW + cell];
            if (can_prescreen && static_cast<int>(q_obj) < q_thresh) continue;
            decode_hit(gy, gx, cell, a, (static_cast<float>(q_obj) + cls_zp) * cls_inv_s);
          }
        }
      }
    } else if (cls_desc.data_type == NOE_DATA_TYPE_U8) {
      const auto * ptr = cls_raw.data();
      const bool can_prescreen = cls_desc.scale > 0.0f;
      const int q_thresh =
        can_prescreen
          ? static_cast<int>(std::clamp(
              std::floor(logit_thresh * static_cast<double>(cls_desc.scale) - static_cast<double>(cls_zp)),
              -1024.0, 1024.0))
          : -1024;
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 14;
            const uint8_t q_obj = head_nhwc_ ? ptr[cell * 42 + obj_c] : ptr[obj_c * HW + cell];
            if (can_prescreen && static_cast<int>(q_obj) < q_thresh) continue;
            decode_hit(gy, gx, cell, a, (static_cast<float>(q_obj) + cls_zp) * cls_inv_s);
          }
        }
      }
    } else {
      for (int gy = 0; gy < G; ++gy) {
        for (int gx = 0; gx < G; ++gx) {
          const int cell = gy * G + gx;
          for (int a = 0; a < 3; ++a) {
            const int obj_c = a * 14;
            const size_t idx = head_nhwc_ ? static_cast<size_t>(cell * 42 + obj_c)
                                          : static_cast<size_t>(obj_c * HW + cell);
            const float raw_obj = read_elem(cls_desc, cls_raw, idx);
            if (static_cast<double>(raw_obj) < logit_thresh) continue;
            decode_hit(gy, gx, cell, a, raw_obj);
          }
        }
      }
    }
  }

  return finalize_detections(
    color_ids, num_ids, confidences, boxes, armors_key_points, bgr_img, frame_count);
}

std::list<Armor> YOLOV5::parse(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;
  for (int r = 0; r < output.rows; r++) {
    const float score = static_cast<float>(sigmoid(output.at<float>(r, 8)));

    if (!(score > score_threshold_)) continue;

    std::vector<cv::Point2f> armor_key_points;

    cv::Mat color_scores = output.row(r).colRange(9, 13);
    cv::Mat classes_scores = output.row(r).colRange(13, 22);
    cv::Point class_id, color_id;
    double score_color, score_num;
    cv::minMaxLoc(classes_scores, NULL, &score_num, NULL, &class_id);
    cv::minMaxLoc(color_scores, NULL, &score_color, NULL, &color_id);

    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 0) / scale, output.at<float>(r, 1) / scale));
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 6) / scale, output.at<float>(r, 7) / scale));
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 4) / scale, output.at<float>(r, 5) / scale));
    armor_key_points.push_back(
      cv::Point2f(output.at<float>(r, 2) / scale, output.at<float>(r, 3) / scale));

    float min_x = armor_key_points[0].x;
    float max_x = armor_key_points[0].x;
    float min_y = armor_key_points[0].y;
    float max_y = armor_key_points[0].y;

    for (size_t i = 1; i < armor_key_points.size(); i++) {
      if (armor_key_points[i].x < min_x) min_x = armor_key_points[i].x;
      if (armor_key_points[i].x > max_x) max_x = armor_key_points[i].x;
      if (armor_key_points[i].y < min_y) min_y = armor_key_points[i].y;
      if (armor_key_points[i].y > max_y) max_y = armor_key_points[i].y;
    }

    cv::Rect rect(min_x, min_y, max_x - min_x, max_y - min_y);

    color_ids.emplace_back(color_id.x);
    num_ids.emplace_back(class_id.x);
    boxes.emplace_back(rect);
    confidences.emplace_back(static_cast<float>(score));
    armors_key_points.emplace_back(std::move(armor_key_points));
  }

  return finalize_detections(
    color_ids, num_ids, confidences, boxes, armors_key_points, bgr_img, frame_count);
}

std::list<Armor> YOLOV5::finalize_detections(
  std::vector<int> & color_ids, std::vector<int> & num_ids, std::vector<float> & confidences,
  std::vector<cv::Rect> & boxes, std::vector<std::vector<cv::Point2f>> & armors_key_points,
  const cv::Mat & bgr_img, int frame_count)
{
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    if (use_roi_) {
      armors.emplace_back(
        color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(color_ids[i], num_ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }
  }

  tmp_img_ = bgr_img;
  for (auto it = armors.begin(); it != armors.end();) {
    if (!check_name(*it)) {
      it = armors.erase(it);
      continue;
    }

    if (!check_type(*it)) {
      it = armors.erase(it);
      continue;
    }
    if (use_traditional_) detector_.detect(*it, bgr_img);

    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

bool YOLOV5::check_name(const Armor & armor) const
{
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;
  return name_ok && confidence_ok;
}

bool YOLOV5::check_type(const Armor & armor) const
{
  auto name_ok = (armor.type == ArmorType::small)
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
                      armor.name != ArmorName::outpost);
  return name_ok;
}

cv::Point2f YOLOV5::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

void YOLOV5::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }

  if (use_roi_) {
    cv::Scalar green(0, 255, 0);
    cv::rectangle(detection, roi_, green, 2);
  }
  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("detection", detection);
}

void YOLOV5::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, tmp_img_);
}

double YOLOV5::sigmoid(double x)
{
  if (x > 0)
    return 1.0 / (1.0 + exp(-x));
  else
    return exp(x) / (1.0 + exp(x));
}

std::list<Armor> YOLOV5::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
