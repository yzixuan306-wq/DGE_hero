#ifndef AUTO_AIM__NOE_ENGINE_HPP
#define AUTO_AIM__NOE_ENGINE_HPP

#include <npu/cix_noe_standard_api.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace auto_aim
{

struct NoeContextHolder;

class NoeEngine
{
public:
  NoeEngine() = default;
  explicit NoeEngine(const std::string & model_path, bool input_nhwc = false);
  ~NoeEngine();

  NoeEngine(const NoeEngine &) = delete;
  NoeEngine & operator=(const NoeEngine &) = delete;
  NoeEngine(NoeEngine &&) noexcept = default;
  NoeEngine & operator=(NoeEngine &&) noexcept = default;

  void load(const std::string & model_path, bool input_nhwc = false);
  bool is_loaded() const { return loaded_; }

  // Preprocess BGR CV_8UC3 (already resized/padded to model HxW), convert BGR->RGB,
  // quantize using input tensor scale/zero_point, and run synchronous NPU inference.
  void infer_bgr(const cv::Mat & bgr_img);

  uint32_t input_count() const { return static_cast<uint32_t>(in_descs_.size()); }
  uint32_t output_count() const { return static_cast<uint32_t>(out_descs_.size()); }

  const tensor_desc_t & input_desc(uint32_t idx = 0) const { return in_descs_.at(idx); }
  const tensor_desc_t & output_desc(uint32_t idx = 0) const { return out_descs_.at(idx); }

  const std::vector<uint8_t> & raw_output(uint32_t idx = 0) const { return out_bufs_.at(idx); }
  size_t output_elem_count(uint32_t idx = 0) const;

  // Dequantize output tensor `idx` into float32 vector: (q + zero_point) / scale
  void dequantize_output(uint32_t idx, std::vector<float> & dst) const;

  static std::string resolve_cix_path(const std::string & configured_path);
  static size_t dtype_size(noe_data_type_t dt);

private:
  std::shared_ptr<NoeContextHolder> ctx_holder_;
  uint64_t graph_id_ = 0;
  uint64_t job_id_ = 0;
  bool has_job_ = false;
  bool loaded_ = false;
  bool input_nhwc_ = true;
  mutable std::mutex infer_mutex_;

  std::vector<tensor_desc_t> in_descs_;
  std::vector<tensor_desc_t> out_descs_;
  std::vector<uint8_t> in_buf_;
  std::vector<std::vector<uint8_t>> out_bufs_;

  int8_t lut_s8_[256]{};
  uint8_t lut_u8_[256]{};
  int16_t lut_s16_[256]{};
  uint16_t lut_u16_[256]{};

  void build_input_lut();
  void pack_bgr_to_input(const cv::Mat & bgr_img);
  void cleanup();
};

}  // namespace auto_aim

#endif  // AUTO_AIM__NOE_ENGINE_HPP
