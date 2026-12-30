#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "tasks/auto_aim/yolos/noe_engine.hpp"
#include "tasks/auto_aim/yolos/yolov5.hpp"

namespace
{

struct MockNoeState
{
  std::vector<tensor_desc_t> out_descs;
  std::vector<std::vector<uint8_t>> out_bufs;
};

MockNoeState & mock_noe_state()
{
  static MockNoeState state;
  return state;
}

uint16_t f32_to_fp16(float value)
{
  cv::Mat f32(1, 1, CV_32F, &value);
  cv::Mat f16;
  f32.convertTo(f16, CV_16F);
  uint16_t bits = 0;
  std::memcpy(&bits, f16.data, sizeof(bits));
  return bits;
}

float logit_of(double p)
{
  return static_cast<float>(std::log(p / (1.0 - p)));
}

float exact_threshold_logit(float threshold)
{
  const double p = static_cast<double>(threshold);
  float logit = static_cast<float>(std::log(p / (1.0 - p)));
  auto sig_f = [](float x) {
    return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
  };
  while (sig_f(logit) > threshold) {
    logit = std::nextafter(logit, -std::numeric_limits<float>::infinity());
  }
  return logit;
}

void require(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("FAIL: " + msg);
  }
}

}  // namespace

// Mock NoeEngine definitions for offline unit testing of the real tasks/auto_aim/yolos/yolov5.cpp.
namespace auto_aim
{

struct NoeContextHolder
{
};

NoeEngine::NoeEngine(const std::string & model_path, bool input_nhwc)
{
  load(model_path, input_nhwc);
}

NoeEngine::~NoeEngine() = default;

void NoeEngine::load(const std::string & /*model_path*/, bool input_nhwc)
{
  input_nhwc_ = input_nhwc;
  loaded_ = true;
}

void NoeEngine::infer_bgr(const cv::Mat & /*bgr_img*/)
{
  out_descs_ = mock_noe_state().out_descs;
  out_bufs_ = mock_noe_state().out_bufs;
}

size_t NoeEngine::dtype_size(noe_data_type_t dt)
{
  switch (dt) {
    case NOE_DATA_TYPE_S8:
    case NOE_DATA_TYPE_U8:
    case NOE_DATA_TYPE_BOOL:
      return 1;
    case NOE_DATA_TYPE_S16:
    case NOE_DATA_TYPE_U16:
    case NOE_DATA_TYPE_F16:
    case NOE_DATA_TYPE_BF16:
      return 2;
    case NOE_DATA_TYPE_S32:
    case NOE_DATA_TYPE_U32:
    case NOE_DATA_TYPE_F32:
      return 4;
    default:
      throw std::runtime_error("Unsupported mock dtype");
  }
}

size_t NoeEngine::output_elem_count(uint32_t idx) const
{
  const auto & d = out_descs_.at(idx);
  return d.size / dtype_size(d.data_type);
}

void NoeEngine::dequantize_output(uint32_t idx, std::vector<float> & dst) const
{
  const auto & desc = out_descs_.at(idx);
  const auto & raw = out_bufs_.at(idx);
  const size_t n = output_elem_count(idx);
  dst.resize(n);
  if (desc.data_type == NOE_DATA_TYPE_F32) {
    std::memcpy(dst.data(), raw.data(), n * sizeof(float));
    return;
  }
  throw std::runtime_error("Mock dequantize_output only expects F32");
}

}  // namespace auto_aim

namespace
{

std::filesystem::path write_temp_config(
  const std::string & base_yaml_path, const std::string & name,
  const std::string & min_confidence_line, bool nhwc = false)
{
  auto node = YAML::LoadFile(base_yaml_path);
  node.remove("min_confidence");
  node["npu_output_nhwc"] = nhwc;
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto out_path = tmp_dir / ("hero_yolov5_test_" + name + ".yaml");
  std::ofstream ofs(out_path);
  ofs << node << "\n";
  if (!min_confidence_line.empty()) {
    ofs << min_confidence_line << "\n";
  }
  return out_path;
}

cv::Mat make_single_output_row(float x0, float y0, float w, float h, float raw_logit)
{
  cv::Mat row = cv::Mat::zeros(1, 22, CV_32F);
  // Keypoints: kps[0]=(0,1)=TL, kps[1]=(6,7)=TR, kps[2]=(4,5)=BR, kps[3]=(2,3)=BL
  row.at<float>(0, 0) = x0;
  row.at<float>(0, 1) = y0;
  row.at<float>(0, 2) = x0;
  row.at<float>(0, 3) = y0 + h;
  row.at<float>(0, 4) = x0 + w;
  row.at<float>(0, 5) = y0 + h;
  row.at<float>(0, 6) = x0 + w;
  row.at<float>(0, 7) = y0;
  row.at<float>(0, 8) = raw_logit;
  // Color: red = index 1 -> col 10
  row.at<float>(0, 10) = 5.0f;
  // Class: num_id = 3 (small armor 'three') -> col 13 + 3 = 16
  row.at<float>(0, 16) = 5.0f;
  return row;
}

void write_typed_elem(
  const tensor_desc_t & desc, std::vector<uint8_t> & buf, size_t idx, float value)
{
  switch (desc.data_type) {
    case NOE_DATA_TYPE_S8: {
      const int q = std::clamp(
        static_cast<int>(std::lround(value * desc.scale - static_cast<float>(desc.zero_point))),
        -128, 127);
      reinterpret_cast<int8_t *>(buf.data())[idx] = static_cast<int8_t>(q);
      break;
    }
    case NOE_DATA_TYPE_U8: {
      const int q = std::clamp(
        static_cast<int>(std::lround(value * desc.scale - static_cast<float>(desc.zero_point))),
        0, 255);
      buf.data()[idx] = static_cast<uint8_t>(q);
      break;
    }
    case NOE_DATA_TYPE_F16: {
      reinterpret_cast<uint16_t *>(buf.data())[idx] = f32_to_fp16(value);
      break;
    }
    case NOE_DATA_TYPE_F32: {
      reinterpret_cast<float *>(buf.data())[idx] = value;
      break;
    }
    default:
      throw std::runtime_error("Unsupported test dtype");
  }
}

void setup_3head_fixture(
  noe_data_type_t dtype, bool nhwc, float hit_logit, float bg_logit = -6.0f)
{
  constexpr int grids[3] = {80, 40, 20};
  const size_t elem_bytes = auto_aim::NoeEngine::dtype_size(dtype);
  auto & st = mock_noe_state();
  st.out_descs.clear();
  st.out_bufs.clear();

  for (int h = 0; h < 3; ++h) {
    const int G = grids[h];
    const int HW = G * G;
    tensor_desc_t d{};
    d.id = static_cast<uint32_t>(h);
    d.data_type = dtype;
    d.size = static_cast<uint32_t>(static_cast<size_t>(HW) * 66U * elem_bytes);
    if (dtype == NOE_DATA_TYPE_S8) {
      d.scale = 16.0f;
      d.zero_point = 0;
    } else if (dtype == NOE_DATA_TYPE_U8) {
      d.scale = 16.0f;
      d.zero_point = -128;
    } else {
      d.scale = 1.0f;
      d.zero_point = 0;
    }
    std::vector<uint8_t> buf(d.size, 0);

    // Fill all obj channels with background logit.
    for (int cell = 0; cell < HW; ++cell) {
      for (int a = 0; a < 3; ++a) {
        const int obj_c = a * 22 + 8;
        const size_t idx = nhwc ? static_cast<size_t>(cell * 66 + obj_c)
                                : static_cast<size_t>(obj_c * HW + cell);
        write_typed_elem(d, buf, idx, bg_logit);
      }
    }

    // Place a single valid armor detection on the 20x20 head at (gx=5, gy=5, a=0).
    if (h == 2) {
      const int gx = 5;
      const int gy = 5;
      const int cell = gy * G + gx;
      auto set_c = [&](int c, float val) {
        const size_t idx = nhwc ? static_cast<size_t>(cell * 66 + c)
                                : static_cast<size_t>(c * HW + cell);
        write_typed_elem(d, buf, idx, val);
      };
      // Anchor 0 on 20x20 head has aw=116, ah=90; form a neat ~58x45 rectangle.
      set_c(0, 0.0f);
      set_c(1, 0.0f);
      set_c(2, 0.0f);
      set_c(3, 0.5f);
      set_c(4, 0.5f);
      set_c(5, 0.5f);
      set_c(6, 0.5f);
      set_c(7, 0.0f);
      set_c(8, hit_logit);
      set_c(10, 4.0f);  // red
      set_c(16, 4.0f);  // armor three (small)
    }

    st.out_descs.push_back(d);
    st.out_bufs.push_back(std::move(buf));
  }
}

void setup_6head_fixture(
  noe_data_type_t dtype, bool nhwc, float hit_logit, float bg_logit = -6.0f)
{
  constexpr int grids[3] = {80, 40, 20};
  const size_t elem_bytes = auto_aim::NoeEngine::dtype_size(dtype);
  auto & st = mock_noe_state();
  st.out_descs.clear();
  st.out_bufs.clear();

  for (int h = 0; h < 3; ++h) {
    const int G = grids[h];
    const int HW = G * G;

    tensor_desc_t coord_d{};
    coord_d.id = static_cast<uint32_t>(2 * h);
    coord_d.data_type = dtype;
    coord_d.size = static_cast<uint32_t>(static_cast<size_t>(HW) * 24U * elem_bytes);
    coord_d.scale = (dtype == NOE_DATA_TYPE_S8 || dtype == NOE_DATA_TYPE_U8) ? 16.0f : 1.0f;
    coord_d.zero_point = (dtype == NOE_DATA_TYPE_U8) ? -128 : 0;
    std::vector<uint8_t> coord_buf(coord_d.size, 0);

    tensor_desc_t cls_d{};
    cls_d.id = static_cast<uint32_t>(2 * h + 1);
    cls_d.data_type = dtype;
    cls_d.size = static_cast<uint32_t>(static_cast<size_t>(HW) * 42U * elem_bytes);
    cls_d.scale = (dtype == NOE_DATA_TYPE_S8 || dtype == NOE_DATA_TYPE_U8) ? 16.0f : 1.0f;
    cls_d.zero_point = (dtype == NOE_DATA_TYPE_U8) ? -128 : 0;
    std::vector<uint8_t> cls_buf(cls_d.size, 0);

    for (int cell = 0; cell < HW; ++cell) {
      for (int a = 0; a < 3; ++a) {
        const int obj_c = a * 14;
        const size_t idx = nhwc ? static_cast<size_t>(cell * 42 + obj_c)
                                : static_cast<size_t>(obj_c * HW + cell);
        write_typed_elem(cls_d, cls_buf, idx, bg_logit);
      }
    }

    if (h == 2) {
      const int cell = 5 * G + 5;
      auto set_coord = [&](int c, float val) {
        const size_t idx = nhwc ? static_cast<size_t>(cell * 24 + c)
                                : static_cast<size_t>(c * HW + cell);
        write_typed_elem(coord_d, coord_buf, idx, val);
      };
      auto set_cls = [&](int c, float val) {
        const size_t idx = nhwc ? static_cast<size_t>(cell * 42 + c)
                                : static_cast<size_t>(c * HW + cell);
        write_typed_elem(cls_d, cls_buf, idx, val);
      };
      set_coord(0, 0.0f);
      set_coord(1, 0.0f);
      set_coord(2, 0.0f);
      set_coord(3, 0.5f);
      set_coord(4, 0.5f);
      set_coord(5, 0.5f);
      set_coord(6, 0.5f);
      set_coord(7, 0.0f);
      set_cls(0, hit_logit);
      set_cls(2, 4.0f);  // color index 1 = red
      set_cls(8, 4.0f);  // class index 3 = armor three
    }

    st.out_descs.push_back(coord_d);
    st.out_bufs.push_back(std::move(coord_buf));
    st.out_descs.push_back(cls_d);
    st.out_bufs.push_back(std::move(cls_buf));
  }
}

void test_default_and_other_robot_configs(const std::filesystem::path & repo_root)
{
  const cv::Mat img(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));

  // Hero default config keeps effective 0.70 threshold and independent 0.30 NMS IoU.
  auto_aim::YOLOV5 hero((repo_root / "configs/hero.yaml").string(), false);
  require(
    std::abs(hero.confidence_threshold() - 0.70f) < 1e-6f,
    "configs/hero.yaml must resolve default confidence threshold to 0.70");
  require(
    std::abs(hero.nms_threshold() - 0.30f) < 1e-6f,
    "NMS IoU threshold must remain independent at 0.30");

  cv::Mat row_below = make_single_output_row(100, 100, 60, 40, logit_of(0.69));
  cv::Mat row_exact =
    make_single_output_row(100, 100, 60, 40, exact_threshold_logit(hero.confidence_threshold()));
  cv::Mat row_above = make_single_output_row(100, 100, 60, 40, logit_of(0.71));
  require(hero.postprocess(1.0, row_below, img, 0).empty(), "Hero default must reject 0.69");
  require(hero.postprocess(1.0, row_exact, img, 0).empty(), "Hero default must reject exact 0.70");
  require(hero.postprocess(1.0, row_above, img, 0).size() == 1, "Hero default must accept 0.71");

  // Compatibility with standard3.yaml and sentry.yaml (both 0.80).
  for (const char * rel : {"configs/standard3.yaml", "configs/sentry.yaml"}) {
    auto_aim::YOLOV5 model((repo_root / rel).string(), false);
    require(
      std::abs(model.confidence_threshold() - 0.80f) < 1e-6f,
      std::string(rel) + " must load min_confidence=0.80");
    cv::Mat r75 = make_single_output_row(100, 100, 60, 40, logit_of(0.75));
    cv::Mat r85 = make_single_output_row(100, 100, 60, 40, logit_of(0.85));
    require(model.postprocess(1.0, r75, img, 0).empty(), std::string(rel) + " must reject 0.75");
    require(model.postprocess(1.0, r85, img, 0).size() == 1, std::string(rel) + " must accept 0.85");
  }
}

void test_invalid_inputs(const std::filesystem::path & hero_yaml)
{
  const std::vector<std::pair<std::string, std::string>> bad_cases = {
    {"missing", ""},
    {"null_val", "min_confidence: ~"},
    {"string_word", "min_confidence: \"high\""},
    {"bool_val", "min_confidence: true"},
    {"neg", "min_confidence: -0.1"},
    {"zero", "min_confidence: 0.0"},
    {"one", "min_confidence: 1.0"},
    {"above_one", "min_confidence: 1.25"},
    {"nan_val", "min_confidence: .nan"},
    {"inf_val", "min_confidence: .inf"},
    {"ninf_val", "min_confidence: -.inf"},
    {"float_collapse_one", "min_confidence: 0.999999999"},
  };

  for (const auto & [name, line] : bad_cases) {
    const auto cfg = write_temp_config(hero_yaml.string(), "bad_" + name, line);
    bool threw = false;
    try {
      auto_aim::YOLOV5 model(cfg.string(), false);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    std::filesystem::remove(cfg);
    require(threw, "Invalid min_confidence case '" + name + "' must throw std::invalid_argument");
  }
}

void test_threshold_tuning_and_all_decode_paths(const std::filesystem::path & hero_yaml)
{
  const cv::Mat img(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));

  // Verify lowering (<0.5 and <0.7), exact 0.5 boundary, raising (>0.7), and extreme valid bounds.
  struct Case
  {
    const char * tag;
    double thresh;
    double below;
    double above;
  };
  const std::vector<Case> cases = {
    {"low_030", 0.30, 0.25, 0.36},
    {"mid_050", 0.50, 0.44, 0.56},
    {"low_065", 0.65, 0.60, 0.68},
    {"high_085", 0.85, 0.80, 0.90},
  };

  const std::vector<noe_data_type_t> dtypes = {
    NOE_DATA_TYPE_S8, NOE_DATA_TYPE_U8, NOE_DATA_TYPE_F16, NOE_DATA_TYPE_F32};

  for (const auto & c : cases) {
    for (bool nhwc : {false, true}) {
      const auto cfg = write_temp_config(
        hero_yaml.string(), std::string(c.tag) + (nhwc ? "_nhwc" : "_nchw"),
        "min_confidence: " + std::to_string(c.thresh), nhwc);
      auto_aim::YOLOV5 model(cfg.string(), false);
      std::filesystem::remove(cfg);

      // 1. Single-output parse path (including exact threshold rejection).
      const float exact_logit = exact_threshold_logit(model.confidence_threshold());
      cv::Mat r_below = make_single_output_row(100, 100, 60, 40, logit_of(c.below));
      cv::Mat r_exact = make_single_output_row(100, 100, 60, 40, exact_logit);
      cv::Mat r_above = make_single_output_row(100, 100, 60, 40, logit_of(c.above));
      require(
        model.postprocess(1.0, r_below, img, 0).empty(),
        std::string(c.tag) + " parse must reject below");
      require(
        model.postprocess(1.0, r_exact, img, 0).empty(),
        std::string(c.tag) + " parse must reject exact threshold");
      require(
        model.postprocess(1.0, r_above, img, 0).size() == 1,
        std::string(c.tag) + " parse must accept above");

      // Exact boundary must also be rejected consistently on 3-head and 6-head F32 paths.
      setup_3head_fixture(NOE_DATA_TYPE_F32, nhwc, exact_logit);
      require(
        model.detect(img, 0).empty(),
        std::string(c.tag) + " 3-head F32 must reject exact threshold");
      setup_6head_fixture(NOE_DATA_TYPE_F32, nhwc, exact_logit);
      require(
        model.detect(img, 0).empty(),
        std::string(c.tag) + " 6-head F32 must reject exact threshold");

      // 2. 3-head and 6-head across S8, U8, F16 (incl. negative logits < 0.5!), F32.
      for (auto dt : dtypes) {
        setup_3head_fixture(dt, nhwc, logit_of(c.below));
        require(
          model.detect(img, 0).empty(),
          std::string(c.tag) + " 3-head must reject below for dtype " + std::to_string(dt));

        setup_3head_fixture(dt, nhwc, logit_of(c.above));
        require(
          model.detect(img, 0).size() == 1,
          std::string(c.tag) + " 3-head must accept above for dtype " + std::to_string(dt));

        setup_6head_fixture(dt, nhwc, logit_of(c.below));
        require(
          model.detect(img, 0).empty(),
          std::string(c.tag) + " 6-head must reject below for dtype " + std::to_string(dt));

        setup_6head_fixture(dt, nhwc, logit_of(c.above));
        require(
          model.detect(img, 0).size() == 1,
          std::string(c.tag) + " 6-head must accept above for dtype " + std::to_string(dt));
      }
    }
  }

  // Extreme valid boundaries (0.01 and 0.99) must work without overflow/NaN.
  for (double bound : {0.01, 0.99}) {
    const auto cfg = write_temp_config(
      hero_yaml.string(), "bound_" + std::to_string(static_cast<int>(bound * 100)),
      "min_confidence: " + std::to_string(bound));
    auto_aim::YOLOV5 model(cfg.string(), false);
    std::filesystem::remove(cfg);
    setup_3head_fixture(NOE_DATA_TYPE_S8, false, logit_of(bound == 0.01 ? 0.05 : 0.995));
    require(model.detect(img, 0).size() == 1, "Extreme valid boundary must decode cleanly");
  }
}

void test_nms_iou_independence(const std::filesystem::path & hero_yaml)
{
  const cv::Mat img(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));

  for (double thresh : {0.30, 0.70, 0.80}) {
    const auto cfg = write_temp_config(
      hero_yaml.string(), "nms_" + std::to_string(static_cast<int>(thresh * 100)),
      "min_confidence: " + std::to_string(thresh));
    auto_aim::YOLOV5 model(cfg.string(), false);
    std::filesystem::remove(cfg);

    require(
      std::abs(model.nms_threshold() - 0.30f) < 1e-6f,
      "NMS IoU threshold must stay 0.30 regardless of min_confidence");

    // Two strongly overlapping boxes (IoU > 0.3) both above threshold -> suppress to 1 (highest).
    cv::Mat overlap_rows(2, 22, CV_32F);
    make_single_output_row(100, 100, 60, 40, logit_of(thresh + 0.05)).copyTo(overlap_rows.row(0));
    make_single_output_row(105, 102, 60, 40, logit_of(thresh + 0.12)).copyTo(overlap_rows.row(1));
    auto res_overlap = model.postprocess(1.0, overlap_rows, img, 0);
    require(res_overlap.size() == 1, "Overlapping detections (IoU>0.3) must suppress to 1");
    require(
      res_overlap.front().confidence > thresh + 0.10,
      "NMS must retain the higher-confidence detection");

    // Two disjoint boxes (IoU = 0 < 0.3) both above threshold -> keep both.
    cv::Mat separate_rows(2, 22, CV_32F);
    make_single_output_row(80, 100, 60, 40, logit_of(thresh + 0.05)).copyTo(separate_rows.row(0));
    make_single_output_row(260, 100, 60, 40, logit_of(thresh + 0.08)).copyTo(separate_rows.row(1));
    auto res_sep = model.postprocess(1.0, separate_rows, img, 0);
    require(res_sep.size() == 2, "Separate detections (IoU<0.3) must both survive NMS");
  }
}

}  // namespace

int main(int argc, char ** argv)
{
  try {
    const std::filesystem::path repo_root =
      (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::current_path();
    const auto prev_cwd = std::filesystem::current_path();
    std::filesystem::current_path(repo_root);
    const auto hero_yaml = repo_root / "configs/hero.yaml";

    test_default_and_other_robot_configs(repo_root);
    test_invalid_inputs(hero_yaml);
    test_threshold_tuning_and_all_decode_paths(hero_yaml);
    test_nms_iou_independence(hero_yaml);

    std::filesystem::current_path(prev_cwd);
    std::cout << "hero_yolov5_confidence_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
