#include "tasks/auto_aim/yolos/noe_engine.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "tools/logger.hpp"

namespace auto_aim
{

struct NoeApiTable
{
  void * lib = nullptr;
  decltype(&noe_init_context) init_context = nullptr;
  decltype(&noe_deinit_context) deinit_context = nullptr;
  decltype(&noe_get_error_message) get_error_message = nullptr;
  decltype(&noe_get_target) get_target = nullptr;
  decltype(&noe_load_graph) load_graph = nullptr;
  decltype(&noe_unload_graph) unload_graph = nullptr;
  decltype(&noe_get_tensor_count) get_tensor_count = nullptr;
  decltype(&noe_get_tensor_descriptor) get_tensor_descriptor = nullptr;
  decltype(&noe_create_job) create_job = nullptr;
  decltype(&noe_clean_job) clean_job = nullptr;
  decltype(&noe_load_tensor) load_tensor = nullptr;
  decltype(&noe_job_infer_sync) job_infer_sync = nullptr;
  decltype(&noe_get_tensor) get_tensor = nullptr;

  void open()
  {
    const char * paths[] = {
      "/usr/share/cix/lib/libnoe.so",
      "/usr/share/cix/lib/libnoe.so.0",
      "libnoe.so",
    };
    for (const char * p : paths) {
      lib = dlopen(p, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
      if (lib != nullptr) break;
    }
    if (lib == nullptr) {
      const char * err = dlerror();
      throw std::runtime_error(
        std::string("[Zhouyi NPU] dlopen(libnoe.so) failed: ") + (err ? err : "unknown"));
    }

    auto sym = [&](auto & fn_ptr, const char * name) {
      fn_ptr = reinterpret_cast<std::decay_t<decltype(fn_ptr)>>(dlsym(lib, name));
      if (fn_ptr == nullptr) {
        throw std::runtime_error(std::string("[Zhouyi NPU] Missing symbol in libnoe.so: ") + name);
      }
    };

    sym(init_context, "noe_init_context");
    sym(deinit_context, "noe_deinit_context");
    sym(get_error_message, "noe_get_error_message");
    sym(get_target, "noe_get_target");
    sym(load_graph, "noe_load_graph");
    sym(unload_graph, "noe_unload_graph");
    sym(get_tensor_count, "noe_get_tensor_count");
    sym(get_tensor_descriptor, "noe_get_tensor_descriptor");
    sym(create_job, "noe_create_job");
    sym(clean_job, "noe_clean_job");
    sym(load_tensor, "noe_load_tensor");
    sym(job_infer_sync, "noe_job_infer_sync");
    sym(get_tensor, "noe_get_tensor");
  }
};

struct NoeContextHolder
{
  NoeApiTable api;
  context_handler_t * ctx = nullptr;
  std::mutex global_mutex;

  NoeContextHolder()
  {
    api.open();
    noe_status_t st = api.init_context(&ctx);
    if (st != NOE_STATUS_SUCCESS || ctx == nullptr) {
      throw std::runtime_error(
        "Zhouyi NPU noe_init_context(/dev/aipu) failed, status=" + std::to_string(static_cast<int>(st)));
    }
    char target[64] = {0};
    if (api.get_target(ctx, target) == NOE_STATUS_SUCCESS) {
      tools::logger()->info("[Zhouyi NPU] Initialized NOE context, target={}", target);
    }
  }

  ~NoeContextHolder()
  {
    if (ctx != nullptr && api.deinit_context != nullptr) {
      (void)api.deinit_context(ctx);
      ctx = nullptr;
    }
    // Intentionally keep libnoe.so loaded until process exit to avoid C++ static destructor order races.
  }

  static std::shared_ptr<NoeContextHolder> instance()
  {
    static std::mutex m;
    static std::weak_ptr<NoeContextHolder> wp;
    std::lock_guard<std::mutex> lock(m);
    auto sp = wp.lock();
    if (!sp) {
      sp = std::make_shared<NoeContextHolder>();
      wp = sp;
    }
    return sp;
  }
};

NoeEngine::NoeEngine(const std::string & model_path, bool input_nhwc)
{
  load(model_path, input_nhwc);
}

NoeEngine::~NoeEngine()
{
  cleanup();
}

void NoeEngine::cleanup()
{
  if (!loaded_ || !ctx_holder_ || !ctx_holder_->ctx) return;
  std::lock_guard<std::mutex> glock(ctx_holder_->global_mutex);
  if (has_job_) {
    (void)ctx_holder_->api.clean_job(ctx_holder_->ctx, job_id_);
    has_job_ = false;
    job_id_ = 0;
  }
  (void)ctx_holder_->api.unload_graph(ctx_holder_->ctx, graph_id_);
  graph_id_ = 0;
  loaded_ = false;
}

std::string NoeEngine::resolve_cix_path(const std::string & configured_path)
{
  namespace fs = std::filesystem;
  fs::path p(configured_path);
  if (p.extension() == ".cix") {
    if (!fs::exists(p)) {
      throw std::runtime_error("CIX NPU model file not found: " + p.string());
    }
    return p.string();
  }
  fs::path cix_p = p;
  cix_p.replace_extension(".cix");
  if (fs::exists(cix_p)) {
    tools::logger()->info(
      "[Zhouyi NPU] Auto-resolved model path '{}' -> '{}'", configured_path, cix_p.string());
    return cix_p.string();
  }
  throw std::runtime_error(
    "Zhouyi NPU requires a .cix model (configured '" + configured_path +
    "', checked '" + cix_p.string() + "' - not found)");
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
      throw std::runtime_error("Unsupported NOE tensor data_type: " + std::to_string(static_cast<int>(dt)));
  }
}

void NoeEngine::load(const std::string & model_path, bool input_nhwc)
{
  cleanup();
  input_nhwc_ = input_nhwc;
  const std::string cix_path = resolve_cix_path(model_path);

  ctx_holder_ = NoeContextHolder::instance();
  context_handler_t * ctx = ctx_holder_->ctx;
  const auto & api = ctx_holder_->api;

  auto check = [&](noe_status_t st, const char * step) {
    if (st != NOE_STATUS_SUCCESS) {
      const char * msg = nullptr;
      (void)api.get_error_message(ctx, st, &msg);
      throw std::runtime_error(
        std::string("[Zhouyi NPU] ") + step + " failed (" + std::to_string(static_cast<int>(st)) +
        "): " + (msg ? msg : "unknown") + " [model=" + cix_path + "]");
    }
  };

  std::lock_guard<std::mutex> glock(ctx_holder_->global_mutex);
  check(api.load_graph(ctx, cix_path.c_str(), &graph_id_, nullptr), "noe_load_graph");

  uint32_t in_cnt = 0, out_cnt = 0;
  check(api.get_tensor_count(ctx, graph_id_, NOE_TENSOR_TYPE_INPUT, &in_cnt), "noe_get_tensor_count(IN)");
  check(api.get_tensor_count(ctx, graph_id_, NOE_TENSOR_TYPE_OUTPUT, &out_cnt), "noe_get_tensor_count(OUT)");
  if (in_cnt == 0 || out_cnt == 0) {
    (void)api.unload_graph(ctx, graph_id_);
    throw std::runtime_error("[Zhouyi NPU] Invalid tensor counts in graph: " + cix_path);
  }

  in_descs_.resize(in_cnt);
  for (uint32_t i = 0; i < in_cnt; ++i) {
    check(api.get_tensor_descriptor(ctx, graph_id_, NOE_TENSOR_TYPE_INPUT, i, &in_descs_[i]),
          "noe_get_tensor_descriptor(IN)");
  }

  out_descs_.resize(out_cnt);
  out_bufs_.resize(out_cnt);
  for (uint32_t i = 0; i < out_cnt; ++i) {
    check(api.get_tensor_descriptor(ctx, graph_id_, NOE_TENSOR_TYPE_OUTPUT, i, &out_descs_[i]),
          "noe_get_tensor_descriptor(OUT)");
    out_bufs_[i].resize(out_descs_[i].size);
  }

  in_buf_.resize(in_descs_[0].size);
  build_input_lut();

  job_config_npu_t j_npu{};
  job_config_t j_cfg{};
  j_cfg.conf_j_npu = &j_npu;
  check(api.create_job(ctx, graph_id_, &job_id_, &j_cfg), "noe_create_job");
  has_job_ = true;
  loaded_ = true;

  tools::logger()->info(
    "[Zhouyi NPU] Loaded '{}' (inputs={}, outputs={}, in0_bytes={}, in0_scale={:.6f}, in0_zp={})",
    cix_path, in_cnt, out_cnt, in_descs_[0].size, in_descs_[0].scale, in_descs_[0].zero_point);
}

void NoeEngine::build_input_lut()
{
  const float scale = in_descs_[0].scale;
  const int32_t zp = in_descs_[0].zero_point;
  for (int v = 0; v < 256; ++v) {
    const float norm = static_cast<float>(v) * (1.0f / 255.0f);
    const int32_t q = static_cast<int32_t>(std::lround(norm * scale - static_cast<float>(zp)));
    lut_s8_[v] = static_cast<int8_t>(std::clamp(q, -128, 127));
    lut_u8_[v] = static_cast<uint8_t>(std::clamp(q, 0, 255));
    lut_s16_[v] = static_cast<int16_t>(std::clamp(q, -32768, 32767));
    lut_u16_[v] = static_cast<uint16_t>(std::clamp(q, 0, 65535));
  }
}

void NoeEngine::pack_bgr_to_input(const cv::Mat & bgr_img)
{
  const int pixels = bgr_img.rows * bgr_img.cols;
  const size_t elem_bytes = dtype_size(in_descs_[0].data_type);
  if (static_cast<size_t>(pixels) * 3 * elem_bytes != in_buf_.size()) {
    throw std::runtime_error(
      "[Zhouyi NPU] Input image size mismatch: got " + std::to_string(bgr_img.cols) + "x" +
      std::to_string(bgr_img.rows) + ", expected bytes=" + std::to_string(in_buf_.size()));
  }

  cv::Mat cont = bgr_img.isContinuous() ? bgr_img : bgr_img.clone();
  const uint8_t * src = cont.ptr<uint8_t>();
  const auto dt = in_descs_[0].data_type;

  if (dt == NOE_DATA_TYPE_S8) {
    auto * dst = reinterpret_cast<int8_t *>(in_buf_.data());
    if (input_nhwc_) {
      for (int i = 0; i < pixels; ++i) {
        dst[3 * i + 0] = lut_s8_[src[3 * i + 2]];
        dst[3 * i + 1] = lut_s8_[src[3 * i + 1]];
        dst[3 * i + 2] = lut_s8_[src[3 * i + 0]];
      }
    } else {
      int8_t * r_plane = dst;
      int8_t * g_plane = dst + pixels;
      int8_t * b_plane = dst + 2 * pixels;
      for (int i = 0; i < pixels; ++i) {
        r_plane[i] = lut_s8_[src[3 * i + 2]];
        g_plane[i] = lut_s8_[src[3 * i + 1]];
        b_plane[i] = lut_s8_[src[3 * i + 0]];
      }
    }
  } else if (dt == NOE_DATA_TYPE_U8) {
    auto * dst = in_buf_.data();
    if (input_nhwc_) {
      for (int i = 0; i < pixels; ++i) {
        dst[3 * i + 0] = lut_u8_[src[3 * i + 2]];
        dst[3 * i + 1] = lut_u8_[src[3 * i + 1]];
        dst[3 * i + 2] = lut_u8_[src[3 * i + 0]];
      }
    } else {
      uint8_t * r_plane = dst;
      uint8_t * g_plane = dst + pixels;
      uint8_t * b_plane = dst + 2 * pixels;
      for (int i = 0; i < pixels; ++i) {
        r_plane[i] = lut_u8_[src[3 * i + 2]];
        g_plane[i] = lut_u8_[src[3 * i + 1]];
        b_plane[i] = lut_u8_[src[3 * i + 0]];
      }
    }
  } else if (dt == NOE_DATA_TYPE_S16) {
    auto * dst = reinterpret_cast<int16_t *>(in_buf_.data());
    for (int i = 0; i < pixels; ++i) {
      if (input_nhwc_) {
        dst[3 * i + 0] = lut_s16_[src[3 * i + 2]];
        dst[3 * i + 1] = lut_s16_[src[3 * i + 1]];
        dst[3 * i + 2] = lut_s16_[src[3 * i + 0]];
      } else {
        dst[i] = lut_s16_[src[3 * i + 2]];
        dst[pixels + i] = lut_s16_[src[3 * i + 1]];
        dst[2 * pixels + i] = lut_s16_[src[3 * i + 0]];
      }
    }
  } else if (dt == NOE_DATA_TYPE_U16) {
    auto * dst = reinterpret_cast<uint16_t *>(in_buf_.data());
    for (int i = 0; i < pixels; ++i) {
      if (input_nhwc_) {
        dst[3 * i + 0] = lut_u16_[src[3 * i + 2]];
        dst[3 * i + 1] = lut_u16_[src[3 * i + 1]];
        dst[3 * i + 2] = lut_u16_[src[3 * i + 0]];
      } else {
        dst[i] = lut_u16_[src[3 * i + 2]];
        dst[pixels + i] = lut_u16_[src[3 * i + 1]];
        dst[2 * pixels + i] = lut_u16_[src[3 * i + 0]];
      }
    }
  } else {
    throw std::runtime_error("[Zhouyi NPU] Unsupported input tensor dtype");
  }
}

void NoeEngine::infer_bgr(const cv::Mat & bgr_img)
{
  if (!loaded_) throw std::runtime_error("[Zhouyi NPU] NoeEngine::infer_bgr called before load()");
  std::lock_guard<std::mutex> lock(infer_mutex_);
  pack_bgr_to_input(bgr_img);

  context_handler_t * ctx = ctx_holder_->ctx;
  const auto & api = ctx_holder_->api;

  noe_status_t st = api.load_tensor(ctx, job_id_, 0, in_buf_.data());
  if (st != NOE_STATUS_SUCCESS) {
    throw std::runtime_error("[Zhouyi NPU] noe_load_tensor failed: " + std::to_string(static_cast<int>(st)));
  }

  st = api.job_infer_sync(ctx, job_id_, -1);
  if (st != NOE_STATUS_SUCCESS) {
    const char * msg = nullptr;
    (void)api.get_error_message(ctx, st, &msg);
    throw std::runtime_error(
      std::string("[Zhouyi NPU] noe_job_infer_sync failed: ") + (msg ? msg : "unknown"));
  }

  for (uint32_t j = 0; j < out_descs_.size(); ++j) {
    st = api.get_tensor(ctx, job_id_, NOE_TENSOR_TYPE_OUTPUT, j, out_bufs_[j].data());
    if (st != NOE_STATUS_SUCCESS) {
      throw std::runtime_error("[Zhouyi NPU] noe_get_tensor failed on output " + std::to_string(j));
    }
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
  const float inv_scale = 1.0f / desc.scale;
  const float zp = static_cast<float>(desc.zero_point);

  switch (desc.data_type) {
    case NOE_DATA_TYPE_S8: {
      const auto * p = reinterpret_cast<const int8_t *>(raw.data());
      for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(p[i]) + zp) * inv_scale;
      break;
    }
    case NOE_DATA_TYPE_U8: {
      const auto * p = raw.data();
      for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(p[i]) + zp) * inv_scale;
      break;
    }
    case NOE_DATA_TYPE_S16: {
      const auto * p = reinterpret_cast<const int16_t *>(raw.data());
      for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(p[i]) + zp) * inv_scale;
      break;
    }
    case NOE_DATA_TYPE_U16: {
      const auto * p = reinterpret_cast<const uint16_t *>(raw.data());
      for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(p[i]) + zp) * inv_scale;
      break;
    }
    case NOE_DATA_TYPE_S32: {
      const auto * p = reinterpret_cast<const int32_t *>(raw.data());
      for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(p[i]) + zp) * inv_scale;
      break;
    }
    case NOE_DATA_TYPE_F32: {
      std::memcpy(dst.data(), raw.data(), n * sizeof(float));
      break;
    }
    case NOE_DATA_TYPE_F16: {
      cv::Mat fp16(1, static_cast<int>(n), CV_16F, const_cast<uint8_t *>(raw.data()));
      cv::Mat fp32(1, static_cast<int>(n), CV_32F, dst.data());
      fp16.convertTo(fp32, CV_32F);
      break;
    }
    default:
      throw std::runtime_error("[Zhouyi NPU] Unsupported output dtype for dequantization");
  }
}

}  // namespace auto_aim
