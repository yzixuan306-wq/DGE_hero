#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "simulation/inference/yolov5.hpp"
#include "simulation/inference/yolov8.hpp"
#include "simulation/runtime.hpp"
#include "simulation/talos_client.hpp"
#include "tasks/hero/camera_read_policy.hpp"
#include "tools/exiter.hpp"

using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace
{

void require(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("FAIL: " + msg);
  }
}

class TestWatchdog
{
public:
  explicit TestWatchdog(std::chrono::seconds timeout)
  : thread_([this, timeout] {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!cv_.wait_for(lock, timeout, [this] { return done_; })) {
        std::cerr << "FAIL: hero_sim_fix_test timed out after " << timeout.count() << "s\n";
        std::cerr.flush();
        std::_Exit(2);
      }
    })
  {
  }

  ~TestWatchdog()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      done_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool done_ = false;
  std::thread thread_;
};

template <class T>
void put_wire(uint8_t * p, const T & t)
{
  std::memcpy(p, &t, sizeof(t));
}

template <class T>
void publish_wire(uint8_t * p, const T & t)
{
  const auto i = p[1];
  put_wire(p + 64 + i * sizeof(T), t);
  p[1] = __atomic_exchange_n(p, uint8_t(i | 0x80), __ATOMIC_ACQ_REL) & 3;
}

struct IsolatedTalosFixture
{
  std::string prefix = "/tmp/dge_hero_sim_fix_test_" + std::to_string(getpid());
  uint8_t * meta = nullptr;
  uint8_t * pixels = nullptr;

  IsolatedTalosFixture()
  {
    auto map = [&](const std::string & file, size_t n) {
      int fd = open(file.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
      require(fd >= 0 && ftruncate(fd, static_cast<off_t>(n)) == 0, "Failed to create Talos fixture");
      auto p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      close(fd);
      require(p != MAP_FAILED, "Failed to mmap Talos fixture");
      return static_cast<uint8_t *>(p);
    };
    meta = map(prefix + "_meta", simulation::wire::meta_bytes);
    pixels = map(prefix + "_image_pool", simulation::wire::pool_bytes);
    const auto epoch = simulation::TalosClient::now_ns();
    put_wire(meta, simulation::wire::magic);
    put_wire(meta + 4, simulation::wire::version);
    put_wire(meta + 8, epoch);
    put_wire(meta + 24, uint32_t(1440));
    put_wire(meta + 28, uint32_t(1080));
    put_wire(meta + 32, uint32_t(0x4F505431));
    for (auto offset : {
           simulation::wire::image, simulation::wire::command, simulation::wire::poses,
           simulation::wire::poses + 256, simulation::wire::poses + 512,
           simulation::wire::poses + 768}) {
      meta[offset] = 1;
      meta[offset + 1] = 0;
      meta[offset + 2] = 2;
    }
    simulation::wire::Camera cam{};
    cam.fx = cam.fy = 1000.0;
    cam.cx = 720.0;
    cam.cy = 540.0;
    cam.width = 1440;
    cam.height = 1080;
    put_wire(meta + simulation::wire::camera, cam);
    heartbeat();
  }

  ~IsolatedTalosFixture()
  {
    if (meta) munmap(meta, simulation::wire::meta_bytes);
    if (pixels) munmap(pixels, simulation::wire::pool_bytes);
    std::error_code ec;
    fs::remove(prefix + "_meta", ec);
    fs::remove(prefix + "_image_pool", ec);
  }

  void heartbeat()
  {
    const auto now = simulation::TalosClient::now_ns();
    put_wire(meta + 16, now);
    put_wire(meta + simulation::wire::runtime, now);
    meta[simulation::wire::runtime + 8] = 1;
  }

  void publish_frame(uint64_t seq, uint8_t r, uint8_t g, uint8_t b, uint64_t ts_ns = 0)
  {
    heartbeat();
    const uint64_t ts = ts_ns ? ts_ns : simulation::TalosClient::now_ns();
    for (int i = 0; i < 4; ++i) {
      simulation::wire::Pose p{};
      p.seq = seq;
      p.timestamp_ns = ts;
      p.quaternion[0] = 1.0f;
      if (i == 3) {
        p.quaternion[0] = 0.5f;
        p.quaternion[1] = -0.5f;
        p.quaternion[2] = 0.5f;
        p.quaternion[3] = -0.5f;
        p.position[0] = 0.1f;
      }
      publish_wire(meta + simulation::wire::poses + i * 256, p);
    }
    pixels[0] = r;
    pixels[1] = g;
    pixels[2] = b;
    simulation::wire::Image img{};
    img.seq = seq;
    img.timestamp_ns = ts;
    img.width = 1440;
    img.height = 1080;
    publish_wire(meta + simulation::wire::image, img);
  }
};

fs::path write_temp_sim_config(
  const fs::path & base_yaml, const std::string & tag, const std::string & ipc_prefix,
  const std::optional<std::string> & score_line, const std::optional<std::string> & min_conf_line)
{
  auto node = YAML::LoadFile(base_yaml.string());
  if (!ipc_prefix.empty()) {
    node["simulation"]["ipc"] = ipc_prefix;
    node["simulation"]["udp"] = 0;
    node["simulation"]["overlay_udp"] = 0;
    node["simulation"]["image_hz"] = 0.0;
    node["simulation"]["jsonl"] = "";
  }
  if (score_line.has_value()) {
    node.remove("score_threshold");
  }
  if (min_conf_line.has_value()) {
    node.remove("min_confidence");
  }
  const auto out = fs::temp_directory_path() / ("hero_sim_fix_test_" + tag + ".yaml");
  std::ofstream ofs(out);
  ofs << node << "\n";
  if (score_line.has_value() && !score_line->empty()) {
    ofs << *score_line << "\n";
  }
  if (min_conf_line.has_value() && !min_conf_line->empty()) {
    ofs << *min_conf_line << "\n";
  }
  return out;
}

cv::Mat make_armor_scene(
  const std::vector<std::pair<cv::Point, std::string>> & placements)
{
  cv::Mat bgr = cv::Mat::zeros(640, 640, CV_8UC3);
  for (const auto & [tl, digit] : placements) {
    // Draw a crisp white digit centered inside the extended pattern ROI extracted by YOLOV8::get_pattern.
    cv::putText(
      bgr, digit, cv::Point(tl.x + 18, tl.y + 82), cv::FONT_HERSHEY_SIMPLEX, 2.7,
      cv::Scalar(255, 255, 255), 8, cv::LINE_AA);
  }
  return bgr;
}

cv::Mat make_yolov8_output(
  const std::vector<std::tuple<float, float, float, float, float>> & dets)
{
  // YOLOV8::parse expects (14, N) and transposes to (N, 14):
  // rows 0..3: cx, cy, w, h (in 416-scaled coordinates)
  // rows 4..5: class scores (class 0 = blue, class 1 = red)
  // rows 6..13: 4 keypoints (x0,y0, x1,y1, x2,y2, x3,y3) representing lightbar endpoints
  const int n = static_cast<int>(dets.size());
  cv::Mat out = cv::Mat::zeros(14, n, CV_32F);
  constexpr float scale = 416.0f / 640.0f;
  for (int i = 0; i < n; ++i) {
    const auto [x, y, w, h, score] = dets[i];
    // get_pattern extends lightbar height by 1.125 on each side (total height = 2.25 * lb_len).
    // Choose lightbar endpoints so the extended pattern ROI covers [x, x+w] x [y, y+h].
    const float lb_top = y + h * 0.28f;
    const float lb_bot = y + h * 0.72f;
    out.at<float>(0, i) = (x + 0.5f * w) * scale;
    out.at<float>(1, i) = (y + 0.5f * h) * scale;
    out.at<float>(2, i) = w * scale;
    out.at<float>(3, i) = h * scale;
    out.at<float>(4, i) = score;  // blue
    out.at<float>(5, i) = 0.0f;
    // Keypoints: TL, TR, BR, BL
    out.at<float>(6, i) = x * scale;
    out.at<float>(7, i) = lb_top * scale;
    out.at<float>(8, i) = (x + w) * scale;
    out.at<float>(9, i) = lb_top * scale;
    out.at<float>(10, i) = (x + w) * scale;
    out.at<float>(11, i) = lb_bot * scale;
    out.at<float>(12, i) = x * scale;
    out.at<float>(13, i) = lb_bot * scale;
  }
  return out;
}

void test_sim_camera_stream_pause_invalidation_recovery_and_exit(const fs::path & hero_sim_yaml)
{
  IsolatedTalosFixture fixture;
  const auto cfg = write_temp_sim_config(
    hero_sim_yaml, "cam_stream", fixture.prefix, std::nullopt, std::nullopt);
  simulation::Board board(cfg.string());
  fs::remove(cfg);
  simulation::Camera camera(board);

  constexpr double kMaxAge = 0.1;  // 100ms, matching configs/hero_sim.yaml

  // 1. Startup no-frame: bounded wait returns false with empty image & zero timestamp, invalidates immediately.
  cv::Mat img(16, 16, CV_8UC3, cv::Scalar(7, 8, 9));
  std::chrono::steady_clock::time_point ts = std::chrono::steady_clock::now();
  const auto t_start = std::chrono::steady_clock::now();
  const bool got0 = camera.read(img, ts, 35ms);
  const auto dt0 =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_start)
      .count();
  require(!got0 && img.empty(), "Startup no-frame must return false and clear img");
  require(ts == std::chrono::steady_clock::time_point{}, "Startup no-frame must clear timestamp");
  require(dt0 >= 25 && dt0 < 250, "Startup bounded read must wait without busy-spin");
  require(
    hero::classify_empty_camera_read(false, std::nullopt, std::chrono::steady_clock::now(), kMaxAge) ==
      hero::EmptyReadAction::kInvalidate,
    "Startup no-frame must invalidate immediately");

  // 2. Normal frame read + no duplicate consumption + no stale reuse.
  fixture.publish_frame(1, 10, 20, 30);
  require(camera.read(img, ts, 50ms), "Normal frame 1 read failed");
  require(!img.empty() && img.at<cv::Vec3b>(0, 0) == cv::Vec3b(30, 20, 10), "Frame 1 RGB->BGR mismatch");
  require(ts != std::chrono::steady_clock::time_point{}, "Frame 1 capture_time must be set");

  // Immediate second read with no new publish must NOT duplicate-consume or keep old img/ts.
  require(!camera.read(img, ts, 25ms), "Empty poll must not duplicate-consume frame 1");
  require(img.empty() && ts == std::chrono::steady_clock::time_point{}, "Empty poll must clear img & ts");

  // 3. Brief 70ms pause (> 50ms poll timeout, <= 100ms max_frame_age): no tracker reset / no invalidation.
  fixture.publish_frame(2, 40, 50, 60);
  std::optional<std::chrono::steady_clock::time_point> last_valid;
  require(camera.read(img, ts, 50ms), "Frame 2 read failed");
  last_valid = ts;
  const auto saved_ts = *last_valid;

  std::thread brief_pause_producer([&] {
    std::this_thread::sleep_for(70ms);
    fixture.publish_frame(3, 70, 80, 90);
  });

  int empty_waits = 0;
  int invalidations = 0;
  bool got_frame3 = false;
  const auto brief_deadline = std::chrono::steady_clock::now() + 400ms;
  while (!got_frame3 && std::chrono::steady_clock::now() < brief_deadline) {
    const auto read_start = std::chrono::steady_clock::now();
    const auto timeout = hero::next_camera_read_timeout(last_valid, read_start, kMaxAge);
    if (!camera.read(img, ts, timeout) || img.empty()) {
      const auto now = std::chrono::steady_clock::now();
      const auto action = hero::classify_empty_camera_read(false, last_valid, now, kMaxAge);
      if (action == hero::EmptyReadAction::kWait) {
        ++empty_waits;
        require(*last_valid == saved_ts, "Brief pause wait must not refresh old capture_time");
      } else if (action == hero::EmptyReadAction::kInvalidate) {
        ++invalidations;
        last_valid.reset();
      }
      continue;
    }
    got_frame3 = true;
    last_valid = ts;
  }
  brief_pause_producer.join();

  require(got_frame3, "Must recover frame 3 after 70ms pause");
  require(img.at<cv::Vec3b>(0, 0) == cv::Vec3b(90, 80, 70), "Recovered frame 3 pixel mismatch");
  require(empty_waits >= 1, "70ms pause should traverse at least one 50ms empty wait");
  require(invalidations == 0, "70ms pause within 100ms max_frame_age must not invalidate/reset tracker");

  // 4. Sustained stream loss (> 100ms max_frame_age) -> timely invalidation -> later recovery.
  bool invalidated = false;
  const auto loss_start = std::chrono::steady_clock::now();
  while (!invalidated && std::chrono::steady_clock::now() - loss_start < 400ms) {
    const auto read_start = std::chrono::steady_clock::now();
    const auto timeout = hero::next_camera_read_timeout(last_valid, read_start, kMaxAge);
    if (!camera.read(img, ts, timeout) || img.empty()) {
      const auto now = std::chrono::steady_clock::now();
      if (hero::classify_empty_camera_read(false, last_valid, now, kMaxAge) ==
          hero::EmptyReadAction::kInvalidate) {
        invalidated = true;
        last_valid.reset();
      }
    }
  }
  const auto loss_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - loss_start)
      .count();
  require(invalidated, "Sustained stream loss must invalidate past max_frame_age");
  require(loss_ms < 250, "Sustained stream loss invalidation must be timely without extending validity");

  // Recover after sustained loss.
  fixture.publish_frame(4, 111, 122, 133);
  require(camera.read(img, ts, 50ms), "Must recover frame 4 after sustained stream loss");
  require(img.at<cv::Vec3b>(0, 0) == cv::Vec3b(133, 122, 111), "Frame 4 pixel mismatch");

  // 5. Concurrent camera.stop() interrupts a blocked Camera::read promptly.
  std::atomic<bool> reader_done{false};
  std::thread reader([&] {
    cv::Mat rimg;
    std::chrono::steady_clock::time_point rts;
    require(!camera.read(rimg, rts, 500ms) && rimg.empty(), "stop() must interrupt simulation::Camera::read");
    reader_done.store(true, std::memory_order_release);
  });
  std::this_thread::sleep_for(15ms);
  require(!reader_done.load(std::memory_order_acquire), "Reader should be waiting before stop()");
  const auto stop_t0 = std::chrono::steady_clock::now();
  camera.stop();
  reader.join();
  const auto stop_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - stop_t0)
      .count();
  require(reader_done.load(std::memory_order_acquire) && stop_ms < 100, "Camera::stop must wake reader promptly");
}

void test_sim_camera_cross_thread_sigint(const fs::path & hero_sim_yaml)
{
  IsolatedTalosFixture fixture;
  const auto cfg = write_temp_sim_config(
    hero_sim_yaml, "cam_sigint", fixture.prefix, std::nullopt, std::nullopt);
  simulation::Board board(cfg.string());
  fs::remove(cfg);
  simulation::Camera camera(board);

  tools::Exiter exiter;
  require(!exiter.exit(), "Exiter must start false before simulation SIGINT test");

  sigset_t sigint_set;
  sigemptyset(&sigint_set);
  sigaddset(&sigint_set, SIGINT);
  sigset_t prev_mask;
  require(pthread_sigmask(SIG_BLOCK, &sigint_set, &prev_mask) == 0, "Failed to block SIGINT on main");
  struct MaskGuard
  {
    sigset_t old_mask;
    ~MaskGuard() { (void)pthread_sigmask(SIG_SETMASK, &old_mask, nullptr); }
  } mask_guard{prev_mask};

  std::atomic<bool> receiver_stop{false};
  std::promise<pthread_t> tid_promise;
  auto tid_future = tid_promise.get_future();
  std::thread sig_receiver([&] {
    sigset_t unblock_set;
    sigemptyset(&unblock_set);
    sigaddset(&unblock_set, SIGINT);
    (void)pthread_sigmask(SIG_UNBLOCK, &unblock_set, nullptr);
    tid_promise.set_value(pthread_self());
    while (!receiver_stop.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(5ms);
    }
  });
  const pthread_t receiver_tid = tid_future.get();
  require(!pthread_equal(receiver_tid, pthread_self()), "Receiver must be a distinct thread");

  std::atomic<int> pre_sig_polls{0};
  std::atomic<bool> sig_sent{false};
  std::chrono::steady_clock::time_point sig_time{};
  std::thread trigger([&] {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (pre_sig_polls.load(std::memory_order_acquire) < 1) {
      if (std::chrono::steady_clock::now() > deadline) return;
      std::this_thread::sleep_for(5ms);
    }
    sig_time = std::chrono::steady_clock::now();
    sig_sent.store(true, std::memory_order_release);
    (void)pthread_kill(receiver_tid, SIGINT);
  });

  const auto loop_deadline = std::chrono::steady_clock::now() + 2s;
  while (!exiter.exit()) {
    require(std::chrono::steady_clock::now() < loop_deadline, "Simulation SIGINT wait timed out");
    cv::Mat img;
    std::chrono::steady_clock::time_point ts;
    if (!camera.read(img, ts, 30ms) || img.empty()) {
      if (!sig_sent.load(std::memory_order_acquire)) {
        require(!exiter.exit(), "Exiter must stay false before SIGINT");
        pre_sig_polls.fetch_add(1, std::memory_order_release);
      }
      if (hero::classify_empty_camera_read(
            exiter.exit(), std::nullopt, std::chrono::steady_clock::now(), 0.1) ==
          hero::EmptyReadAction::kExit) {
        break;
      }
    }
  }
  const auto exit_time = std::chrono::steady_clock::now();
  trigger.join();
  receiver_stop.store(true, std::memory_order_release);
  sig_receiver.join();

  require(sig_sent.load(std::memory_order_acquire) && pre_sig_polls.load() >= 1, "Pre-signal poll required");
  require(exiter.exit(), "Cross-thread SIGINT must flip Exiter");
  const auto resp_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(exit_time - sig_time).count();
  require(resp_ms < 250, "Simulation camera loop must exit promptly on cross-thread SIGINT");
}

void test_sim_yolov5(const fs::path & config)
{
  auto_aim::SimYOLOv5 model(config.string(), false);
  cv::Mat frame = cv::Mat::zeros(1080, 1440, CV_8UC3);
  require(model.detect(frame, 0).empty(), "OpenVINO YOLOv5 blank frame");

  // The IR emits TL, BL, BR, TR and independent objectness, color and number logits.
  cv::Mat rows = cv::Mat::zeros(4, 22, CV_32F);
  auto candidate = [&](int i, float x, float logit, int color, int number) {
    float * r = rows.ptr<float>(i);
    r[0] = r[2] = x;
    r[4] = r[6] = x + 60;
    r[1] = r[7] = 100;
    r[3] = r[5] = 120;
    r[8] = logit;
    r[9 + color] = r[13 + number] = 5;
  };
  candidate(0, 100, 3, 0, 1);
  candidate(1, 101, 2, 0, 1);  // overlapping duplicate
  candidate(2, 250, 2, 1, 3);
  candidate(3, 400, 0.8f, 0, 3);  // sigmoid(0.8) < 0.70
  const auto result = model.postprocess(0.5, rows, frame, 1);
  require(result.size() == 2, "YOLOv5 objectness threshold and NMS");
  const auto & hero = result.front();
  require(hero.color == auto_aim::blue && hero.name == auto_aim::one &&
          hero.type == auto_aim::big && hero.confidence > 0.95, "Blue hero must be a large plate");
  require(hero.points == std::vector<cv::Point2f>{{200,200}, {320,200}, {320,240}, {200,240}},
          "YOLOv5 must restore full resolution TL, TR, BR, BL");
  const auto & infantry = result.back();
  require(infantry.color == auto_aim::red && infantry.name == auto_aim::three &&
          infantry.type == auto_aim::small, "Red infantry classification");
}

void test_sim_yolov8_confidence_config(const fs::path & repo_root)
{
  const auto hero_sim_yaml = repo_root / "configs/hero_sim.yaml";
  constexpr double kScale = 416.0 / 640.0;

  // High-confidence digit '5' (~0.996 in tiny_resnet.onnx) for detector threshold tests.
  const cv::Mat scene_5 = make_armor_scene({{{100, 100}, "5"}});
  // Medium-high digit '3' (~0.836 in tiny_resnet.onnx) for classifier independence tests.
  const cv::Mat scene_3 = make_armor_scene({{{100, 100}, "3"}});
  // Two disjoint digits for NMS IoU independence test.
  const cv::Mat scene_two = make_armor_scene({{{80, 100}, "5"}, {{340, 100}, "5"}});

  // 1. Default configs/hero_sim.yaml preserves 0.70 detector threshold, 0.65 classifier, 0.30 NMS IoU.
  {
    auto_aim::YOLOV8 default_model(hero_sim_yaml.string(), false);
    require(
      std::abs(default_model.score_threshold() - 0.70f) < 1e-6f,
      "Default hero_sim.yaml score_threshold must be 0.70");
    require(
      std::abs(default_model.min_confidence() - 0.65) < 1e-6,
      "Default hero_sim.yaml min_confidence (classifier) must remain 0.65");
    require(
      std::abs(default_model.nms_threshold() - 0.30f) < 1e-6f,
      "Default NMS IoU threshold must remain 0.30");

    cv::Mat out_below = make_yolov8_output({{100, 100, 100, 100, 0.69f}});
    cv::Mat out_exact = make_yolov8_output({{100, 100, 100, 100, 0.70f}});
    cv::Mat out_above = make_yolov8_output({{100, 100, 100, 100, 0.71f}});
    require(default_model.postprocess(kScale, out_below, scene_5, 0).empty(), "Default must reject 0.69");
    require(default_model.postprocess(kScale, out_exact, scene_5, 0).empty(), "Default must reject exact 0.70");
    require(default_model.postprocess(kScale, out_above, scene_5, 0).size() == 1, "Default must accept 0.71");

    // Exercise actual OpenVINO YOLOv8 inference path on a blank 1440x1080 frame.
    cv::Mat blank(1080, 1440, CV_8UC3, cv::Scalar(0, 0, 0));
    require(default_model.detect(blank, 0).empty(), "Blank image on real OpenVINO YOLOv8 must yield 0 detections");
  }

  // 2. Omitting score_threshold keeps backwards-compatible default 0.70.
  {
    const auto cfg = write_temp_sim_config(hero_sim_yaml, "omit_score", "", "", std::nullopt);
    auto_aim::YOLOV8 model(cfg.string(), false);
    fs::remove(cfg);
    require(std::abs(model.score_threshold() - 0.70f) < 1e-6f, "Omitted score_threshold must default to 0.70");
  }

  // 3. Lowering & raising score_threshold (0.35, 0.50, 0.85) + exact boundary + NMS IoU independence.
  for (float thresh : {0.35f, 0.50f, 0.85f}) {
    const auto cfg = write_temp_sim_config(
      hero_sim_yaml, "thresh_" + std::to_string(static_cast<int>(thresh * 100)), "",
      "score_threshold: " + std::to_string(thresh), std::nullopt);
    auto_aim::YOLOV8 model(cfg.string(), false);
    fs::remove(cfg);

    require(std::abs(model.score_threshold() - thresh) < 1e-6f, "Configured score_threshold must take effect");
    require(std::abs(model.nms_threshold() - 0.30f) < 1e-6f, "NMS IoU must stay 0.30");

    cv::Mat out_below = make_yolov8_output({{100, 100, 100, 100, thresh - 0.02f}});
    cv::Mat out_exact = make_yolov8_output({{100, 100, 100, 100, thresh}});
    cv::Mat out_above = make_yolov8_output({{100, 100, 100, 100, thresh + 0.02f}});
    require(model.postprocess(kScale, out_below, scene_5, 0).empty(), "Score below threshold must be rejected");
    require(model.postprocess(kScale, out_exact, scene_5, 0).empty(), "Score equal to threshold must be rejected");
    require(model.postprocess(kScale, out_above, scene_5, 0).size() == 1, "Score above threshold must be accepted");

    // NMS IoU independence: overlapping (IoU > 0.3) -> 1; disjoint (IoU = 0) -> 2.
    cv::Mat overlap = make_yolov8_output({
      {100, 100, 100, 100, thresh + 0.03f},
      {106, 104, 100, 100, thresh + 0.08f},
    });
    require(model.postprocess(kScale, overlap, scene_5, 0).size() == 1, "Overlapping boxes must suppress to 1");

    cv::Mat separate = make_yolov8_output({
      {80, 100, 100, 100, thresh + 0.03f},
      {340, 100, 100, 100, thresh + 0.06f},
    });
    require(model.postprocess(kScale, separate, scene_two, 0).size() == 2, "Disjoint boxes must both survive NMS");
  }

  // 4. Independence between YOLOv8 score_threshold and tiny_resnet min_confidence.
  {
    // Lower score_threshold (0.40) + normal min_confidence (0.65): det 0.50 passes YOLOv8 and classifier -> PASS (1).
    const auto cfg_pass = write_temp_sim_config(
      hero_sim_yaml, "indep_pass", "", "score_threshold: 0.40", "min_confidence: 0.65");
    auto_aim::YOLOV8 m_pass(cfg_pass.string(), false);
    fs::remove(cfg_pass);
    cv::Mat det50 = make_yolov8_output({{100, 100, 100, 100, 0.50f}});
    const auto passed = m_pass.postprocess(kScale, det50, scene_3, 0);
    require(
      passed.size() == 1,
      "Lowered score_threshold=0.40 with min_confidence=0.65 must accept det=0.50");
    const double actual_cls_conf = passed.front().confidence;
    require(
      actual_cls_conf > 0.65 && actual_cls_conf < 0.999999,
      "Classifier probability must be in (0.65, 0.999999) for independence check");

    // Low score_threshold (0.40) + classifier min_confidence above actual_cls_conf:
    // det 0.95 passes YOLOv8, then rejected by classifier -> 0.
    const double high_cls_thresh = actual_cls_conf + 0.5 * (1.0 - actual_cls_conf);
    const auto cfg_cls_reject = write_temp_sim_config(
      hero_sim_yaml, "indep_cls_rej", "", "score_threshold: 0.40",
      "min_confidence: " + std::to_string(high_cls_thresh));
    auto_aim::YOLOV8 m_cls_reject(cfg_cls_reject.string(), false);
    fs::remove(cfg_cls_reject);
    cv::Mat det95 = make_yolov8_output({{100, 100, 100, 100, 0.95f}});
    require(
      m_cls_reject.postprocess(kScale, det95, scene_3, 0).empty(),
      "High classifier min_confidence must filter independently of low score_threshold=0.40");

    // High score_threshold (0.85) + low classifier min_confidence (0.20): det 0.50 rejected by YOLOv8 -> 0.
    const auto cfg_det_reject = write_temp_sim_config(
      hero_sim_yaml, "indep_det_rej", "", "score_threshold: 0.85", "min_confidence: 0.20");
    auto_aim::YOLOV8 m_det_reject(cfg_det_reject.string(), false);
    fs::remove(cfg_det_reject);
    cv::Mat det50_b = make_yolov8_output({{100, 100, 100, 100, 0.50f}});
    require(
      m_det_reject.postprocess(kScale, det50_b, scene_3, 0).empty(),
      "High score_threshold=0.85 must filter independently of low min_confidence=0.20");
  }

  // 5. Invalid score_threshold and min_confidence inputs must fail fast with std::invalid_argument.
  const std::vector<std::pair<std::string, std::string>> bad_scores = {
    {"null", "score_threshold: ~"},
    {"str", "score_threshold: \"high\""},
    {"bool", "score_threshold: true"},
    {"neg", "score_threshold: -0.1"},
    {"zero", "score_threshold: 0.0"},
    {"one", "score_threshold: 1.0"},
    {"gt1", "score_threshold: 1.25"},
    {"nan", "score_threshold: .nan"},
    {"inf", "score_threshold: .inf"},
    {"ninf", "score_threshold: -.inf"},
    {"collapse_one", "score_threshold: 0.999999999"},
  };
  for (const auto & [name, line] : bad_scores) {
    const auto cfg = write_temp_sim_config(hero_sim_yaml, "bad_score_" + name, "", line, std::nullopt);
    bool threw = false;
    try {
      auto_aim::YOLOV8 bad(cfg.string(), false);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    fs::remove(cfg);
    require(threw, "Invalid score_threshold '" + name + "' must throw std::invalid_argument");
  }

  const std::vector<std::pair<std::string, std::string>> bad_confs = {
    {"missing", ""},
    {"null", "min_confidence: ~"},
    {"str", "min_confidence: \"bad\""},
    {"bool", "min_confidence: false"},
    {"neg", "min_confidence: -0.2"},
    {"zero", "min_confidence: 0.0"},
    {"one", "min_confidence: 1.0"},
    {"gt1", "min_confidence: 1.5"},
    {"nan", "min_confidence: .nan"},
    {"inf", "min_confidence: .inf"},
    {"ninf", "min_confidence: -.inf"},
  };
  for (const auto & [name, line] : bad_confs) {
    const auto cfg = write_temp_sim_config(hero_sim_yaml, "bad_conf_" + name, "", std::nullopt, line);
    bool threw = false;
    try {
      auto_aim::YOLOV8 bad(cfg.string(), false);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    fs::remove(cfg);
    require(threw, "Invalid min_confidence '" + name + "' must throw std::invalid_argument");
  }
}

}  // namespace

int main(int argc, char ** argv)
{
  TestWatchdog watchdog(30s);
  try {
    const fs::path repo_root =
      (argc > 1) ? fs::path(argv[1]) : fs::current_path();
    const auto prev_cwd = fs::current_path();
    fs::current_path(repo_root);
    const auto hero_sim_yaml = repo_root / "configs/hero_sim.yaml";

    test_sim_yolov5(hero_sim_yaml);
    test_sim_yolov8_confidence_config(repo_root);
    test_sim_camera_stream_pause_invalidation_recovery_and_exit(hero_sim_yaml);
    test_sim_camera_cross_thread_sigint(hero_sim_yaml);

    fs::current_path(prev_cwd);
    std::cout << "hero_sim_fix_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
