#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "io/camera.hpp"
#include "tasks/hero/camera_read_policy.hpp"
#include "tools/exiter.hpp"
#include "tools/thread_safe_queue.hpp"

using namespace std::chrono_literals;

namespace
{

void require(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("FAIL: " + msg);
  }
}

class MockStreamCamera : public io::CameraBase
{
public:
  struct Frame
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  MockStreamCamera() : queue_(1) {}

  void push_frame(uint8_t pixel_value, std::chrono::steady_clock::time_point ts)
  {
    cv::Mat img(16, 16, CV_8UC3, cv::Scalar(pixel_value, pixel_value, pixel_value));
    queue_.push({img, ts});
  }

  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) override
  {
    img.release();
    timestamp = {};
    Frame frame;
    queue_.pop(frame);
    img = std::move(frame.img);
    timestamp = frame.timestamp;
  }

  bool read(
    cv::Mat & img, std::chrono::steady_clock::time_point & timestamp,
    std::chrono::milliseconds timeout) override
  {
    img.release();
    timestamp = {};
    Frame frame;
    if (!queue_.pop_for(frame, timeout)) {
      return false;
    }
    img = std::move(frame.img);
    timestamp = frame.timestamp;
    return !img.empty();
  }

  void stop() override
  {
    stop_calls_.fetch_add(1);
    queue_.close();
  }

  int stop_calls() const { return stop_calls_.load(); }

private:
  tools::ThreadSafeQueue<Frame> queue_;
  std::atomic<int> stop_calls_{0};
};

void test_queue_policies_and_close()
{
  // 1. PopWhenFull=false preserves drop + full_handler semantics.
  int full_hits = 0;
  tools::ThreadSafeQueue<int, false> q_drop(1, [&] { ++full_hits; });
  q_drop.push(10);
  q_drop.push(20);
  require(full_hits == 1, "PopWhenFull=false should invoke full_handler");
  int v = 0;
  require(q_drop.pop_for(v, 10ms) && v == 10, "PopWhenFull=false should keep original item");
  require(q_drop.empty(), "Queue should be empty after pop");

  // 2. PopWhenFull=true preserves overwrite-oldest semantics.
  tools::ThreadSafeQueue<int, true> q_overwrite(1);
  q_overwrite.push(1);
  q_overwrite.push(2);
  require(q_overwrite.pop_for(v, 10ms) && v == 2, "PopWhenFull=true should keep newest item");

  // 3. Bounded wait does not busy-spin and returns false on empty queue.
  const auto t0 = std::chrono::steady_clock::now();
  v = 999;
  const bool got = q_drop.pop_for(v, 35ms);
  const auto elapsed_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
      .count();
  require(!got, "pop_for on empty queue must return false");
  require(v == 999, "pop_for timeout must not overwrite value");
  require(elapsed_ms >= 25 && elapsed_ms < 250, "pop_for must perform bounded wait without busy-spin");

  // 4. close() wakes blocked pop_for immediately and drops stale buffered items.
  tools::ThreadSafeQueue<int> q_close(2);
  q_close.push(42);
  q_close.close();
  require(q_close.closed(), "queue should report closed");
  require(!q_close.pop_for(v, 50ms), "closed queue must not deliver stale buffered items");
  q_close.push(43);
  require(!q_close.pop_for(v, 10ms), "push after close must be ignored");

  // 5. close() unblocks blocking pop(T&) immediately.
  tools::ThreadSafeQueue<int> q_block(1);
  std::atomic<bool> pop_returned{false};
  std::thread reader([&] {
    int out = -1;
    q_block.pop(out);
    pop_returned.store(true);
  });
  std::this_thread::sleep_for(15ms);
  require(!pop_returned.load(), "blocking pop should still be waiting before close");
  const auto close_t0 = std::chrono::steady_clock::now();
  q_block.close();
  reader.join();
  const auto wake_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - close_t0)
      .count();
  require(pop_returned.load(), "blocking pop must return after close");
  require(wake_ms < 100, "close must unblock blocking pop promptly");
}

void test_no_frame_exit_and_recovery()
{
  auto mock = std::make_unique<MockStreamCamera>();
  auto * mock_ptr = mock.get();

  cv::Mat img;
  std::chrono::steady_clock::time_point ts{};

  // 1. No-frame timeout returns false and empty image.
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok0 = mock_ptr->read(img, ts, 35ms);
  const auto dt0 =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
      .count();
  require(!ok0 && img.empty(), "No-frame bounded read must return false with empty image");
  require(dt0 >= 25 && dt0 < 250, "No-frame bounded read must wait bounded time");

  // 2. Normal frame read via 3-arg and 2-arg read.
  const auto ts1 = std::chrono::steady_clock::now();
  mock_ptr->push_frame(77, ts1);
  require(mock_ptr->read(img, ts, 50ms), "Normal bounded read must succeed");
  require(!img.empty() && img.at<cv::Vec3b>(0, 0)[0] == 77, "Frame 1 pixel mismatch");
  require(ts == ts1, "Frame 1 timestamp mismatch");

  // 3. Temporary stream loss MUST clear caller's old img (no stale-image reuse!).
  require(!mock_ptr->read(img, ts, 30ms), "Stream-loss read must return false");
  require(img.empty(), "Stream-loss read must clear caller's previous cv::Mat");
  require(ts == std::chrono::steady_clock::time_point{}, "Stream-loss read must reset timestamp");

  // 4. Recovery after temporary stream loss delivers fresh frame immediately.
  const auto ts2 = ts1 + 100ms;
  std::thread producer([&] {
    std::this_thread::sleep_for(15ms);
    mock_ptr->push_frame(123, ts2);
  });
  const auto rec_t0 = std::chrono::steady_clock::now();
  const bool ok_rec = mock_ptr->read(img, ts, 200ms);
  const auto rec_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - rec_t0)
      .count();
  producer.join();
  require(ok_rec && !img.empty(), "Camera must recover after temporary stream loss");
  require(img.at<cv::Vec3b>(0, 0)[0] == 123 && ts == ts2, "Recovered frame data mismatch");
  require(rec_ms < 150, "Recovered frame should wake reader promptly");

  // 5. Legacy 2-arg read still works normally and wakes on stop() without reusing old img.
  const auto ts3 = ts2 + 50ms;
  mock_ptr->push_frame(201, ts3);
  mock_ptr->read(img, ts);
  require(!img.empty() && img.at<cv::Vec3b>(0, 0)[0] == 201 && ts == ts3, "2-arg read failed");

  std::thread stopper([&] {
    std::this_thread::sleep_for(15ms);
    mock_ptr->stop();
  });
  mock_ptr->read(img, ts);
  stopper.join();
  require(img.empty(), "Stopped 2-arg read must return empty image, not old frame");
  require(ts == std::chrono::steady_clock::time_point{}, "Stopped 2-arg read must reset timestamp");
}

void test_concurrent_exit_and_exception_join()
{
  // Mirrors src/hero.cpp display=true + async_control=true exception & stop coordination.
  auto mock = std::make_unique<MockStreamCamera>();
  auto * cam = mock.get();

  std::atomic<bool> stop_all{false};
  std::atomic<bool> vision_exited{false};
  std::thread vision_thread;
  std::thread control_thread;

  auto request_stop = [&] {
    stop_all.store(true);
    cam->stop();
  };

  struct JoinWorkers
  {
    std::function<void()> stop_fn;
    std::thread & control;
    std::thread & vision;
    ~JoinWorkers()
    {
      stop_fn();
      if (vision.joinable()) vision.join();
      if (control.joinable()) control.join();
    }
  };

  bool caught_control_error = false;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    std::exception_ptr control_error;
    JoinWorkers join_workers{request_stop, control_thread, vision_thread};

    vision_thread = std::thread([&] {
      while (!stop_all.load()) {
        cv::Mat img;
        std::chrono::steady_clock::time_point ts;
        if (!cam->read(img, ts, 500ms) || img.empty()) {
          if (stop_all.load()) break;
          continue;
        }
      }
      vision_exited.store(true);
    });

    control_thread = std::thread([&] {
      try {
        std::this_thread::sleep_for(25ms);
        throw std::runtime_error("simulated control exception");
      } catch (...) {
        control_error = std::current_exception();
      }
      request_stop();
    });

    // Concurrent idempotent stop calls from multiple threads must be safe.
    control_thread.join();
    request_stop();
    vision_thread.join();
    if (control_error) std::rethrow_exception(control_error);
  } catch (const std::runtime_error &) {
    caught_control_error = true;
  }

  const auto total_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
      .count();
  require(caught_control_error, "Control exception must propagate cleanly");
  require(vision_exited.load(), "Vision thread must exit when control throws");
  require(total_ms < 250, "Concurrent exception exit must wake blocked reader promptly");
  require(cam->stop_calls() >= 2, "Idempotent concurrent stop() must be safe");
}

class TestWatchdog
{
public:
  explicit TestWatchdog(std::chrono::seconds timeout)
  : thread_([this, timeout] {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!cv_.wait_for(lock, timeout, [this] { return done_; })) {
        std::cerr << "FAIL: hero_camera_exit_test timed out after " << timeout.count() << "s\n";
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

void test_main_thread_self_blocked_cross_thread_sigint()
{
  // Mirrors src/hero.cpp display=false (control_hz=0):
  // - Main thread masks SIGINT so it CANNOT execute the signal handler itself.
  // - A dedicated non-reading thread unblocks SIGINT and receives pthread_kill(SIGINT).
  // - Main thread verifies exiter.exit() == false before and during initial bounded empty reads,
  //   preventing false passes from a pre-set flag, then observes cross-thread atomic exit.
  tools::Exiter exiter;
  require(!exiter.exit(), "Exiter must start false before cross-thread SIGINT test");

  sigset_t sigint_set;
  sigemptyset(&sigint_set);
  sigaddset(&sigint_set, SIGINT);
  sigset_t prev_mask;
  require(
    pthread_sigmask(SIG_BLOCK, &sigint_set, &prev_mask) == 0,
    "Failed to block SIGINT on main thread");

  struct MaskGuard
  {
    sigset_t old_mask;
    ~MaskGuard() { (void)pthread_sigmask(SIG_SETMASK, &old_mask, nullptr); }
  } mask_guard{prev_mask};

  std::atomic<bool> receiver_stop{false};
  std::promise<pthread_t> receiver_tid_promise;
  auto receiver_tid_future = receiver_tid_promise.get_future();

  std::thread sig_receiver([&] {
    sigset_t unblock_set;
    sigemptyset(&unblock_set);
    sigaddset(&unblock_set, SIGINT);
    (void)pthread_sigmask(SIG_UNBLOCK, &unblock_set, nullptr);
    receiver_tid_promise.set_value(pthread_self());
    while (!receiver_stop.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(5ms);
    }
  });

  const pthread_t receiver_tid = receiver_tid_future.get();
  require(!pthread_equal(receiver_tid, pthread_self()), "Signal receiver must be a distinct thread");

  MockStreamCamera cam;
  std::atomic<int> pre_sig_empty_polls{0};
  std::atomic<bool> sig_sent{false};
  std::chrono::steady_clock::time_point sig_sent_time{};

  std::thread trigger([&] {
    // Wait until main thread has completed at least 1 bounded no-frame read with exit() == false.
    const auto wait_deadline = std::chrono::steady_clock::now() + 2s;
    while (pre_sig_empty_polls.load(std::memory_order_acquire) < 1) {
      if (std::chrono::steady_clock::now() > wait_deadline) return;
      std::this_thread::sleep_for(5ms);
    }
    sig_sent_time = std::chrono::steady_clock::now();
    sig_sent.store(true, std::memory_order_release);
    (void)pthread_kill(receiver_tid, SIGINT);
  });

  int total_empty_polls = 0;
  const auto loop_deadline = std::chrono::steady_clock::now() + 2s;
  while (!exiter.exit()) {
    require(
      std::chrono::steady_clock::now() < loop_deadline,
      "Main thread timed out waiting for cross-thread SIGINT");
    cv::Mat img;
    std::chrono::steady_clock::time_point ts;
    if (!cam.read(img, ts, 30ms) || img.empty()) {
      ++total_empty_polls;
      if (!sig_sent.load(std::memory_order_acquire)) {
        require(!exiter.exit(), "Exiter must remain false before SIGINT is sent");
        pre_sig_empty_polls.fetch_add(1, std::memory_order_release);
      }
      if (exiter.exit()) break;
      continue;
    }
  }
  const auto exit_time = std::chrono::steady_clock::now();

  trigger.join();
  receiver_stop.store(true, std::memory_order_release);
  sig_receiver.join();

  require(sig_sent.load(std::memory_order_acquire), "Trigger thread must have sent SIGINT");
  require(
    pre_sig_empty_polls.load(std::memory_order_acquire) >= 1,
    "Main thread must perform at least 1 bounded empty poll before SIGINT");
  require(exiter.exit(), "Cross-thread SIGINT must flip atomic Exiter flag");
  require(total_empty_polls <= 15, "Main thread must not busy-spin while waiting");
  const auto response_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(exit_time - sig_sent_time).count();
  require(
    response_ms < 250,
    "Main thread self-blocked in bounded camera.read must exit promptly after cross-thread SIGINT");
}

#ifdef HERO_CAMERA_TEST_WITH_IO_CAMERA
void test_io_camera_wrapper()
{
  auto mock = std::make_unique<MockStreamCamera>();
  auto * mock_ptr = mock.get();
  io::Camera camera(std::move(mock));

  cv::Mat img(8, 8, CV_8UC3, cv::Scalar(1, 2, 3));
  std::chrono::steady_clock::time_point ts{};
  require(!camera.read(img, ts, 20ms) && img.empty(), "io::Camera timeout must clear img");

  const auto t_frame = std::chrono::steady_clock::now();
  mock_ptr->push_frame(88, t_frame);
  require(
    camera.read(img, ts, 50ms) && !img.empty() && img.at<cv::Vec3b>(0, 0)[0] == 88 && ts == t_frame,
    "io::Camera bounded read must deliver frame");

  std::thread reader([&] {
    cv::Mat rimg;
    std::chrono::steady_clock::time_point rts;
    require(!camera.read(rimg, rts, 500ms) && rimg.empty(), "io::Camera::stop must interrupt read");
  });
  std::this_thread::sleep_for(15ms);
  const auto t0 = std::chrono::steady_clock::now();
  camera.stop();
  reader.join();
  const auto dt =
    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
      .count();
  require(dt < 100, "io::Camera::stop must wake blocked read promptly");

  bool null_threw = false;
  try {
    io::Camera bad(std::unique_ptr<io::CameraBase>{});
  } catch (const std::invalid_argument &) {
    null_threw = true;
  }
  require(null_threw, "io::Camera must reject null CameraBase");
}
#endif

}  // namespace

void test_camera_read_policy_controlled_time()
{
  using Clock = std::chrono::steady_clock;
  using hero::EmptyReadAction;
  constexpr double kMaxAge = 0.1;  // 100ms, matching configs/hero.yaml
  const auto t0 = Clock::time_point{1000ms};

  // 1. First no-frame (no valid frame received yet): must invalidate immediately, poll stays 50ms.
  std::optional<Clock::time_point> last_valid;
  require(
    hero::next_camera_read_timeout(last_valid, t0, kMaxAge) == 50ms,
    "First no-frame poll timeout must be 50ms");
  require(
    hero::classify_empty_camera_read(false, last_valid, t0 + 50ms, kMaxAge) ==
      EmptyReadAction::kInvalidate,
    "First no-frame without valid frame must invalidate");

  // 2. Exit always takes highest priority across all states (no-frame, fresh, boundary, stale).
  require(
    hero::classify_empty_camera_read(true, last_valid, t0 + 50ms, kMaxAge) ==
      EmptyReadAction::kExit,
    "Exit must take priority on first no-frame");
  require(
    hero::classify_empty_camera_read(true, t0, t0 + 50ms, kMaxAge) == EmptyReadAction::kExit,
    "Exit must take priority while frame is fresh");
  require(
    hero::classify_empty_camera_read(true, t0, t0 + 100ms, kMaxAge) == EmptyReadAction::kExit,
    "Exit must take priority at exact max_frame_age boundary");
  require(
    hero::classify_empty_camera_read(true, t0, t0 + 200ms, kMaxAge) == EmptyReadAction::kExit,
    "Exit must take priority when frame is stale");

  // 3. Recovery in 60-90ms after 50ms poll: no tracker reset, old timestamp not refreshed.
  last_valid = t0;
  uint64_t reset_generation = 1;
  bool was_enabled = true;
  require(
    hero::next_camera_read_timeout(last_valid, t0 + 10ms, kMaxAge) == 50ms,
    "Fresh frame with 90ms remaining should use 50ms poll");
  // Empty poll returns at t0 + 60ms (still <= 100ms): must kWait, no reset, last_valid unchanged.
  const auto act_60 = hero::classify_empty_camera_read(false, last_valid, t0 + 60ms, kMaxAge);
  require(act_60 == EmptyReadAction::kWait, "60ms gap after 50ms poll must keep waiting");
  require(*last_valid == t0, "Empty wait must not refresh old frame timestamp");
  // Next timeout should wake right past max_frame_age (40ms left -> 41ms), not extend validity.
  require(
    hero::next_camera_read_timeout(last_valid, t0 + 60ms, kMaxAge) == 41ms,
    "Remaining validity < 50ms must clamp next poll to expire right after max_frame_age");
  // Check 75ms and 90ms remain within max_frame_age without invalidation.
  require(
    hero::classify_empty_camera_read(false, last_valid, t0 + 75ms, kMaxAge) ==
      EmptyReadAction::kWait,
    "75ms gap must remain kWait");
  require(
    hero::classify_empty_camera_read(false, last_valid, t0 + 90ms, kMaxAge) ==
      EmptyReadAction::kWait,
    "90ms gap must remain kWait");
  // Frame 2 arrives at t0 + 85ms: recovers without tracker reset.
  last_valid = t0 + 85ms;
  require(reset_generation == 1 && was_enabled, "Brief gap recovery must not reset tracking");

  // 4. Exact max_frame_age vs exceeding max_frame_age & invalid timestamps.
  const auto t1 = *last_valid;
  require(
    hero::classify_empty_camera_read(false, t1, t1 + 100ms, kMaxAge) == EmptyReadAction::kWait,
    "Exact max_frame_age boundary must match <= max_frame_age semantics");
  require(
    hero::next_camera_read_timeout(t1, t1 + 100ms, kMaxAge) == 1ms,
    "At exact max_frame_age boundary, next poll must wake in 1ms without extending validity");
  require(
    hero::classify_empty_camera_read(false, t1, t1 + 100ms + 1us, kMaxAge) ==
      EmptyReadAction::kInvalidate,
    "Exceeding max_frame_age by 1us must invalidate");
  require(
    hero::classify_empty_camera_read(false, t1, t1 + 101ms, kMaxAge) ==
      EmptyReadAction::kInvalidate,
    "Exceeding max_frame_age by 1ms must invalidate");
  require(
    hero::classify_empty_camera_read(false, t1, t1 - 1ms, kMaxAge) == EmptyReadAction::kInvalidate,
    "Negative frame age must invalidate");
  require(
    hero::classify_empty_camera_read(false, Clock::time_point{}, t1 + 10ms, kMaxAge) ==
      EmptyReadAction::kInvalidate,
    "Epoch timestamp must invalidate");

  // 5. Sustained no-frame -> invalidate -> steady 50ms polls -> later recovery.
  std::optional<Clock::time_point> sustained_last = t0;
  require(
    hero::classify_empty_camera_read(false, sustained_last, t0 + 50ms, kMaxAge) ==
      EmptyReadAction::kWait,
    "First 50ms poll under sustained loss should still wait");
  const auto act_expire =
    hero::classify_empty_camera_read(false, sustained_last, t0 + 101ms, kMaxAge);
  require(act_expire == EmptyReadAction::kInvalidate, "Sustained loss must invalidate past max_age");
  sustained_last.reset();
  ++reset_generation;
  was_enabled = false;
  for (int k = 1; k <= 3; ++k) {
    const auto now_k = t0 + 101ms + k * 50ms;
    require(
      hero::next_camera_read_timeout(sustained_last, now_k, kMaxAge) == 50ms,
      "Post-invalidation sustained loss must poll at 50ms without busy-wait");
    require(
      hero::classify_empty_camera_read(false, sustained_last, now_k, kMaxAge) ==
        EmptyReadAction::kInvalidate,
      "Sustained loss must remain invalidated");
  }
  // Recovery after sustained loss.
  const auto t_rec = t0 + 300ms;
  sustained_last = t_rec;
  was_enabled = true;
  require(
    hero::classify_empty_camera_read(false, sustained_last, t_rec + 60ms, kMaxAge) ==
      EmptyReadAction::kWait,
    "After recovery, a fresh 60ms gap must wait again");
}

void test_brief_gap_recovery_end_to_end()
{
  // End-to-end MockStreamCamera loop driven by the production hero::camera_read_policy helpers:
  // Frame 1 arrives -> ~70ms gap (crosses first 50ms read timeout, stays <= 100ms max_frame_age) ->
  // Frame 2 arrives -> zero tracker resets, no old-image replay, fresh frame 2 processed.
  MockStreamCamera cam;
  constexpr double kMaxAge = 0.1;
  std::optional<std::chrono::steady_clock::time_point> last_valid;
  int empty_waits = 0;
  int invalidations = 0;
  int valid_frames = 0;
  uint8_t last_pixel = 0;

  const auto ts1 = std::chrono::steady_clock::now();
  cam.push_frame(55, ts1);

  std::thread delayed_producer([&] {
    std::this_thread::sleep_for(70ms);
    cam.push_frame(99, std::chrono::steady_clock::now());
  });

  const auto deadline = std::chrono::steady_clock::now() + 500ms;
  while (valid_frames < 2 && std::chrono::steady_clock::now() < deadline) {
    cv::Mat image;
    std::chrono::steady_clock::time_point timestamp;
    const auto read_start = std::chrono::steady_clock::now();
    const auto timeout = hero::next_camera_read_timeout(last_valid, read_start, kMaxAge);
    const bool got = cam.read(image, timestamp, timeout);
    if (!got || image.empty()) {
      require(image.empty(), "Timed-out read must not replay old image");
      const auto now = std::chrono::steady_clock::now();
      const auto action = hero::classify_empty_camera_read(false, last_valid, now, kMaxAge);
      if (action == hero::EmptyReadAction::kWait) {
        ++empty_waits;
      } else if (action == hero::EmptyReadAction::kInvalidate) {
        ++invalidations;
        last_valid.reset();
      }
      continue;
    }
    last_valid = timestamp;
    last_pixel = image.at<cv::Vec3b>(0, 0)[0];
    ++valid_frames;
  }
  delayed_producer.join();

  require(valid_frames == 2, "Must receive both frame 1 and delayed frame 2");
  require(last_pixel == 99, "Second frame must be fresh pixel 99, not replayed 55");
  require(empty_waits >= 1, "Must experience at least one 50ms empty poll during 70ms gap");
  require(invalidations == 0, "70ms gap within 100ms max_frame_age must not invalidate/reset");
}

int main()
{
  TestWatchdog watchdog(10s);
  try {
    test_queue_policies_and_close();
    test_no_frame_exit_and_recovery();
    test_camera_read_policy_controlled_time();
    test_brief_gap_recovery_end_to_end();
    test_concurrent_exit_and_exception_join();
#ifdef HERO_CAMERA_TEST_WITH_IO_CAMERA
    test_io_camera_wrapper();
#endif
    test_main_thread_self_blocked_cross_thread_sigint();
    std::cout << "hero_camera_exit_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
