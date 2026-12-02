#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "simulation/talos_client.hpp"
namespace fs = std::filesystem;
using namespace simulation;
static void check(bool ok, const char * msg) { if (!ok) throw std::runtime_error(msg); }
template<class T> void put(uint8_t * p, const T & t) { std::memcpy(p, &t, sizeof(t)); }
template<class T> void publish(uint8_t * p, T t) {
  const auto i = p[1]; put(p + 64 + i * sizeof(T), t);
  p[1] = __atomic_exchange_n(p, uint8_t(i | 0x80), __ATOMIC_ACQ_REL) & 3;
}
struct Fixture {
  std::string prefix = "/tmp/dge_hero_test_" + std::to_string(getpid());
  uint8_t * m, * pixels;
  Fixture() {
    auto map = [&](const std::string & file, size_t n) {
      int fd = open(file.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
      check(fd >= 0 && ftruncate(fd, n) == 0, "fixture creation");
      auto p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd);
      check(p != MAP_FAILED, "fixture mmap"); return static_cast<uint8_t *>(p);
    };
    m = map(prefix + "_meta", wire::meta_bytes); pixels = map(prefix + "_image_pool", wire::pool_bytes);
    put(m, wire::magic); put(m + 4, wire::version); put(m + 8, TalosClient::now_ns());
    put(m + 24, uint32_t(1440)); put(m + 28, uint32_t(1080)); put(m + 32, uint32_t(0x4F505431));
    for (auto offset : {wire::image, wire::command, wire::poses, wire::poses+256, wire::poses+512, wire::poses+768}) {
      m[offset] = 1; m[offset + 1] = 0; m[offset + 2] = 2;
    }
    wire::Camera c{}; c.fx = c.fy = 1000; c.cx = 720; c.cy = 540; c.width = 1440; c.height = 1080;
    put(m + wire::camera, c); heartbeat();
  }
  ~Fixture() {
    munmap(m, wire::meta_bytes); munmap(pixels, wire::pool_bytes);
    fs::remove(prefix + "_meta"); fs::remove(prefix + "_image_pool");
  }
  void heartbeat() { put(m + 16, TalosClient::now_ns()); put(m + wire::runtime, TalosClient::now_ns()); m[wire::runtime+8] = 1; }
  void frame(uint64_t seq, uint64_t t) {
    for (int i=0; i<4; ++i) {
      wire::Pose p{}; p.seq = seq; p.timestamp_ns = t; p.quaternion[0] = 1;
      if (i == 3) { // optical -> FLU, quaternion 0.5,-0.5,0.5,-0.5
        p.quaternion[0] = 0.5; p.quaternion[1] = -0.5; p.quaternion[2] = 0.5; p.quaternion[3] = -0.5;
        p.position[0] = 0.1;
      }
      publish(m + wire::poses + i*256, p);
    }
    pixels[0] = 11; pixels[1] = 22; pixels[2] = 33;
    wire::Image image{}; image.seq = seq; image.timestamp_ns = t; image.width = 1440; image.height = 1080;
    publish(m + wire::image, image);
  }
  wire::Command command() {
    auto p = m + wire::command;
    auto state = __atomic_load_n(p, __ATOMIC_ACQUIRE);
    check(state & 0x80, "no new command");
    auto old = __atomic_exchange_n(p, p[2], __ATOMIC_ACQ_REL); p[2] = old & 3;
    wire::Command c; std::memcpy(&c, p + 64 + p[2]*sizeof(c), sizeof(c)); return c;
  }
};
int main() {
  try {
    Fixture f;
    TalosClient client(f.prefix);
    f.frame(10, TalosClient::now_ns());
    auto frame = client.poll(); check(frame.has_value(), client.status().c_str());
    check(frame->seq == 10 && frame->bgr.at<cv::Vec3b>(0,0) == cv::Vec3b(33,22,11), "RGB copy");
    for (int i=0;i<4;++i) check(!(f.m[wire::poses+i*256] & 0x80), "pose handshake not drained");
    check(client.following(), "runtime following");
    TalosClient duplicate(f.prefix); check(!duplicate.poll(), "duplicate client owns connection");
    f.command(); // startup clear
    check(client.send({true,true,0.2,-0.1}, 4), "send failed");
    check(!client.send({true,false,0.3,-0.2}, 4), "unread fire pulse overwritten");
    auto command = f.command(); check(command.fire && command.distance_m == 4, "fire pulse lost");
    client.send({true,true,0,0},4); client.clear(); command=f.command(); check(!command.fire && command.distance_m==-1, "clear did not cancel pending fire");
    f.m[wire::runtime+8] = 0; client.send({true,true,0,0},4); command=f.command();
    check(!command.fire && command.distance_m==-1, "following-off fire");
    f.heartbeat(); f.frame(11, TalosClient::now_ns()-1000000000); check(!client.poll(), "stale frame accepted");
    for (int i=0;i<4;++i) check(!(f.m[wire::poses+i*256] & 0x80), "stale frame stalled publisher");
    f.heartbeat(); f.frame(12, TalosClient::now_ns());
    // Force mismatched pose in ready slot.
    const auto p = f.m + wire::poses; const auto index = p[0] & 3;
    put(p+64+index*sizeof(wire::Pose), uint64_t(999));
    check(!client.poll(), "mismatched pose accepted");
    f.heartbeat(); f.frame(13, TalosClient::now_ns()); check(client.poll().has_value(), "failed to recover after mismatch");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    put(f.m+8, TalosClient::now_ns()); f.heartbeat(); f.frame(1, TalosClient::now_ns());
    check(client.poll().has_value(), "publisher generation restart failed");
    put(f.m+16, uint64_t(1)); check(!client.send({true,true,0,0},4), "stale heartbeat accepted command");
    std::cout << "Talos v2 transport, handshake, reconnect and command cancellation passed\n"; return 0;
  } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
