#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/hero/controller.hpp"

namespace {
void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
auto_aim::Armor observation(auto_aim::Solver & solver, Eigen::Vector3d center, double angle,
                           std::normal_distribution<float> & noise, std::mt19937 & rng) {
  const Eigen::Vector3d point = center - Eigen::Vector3d(.26*std::cos(angle), .26*std::sin(angle), 0);
  auto points = solver.reproject_armor(point, angle, auto_aim::big, auto_aim::one);
  for (auto & p : points) { p.x += noise(rng); p.y += noise(rng); }
  auto_aim::Armor armor(0, .99f, cv::boundingRect(points), points);
  armor.name = auto_aim::one; armor.type = auto_aim::big;
  armor.color = auto_aim::blue; armor.priority = auto_aim::first;
  return armor;
}
void calibrate(auto_aim::Solver & solver) {
  Eigen::Matrix3d K, R;
  K << 1303.68,0,720, 0,1303.68,540, 0,0,1;
  R << 0,0,1, -1,0,0, 0,-1,0;
  solver.set_camera_calibration(K, Eigen::Matrix<double,1,5>::Zero(), R, {0,0,0});
  solver.set_R_gimbal2world(Eigen::Quaterniond::Identity());
}
void static_noise(const std::string & path, float sigma) {
  auto_aim::Solver solver(path); calibrate(solver);
  auto_aim::Tracker tracker(path, solver);
  std::mt19937 rng(1234); std::normal_distribution<float> noise(0, sigma);
  auto time = std::chrono::steady_clock::now();
  int losses=0, tracked=0; bool was_tracking=false; double max_omega=0;
  for (int frame=0;frame<800;++frame) {
    time += std::chrono::milliseconds(8);
    std::list<auto_aim::Armor> armors{observation(solver, {6,0,.1}, 0, noise, rng)};
    auto targets=tracker.track(armors,time);
    if (was_tracking && tracker.state()=="lost") ++losses;
    was_tracking |= tracker.state()=="tracking";
    if (frame>5 && !targets.empty()) {
      const auto x=targets.front().ekf_x();
      max_omega=std::max(max_omega,std::abs(x[7]));
      check(x.allFinite() && x[8]>.05 && x[8]<.5 && x[8]+x[9]>.05 && x[8]+x[9]<.5,
            "stationary noisy target has invalid radius");
      if (tracker.state()=="tracking") ++tracked;
    }
  }
  std::cout << "static " << sigma << "px: losses=" << losses << " max_omega=" << max_omega
            << " tracked=" << tracked << '\n';
  check(losses==0 && tracked>750 && max_omega<1.5, "stationary jitter produces false spin or tracking loss");
}
void real_motion(const std::string & path, bool spin) {
  auto_aim::Solver solver(path); calibrate(solver);
  auto_aim::Tracker tracker(path, solver);
  std::mt19937 rng(42); std::normal_distribution<float> noise(0,.2);
  auto time=std::chrono::steady_clock::now(); int tracked=0; double final_rate=0;
  for(int i=0;i<800;++i) {
    time += std::chrono::milliseconds(8);
    const double t=i*.008;
    double angle=spin ? std::remainder(3*t,2*CV_PI) : .4;
    if(spin) {
      double best=10;
      for(int plate=0;plate<4;++plate) {
        const double candidate=std::remainder(3*t+plate*CV_PI/2,2*CV_PI);
        if(std::abs(candidate)<best) {best=std::abs(candidate);angle=candidate;}
      }
    }
    std::list<auto_aim::Armor> armors{observation(solver, {spin?6.:3.+t,0,.1}, angle, noise, rng)};
    const auto targets=tracker.track(armors,time);
    if(i>200 && tracker.state()=="tracking" && !targets.empty()) {
      ++tracked;
      final_rate=targets.front().ekf_x()[spin?7:1];
    }
  }
  std::cout << (spin?"rotation":"translation") << ": tracked=" << tracked << " rate=" << final_rate << '\n';
  check(tracked>550 && std::abs(final_rate-(spin?3.:1.))<.3,
        "outlier filtering prevents tracking actual motion");
}
void spin_then_stop(const std::string & path) {
  auto_aim::Solver solver(path); calibrate(solver);
  auto_aim::Tracker tracker(path, solver);
  std::mt19937 rng(1234); std::normal_distribution<float> moving_noise(0,.2), stopped_noise(0,1.5);
  auto time=std::chrono::steady_clock::now(); int losses=0; double max_omega=0, max_radius_error=0;
  bool learned=false;
  for(int i=0;i<1200;++i) {
    time+=std::chrono::milliseconds(8);
    const double phase=3*std::min(i,400)*.008;
    double angle=0,best=10;
    for(int plate=0;plate<4;++plate) {
      const double candidate=std::remainder(phase+plate*CV_PI/2,2*CV_PI);
      if(std::abs(candidate)<best) {best=std::abs(candidate);angle=candidate;}
    }
    std::list<auto_aim::Armor> armors{observation(solver,{6,0,.1},angle,
      i<400?moving_noise:stopped_noise,rng)};
    const auto targets=tracker.track(armors,time);
    if(i>450) {
      if(tracker.state()=="lost") ++losses;
      if(!targets.empty()) {
        learned|=targets.front().jumped;
        const auto x=targets.front().ekf_x();
        max_omega=std::max(max_omega,std::abs(x[7]));
        max_radius_error=std::max(max_radius_error,std::abs(x[8]-.26));
      }
    }
  }
  std::cout << "spin then stop: losses=" << losses << " max_omega=" << max_omega
            << " radius_error=" << max_radius_error << '\n';
  check(learned && losses==0 && max_omega<1.5 && max_radius_error<.05,
        "previously observed rotation destabilizes a stopped single plate");
}
void reject_outlier(const std::string & path) {
  auto_aim::Solver solver(path); calibrate(solver);
  auto_aim::Tracker tracker(path, solver);
  std::mt19937 rng(42); std::normal_distribution<float> noise(0, .01);
  auto time=std::chrono::steady_clock::now();
  std::list<auto_aim::Target> targets;
  for(int i=0;i<50;++i) {
    time+=std::chrono::milliseconds(8);
    std::list<auto_aim::Armor> armors{observation(solver,{6,0,.1},0,noise,rng)};
    targets=tracker.track(armors,time);
  }
  check(!targets.empty(),"outlier fixture did not track");
  auto target=targets.front();
  auto bad=observation(solver,{6,0,.1},0,noise,rng);
  solver.solve(bad);
  bad.xyz_in_world={30,30,10};
  bad.ypd_in_world={CV_PI/4, .2, 43};
  const auto before=target.ekf_x(); const auto before_covariance=target.ekf().P;
  const bool jumped=target.jumped;
  check(!target.update(bad),"gross observation accepted by the filter");
  check(target.ekf_x().isApprox(before,0) && target.ekf().P.isApprox(before_covariance,0) &&
        target.jumped==jumped,"rejected observation changed state, covariance or plate identity");
}
void hysteresis() {
  hero::Config c; c.auto_fire=false; c.settle_frames=1; c.launch_delay=0;
  c.allow_duplicate_image_time=true; c.spin_rate_hysteresis=.3;
  c.spin_confirm_frames=3; c.spin_exit_confirm_frames=3;
  hero::Controller controller(c); hero::Input in;
  in.enabled=in.tracking=true; in.now=in.image_time=10; in.bullet_speed=15;
  hero::TargetState target;target.identity=1;target.rotation_observed=true;
  target.x={5,0,0,0,0,0,0,0,.26,0,0};in.target=target;
  check(!controller.update(in).spin,"zero rate classified as spin");
  auto frame=[&](double w) {in.image_time+=.02;in.now=in.image_time;in.target->x[7]=w;return controller.update(in);};
  check(!frame(2).spin,"one noisy vision frame triggers spin");
  for(int i=0;i<10;++i){in.now+=.001;check(!controller.update(in).spin,"duplicate control tick confirms spin");}
  check(!frame(2).spin,"two frames prematurely confirm spin");
  check(frame(2).spin,"sustained real rotation not confirmed");
  for(int i=0;i<5;++i)check(frame(1.6).spin,"hysteresis band toggles strategy");
  check(frame(1).spin && frame(1).spin && !frame(1).spin,"spin exit confirmation broken");
}
}
int main(int argc,char ** argv) {
  try {
    check(argc==2,"config required");
    static_noise(argv[1],1.5);static_noise(argv[1],2.0);static_noise(argv[1],3.0);
    real_motion(argv[1],false);real_motion(argv[1],true);spin_then_stop(argv[1]);reject_outlier(argv[1]);hysteresis();
    std::cout << "hero stability regression passed\n";return 0;
  } catch(const std::exception & e){std::cerr << e.what() << '\n';return 1;}
}
