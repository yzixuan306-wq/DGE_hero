#include <chrono>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include "tasks/auto_aim/tracker.hpp"
#include "tools/math_tools.hpp"

namespace {
using Clock=std::chrono::steady_clock;
void check(bool condition,const char * message) { if(!condition) throw std::runtime_error(message); }
void calibrate(auto_aim::Solver & solver) {
  Eigen::Matrix3d K,R;
  K<<1303.68,0,720, 0,1303.68,540, 0,0,1;
  R<<0,0,1, -1,0,0, 0,-1,0;
  solver.set_camera_calibration(K,Eigen::Matrix<double,1,5>::Zero(),R,{0,0,0});
  solver.set_R_gimbal2world(Eigen::Quaterniond::Identity());
}
auto_aim::Armor observation(auto_aim::Solver & solver,Eigen::Vector3d center,double yaw) {
  const Eigen::Vector3d plate=center-Eigen::Vector3d(.26*std::cos(yaw),.26*std::sin(yaw),0);
  auto points=solver.reproject_armor(plate,yaw,auto_aim::big,auto_aim::one);
  auto_aim::Armor armor(0,.99f,cv::boundingRect(points),points);
  armor.name=auto_aim::one;armor.type=auto_aim::big;armor.color=auto_aim::blue;armor.priority=auto_aim::first;
  return armor;
}
void separated_same_class(const std::string & path,double separation) {
  auto_aim::Solver solver(path);calibrate(solver);
  auto_aim::Tracker tracker(path,solver);
  auto time=Clock::now();double squared=0;int count=0;
  uint64_t session=0;
  for(int frame=0;frame<160;++frame) {
    time+=std::chrono::milliseconds(8);
    std::list<auto_aim::Armor> armors{observation(solver,{6,0,.1},0)};
    if(frame>20) {
      auto distractor=observation(solver,{6,separation,.1},0);
      if(frame%2)armors.push_front(distractor);else armors.push_back(distractor);
    }
    const auto targets=tracker.track(armors,time);
    check(!targets.empty(),"same-class distractor caused tracking loss");
    if(frame==20)session=tracker.session_id();
    if(frame>20) {
      const auto x=targets.front().ekf_x();
      check(tracker.session_id()==session,"same-class distractor caused an internal restart");
      check(tracker.diagnostics().accepted_count==1 && tracker.diagnostics().rejected_count==1,
            "same-class second robot entered the tracked model");
      squared+=x[2]*x[2];++count;
    }
  }
  const double rmse=std::sqrt(squared/count);
  check(rmse<.01,"track center blended two same-class robots");
  const auto last_accepted=tracker.last_accepted_time();
  // A distractor alone must be a missed observation; it must not chase the wrong car.
  time+=std::chrono::milliseconds(8);
  std::list<auto_aim::Armor> only_other{observation(solver,{6,separation,.1},0)};
  const auto targets=tracker.track(only_other,time);
  check(tracker.state()=="temp_lost" && tracker.diagnostics().accepted_count==0 &&
        tracker.last_accepted_time()==last_accepted,"distractor-only frame was counted as target recovery");
  check(!targets.empty() && std::abs(targets.front().ekf_x()[2])<.02,
        "temporary-loss prediction jumped to another robot");
  std::cout<<"same-class separation="<<separation<<"m center_y_RMSE="<<rmse<<"m\n";
}
void retained_spatial_anchor(const std::string & path) {
  auto_aim::Solver solver(path);calibrate(solver);auto_aim::Tracker tracker(path,solver);
  auto time=Clock::now();
  for(int frame=0;frame<40;++frame) {
    time+=std::chrono::milliseconds(8);
    std::list<auto_aim::Armor> armors{observation(solver,{6,0,.1},0)};
    tracker.track(armors,time,true,auto_aim::one);
  }
  const auto original_session=tracker.session_id();
  // Exhaust the normal frame-based temp_lost budget while identity hold is active.
  for(int frame=0;frame<160;++frame) {
    time+=std::chrono::milliseconds(8);
    std::list<auto_aim::Armor> armors{observation(solver,{6,1.2,.1},0)};
    const auto targets=tracker.track(armors,time,true,auto_aim::one);
    if(!targets.empty())check(std::abs(targets.front().ekf_x()[2])<.02,
                              "same-name stranger replaced lost target during identity hold");
  }
  check(tracker.state()=="lost" && tracker.session_id()==original_session,
        "internal lost state initialized another same-class instance");
  time+=std::chrono::milliseconds(8);
  std::list<auto_aim::Armor> returned{observation(solver,{6,1.2,.1},0),observation(solver,{6,0,.1},0)};
  const auto targets=tracker.track(returned,time,true,auto_aim::one);
  check(!targets.empty() && std::abs(targets.front().ekf_x()[2])<.02 &&
        tracker.session_id()>original_session,
        "reacquisition failed to select the spatially matching original instance");
  std::cout<<"retained same-class spatial reacquisition passed\n";
}
void duplicate_observations(const std::string & path) {
  auto_aim::Solver solver(path);calibrate(solver);auto_aim::Tracker tracker(path,solver);
  auto time=Clock::now();
  for(int frame=0;frame<60;++frame) {
    time+=std::chrono::milliseconds(8);
    auto a=observation(solver,{6,0,.1},.3);
    std::list<auto_aim::Armor> armors{a,a,a};tracker.track(armors,time);
    if(frame>3)check(tracker.diagnostics().accepted_count==1,
                     "one armor was counted multiple times in an image");
  }
}
void two_distinct_plates(const std::string & path) {
  auto_aim::Solver solver(path);calibrate(solver);auto_aim::Tracker tracker(path,solver);
  auto time=Clock::now();int two_accepted=0;double squared=0;
  for(int frame=0;frame<250;++frame) {
    time+=std::chrono::milliseconds(8);
    const double t=frame*.008;
    // Slow translating center with two actually distinct faces visible at a corner.
    const Eigen::Vector3d center(5, .2*t, .1);
    std::list<auto_aim::Armor> armors{observation(solver,center,.6),observation(solver,center,.6-CV_PI/2)};
    if(frame%2)armors.reverse();
    const auto targets=tracker.track(armors,time);
    check(!targets.empty(),"unique assignment rejected real two-plate target");
    if(frame>30) {
      if(tracker.diagnostics().accepted_count==2)++two_accepted;
      const auto & ids=tracker.diagnostics().accepted_plate_ids;
      check(std::set<int>(ids.begin(),ids.end()).size()==ids.size(),"same plate assigned twice");
      squared+=std::pow(targets.front().ekf_x()[2]-center.y(),2);
    }
  }
  check(two_accepted>200,"actual second plate was not retained");
  check(std::sqrt(squared/219)<.04,"two-plate center translation became inaccurate");
  std::cout<<"real two-plate frames accepted="<<two_accepted<<"/219\n";
}
}
int main(int argc,char **argv) {
  try {
    check(argc==2,"config required");
    separated_same_class(argv[1],.6);separated_same_class(argv[1],1.2);
    retained_spatial_anchor(argv[1]);duplicate_observations(argv[1]);two_distinct_plates(argv[1]);
    std::cout<<"hero geometric instance association regression passed\n";return 0;
  } catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
