#include <cmath>
#include <iostream>
#include <stdexcept>
#include "simulation/talos_client.hpp"
#include "simulation/prediction_overlay.hpp"
#include "simulation/draw_tracking_graphics.hpp"
#include "tools/math_tools.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/hero/adapter.hpp"
static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
int main(int argc, char ** argv) {
  try {
    check(argc == 2 || argc == 3, "config argument required; optional preview PNG path");
    constexpr double pi = 3.14159265358979323846;
    const auto c = simulation::wire::encode({true, true, pi / 6, -pi / 18}, 5, 123);
    check(std::abs(c.yaw_deg - 30) < 1e-5 && std::abs(c.pitch_deg + 10) < 1e-5, "Talos wire angle conversion");
    // Check the physical barrel ray, not merely the encoder's own arithmetic.
    const Eigen::Matrix3d muzzle = (Eigen::AngleAxisd(c.yaw_deg*pi/180, Eigen::Vector3d::UnitY()) *
      Eigen::AngleAxisd((-c.pitch_deg-90)*pi/180, Eigen::Vector3d::UnitX())).toRotationMatrix();
    Eigen::Matrix3d bevy_to_flu; bevy_to_flu << 0,0,-1, -1,0,0, 0,1,0;
    const auto ray = bevy_to_flu * muzzle * Eigen::Vector3d::UnitY();
    const Eigen::Vector3d expected(std::cos(pi/18)*std::cos(pi/6), std::cos(pi/18)*std::sin(pi/6), std::sin(pi/18));
    check((ray-expected).norm()<1e-5 && c.fire && c.timestamp_ns==123, "physical barrel ray conversion");
    const auto clear = simulation::wire::encode({false, true, 99, 99}, 0, 456);
    check(clear.distance_m == -1 && !clear.fire, "clear command");
    bool rejected = false;
    try { simulation::wire::encode({true, true, NAN, 0}, 5, 0); }
    catch (const std::invalid_argument &) { rejected = true; }
    check(rejected, "nonfinite command accepted");
    auto_aim::Solver solver(argv[1]);
    Eigen::Matrix3d K; K << 1000, 0, 720, 0, 1000, 540, 0, 0, 1;
    // Optical right/down/forward -> FLU forward/left/up.
    Eigen::Matrix3d R; R << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    solver.set_camera_calibration(K, Eigen::Matrix<double,1,5>::Zero(), R, {0.02, -0.03, 0.04});
    const auto q = Eigen::Quaterniond(Eigen::AngleAxisd(0.6, Eigen::Vector3d::UnitZ()));
    solver.set_R_gimbal2world(q);
    const auto position = q * Eigen::Vector3d(5, 0, 0.3);
    auto pixels = solver.reproject_armor(position, 0.6 + pi, auto_aim::big, auto_aim::three);
    auto_aim::Armor armor(0, 3, 1.0f, cv::Rect(), pixels);
    armor.type = auto_aim::big; armor.name = auto_aim::three;
    solver.solve(armor);
    check((armor.xyz_in_world - position).norm() < 0.01, "muzzle-relative PnP roundtrip");
    simulation::Frame frame;
    frame.timestamp_ns = 123456;
    frame.bgr = cv::Mat(1080, 1440, CV_8UC3);
    frame.K = K;
    frame.D.setZero();
    frame.camera_to_gun = R;
    frame.gun_to_world = q;
    frame.camera_relative_muzzle = {0.02, -0.03, 0.04};
    hero::Decision prediction;
    prediction.command.control = true;
    prediction.armor_id = 2;
    prediction.predicted_armor_point = {position.x(), position.y(), position.z()};
    prediction.predicted_armor_yaw = 0.6 + pi;
    auto_aim::Target target;
    target.armor_type = auto_aim::big;
    target.name = auto_aim::three;
    const auto overlay = simulation::prediction_overlay(frame, prediction, {target}, solver, true);
    auto wrong_frame_decision = prediction;
    wrong_frame_decision.image_time += 0.01;
    check(simulation::prediction_overlay(frame, wrong_frame_decision, {target}, solver, true)["prediction"].is_null(),
          "a decision from another image must not be drawn on this frame");
    const auto bounds = overlay["prediction"]["bounds"].get<std::array<float, 4>>();
    for (const auto & p : pixels)
      check(p.x >= bounds[0] && p.y >= bounds[1] && p.x <= bounds[2] && p.y <= bounds[3],
            "overlay encloses reprojected armor");
    check(bounds[2] > bounds[0] && bounds[3] > bounds[1] && overlay["prediction"]["armor_id"] == 2,
          "prediction bounds and selected armor id");
    const auto projected = overlay["prediction"]["corners"].get<std::array<std::array<float, 2>, 4>>();
    for (size_t i = 0; i < pixels.size(); ++i)
      check(std::abs(projected[i][0] - pixels[i].x) < 1e-4 &&
            std::abs(projected[i][1] - pixels[i].y) < 1e-4, "ordered projected corners preserved");
    // A tilted small plate and a large plate must each retain their perspective geometry.
    prediction.predicted_armor_yaw = 1.1;
    for (auto type : {auto_aim::small, auto_aim::big}) {
      target.armor_type = type;
      const auto tilted = simulation::prediction_overlay(frame, prediction, {target}, solver, true);
      const auto points = tilted["prediction"]["corners"].get<std::array<std::array<float, 2>, 4>>();
      const auto expected = solver.reproject_armor(position, 1.1, type, target.name);
      for (size_t i = 0; i < expected.size(); ++i)
        check(std::abs(points[i][0] - expected[i].x) < 1e-4 &&
              std::abs(points[i][1] - expected[i].y) < 1e-4, "tilted plate corners match size and pose");
      check(std::abs(points[0][1] - points[1][1]) > 0.01, "tilted edge is not an axis-aligned box");
    }
    check(overlay["image_timestamp_ns"] == frame.timestamp_ns && overlay["width"] == 1440,
          "overlay preserves source frame metadata");
    check(simulation::prediction_overlay(frame, prediction, {target}, solver, false)["prediction"].is_null(),
          "failed command clears overlay");
    prediction.predicted_armor_point = {-position.x(), -position.y(), -position.z()};
    check(simulation::prediction_overlay(frame, prediction, {target}, solver, true)["prediction"].is_null(),
          "behind-camera prediction hidden");
    prediction.command.control = false;
    check(simulation::prediction_overlay(frame, prediction, {target}, solver, true)["prediction"].is_null(),
          "lost prediction clears overlay");
    rejected = false;
    try { solver.set_camera_calibration(K, Eigen::Matrix<double,1,5>::Zero(), Eigen::Matrix3d::Zero(), {0,0,0}); }
    catch (const std::invalid_argument &) { rejected = true; }
    check(rejected, "invalid calibration accepted");
    // Detector overlays are independent of tracking/control, and retain full-image ROI coordinates.
    std::vector<cv::Point2f> roi_points{{0,0}, {100,10}, {95,50}, {5,45}};
    auto_aim::Armor detected(6, 0.91f, cv::Rect(0,0,100,50), roi_points, {420,50});
    auto_aim::Armor outpost = detected;
    outpost.name = auto_aim::outpost;
    outpost.color = auto_aim::red;
    std::list<auto_aim::Armor> raw{detected, outpost};
    const auto detected_packet = simulation::detection_overlays(raw);
    check(detected_packet.size() == 2, "all detector classes/colors exported before tracker filtering");
    const auto raw_corners = detected_packet[0]["corners"].get<std::array<std::array<float,2>,4>>();
    check(raw_corners[0][0] == 420 && raw_corners[0][1] == 50 &&
          raw_corners[1][0] == 520 && raw_corners[1][1] == 60, "ROI offset preserved exactly once");
    check(detected_packet[0]["name"] == "two" && detected_packet[0]["color"] == "blue" &&
          std::abs(detected_packet[0]["confidence"].get<double>() - .91) < 1e-5,
          "detector metadata exported");
    raw.clear();
    check(detected_packet.size() == 2, "detector snapshot survives tracker mutation");
    auto no_control = simulation::prediction_overlay(frame, prediction, {}, solver, false);
    no_control["detections"] = detected_packet;
    check(no_control["prediction"].is_null() && no_control["detections"].size() == 2,
          "detections remain available without an aiming solution");
    detected.confidence = NAN;
    check(simulation::detection_overlays({detected}).empty(), "invalid confidence omitted");
    detected = outpost;
    detected.points[0].x = NAN;
    check(simulation::detection_overlays({detected}).empty(), "nonfinite corners omitted");
    check(simulation::detection_overlays(std::list<auto_aim::Armor>(40, outpost)).size() == 32,
          "bounded detector packet");
    check(simulation::empty_prediction_overlay(1)["detections"].empty(), "idle clears detections");
    // Validate the same EKF graphics exported to both the Bevy and JPEG viewers.
    simulation::Frame debug_frame = frame;
    debug_frame.gun_to_world = Eigen::Quaterniond::Identity();
    debug_frame.camera_relative_muzzle.setZero();
    solver.set_camera_calibration(K, debug_frame.D, R, {0, 0, 0});
    solver.set_R_gimbal2world(debug_frame.gun_to_world);
    auto_aim::Target debug_target(5, 2.5, 0.3, 0.08);
    debug_target.name = auto_aim::three;
    debug_target.armor_type = auto_aim::small;
    debug_target.predict(0.2);
    prediction.command.control = true;
    prediction.aim_point = {4.7, 0.2, 0.05};
    prediction.predicted_armor_point = {4.7, 0.2, 0.05};
    prediction.predicted_armor_yaw = 0.5;
    auto debug = simulation::prediction_overlay(debug_frame, prediction, {debug_target}, solver, true);
    int plates = 0;
    for (const auto & g : debug["graphics"]) {
      const auto label = g["label"].get<std::string>();
      if (g.value("kind", "") == "ekf_plate") ++plates;
      check(g.value("kind", "") == "ekf_plate" && label.empty(),
        "only unlabeled EKF plate outlines should be exported");
      check(g["color"] == nlohmann::json({1.0, 1.0, 1.0}), "EKF outline must be white");
      check(g["segments"].size() <= 4, "bounded graphic primitive");
    }
    check(plates == 4 && debug["graphics"].size() == 4, "only four estimated armor outlines expected");
    cv::Mat rendered = cv::Mat::zeros(1080, 1440, CV_8UC3);
    simulation::draw_tracking_graphics(rendered, debug);
    check(cv::norm(rendered, cv::NORM_INF) > 0, "camera graphics renderer drew nothing");
    check(simulation::prediction_overlay(debug_frame, prediction, {}, solver, true)["graphics"].empty(),
      "lost target retains EKF graphics");
    check(simulation::prediction_overlay(debug_frame, prediction, {debug_target}, solver, false)["graphics"].empty(),
      "invalid transport retains EKF graphics");
    // Translating targets must still export only armor outlines, without motion annotations.
    auto_aim::Armor moving = armor;
    moving.name = auto_aim::three; moving.type = auto_aim::small;
    moving.xyz_in_world = {4.7, 0, 0}; moving.ypr_in_world = {0, 0, 0};
    moving.ypd_in_world = tools::xyz2ypd(moving.xyz_in_world);
    auto_aim::Target translation(moving, std::chrono::steady_clock::now(), 0.3, 4,
      Eigen::VectorXd::Ones(11));
    for (int i = 1; i <= 30; ++i) {
      translation.predict(0.03);
      moving.xyz_in_world.y() = i * 0.03;
      moving.ypd_in_world = tools::xyz2ypd(moving.xyz_in_world);
      translation.update(moving);
    }
    debug = simulation::prediction_overlay(debug_frame, prediction, {translation}, solver, true);
    check(debug["graphics"].size() == 4, "moving target should retain all four armor outlines");
    for (const auto & g : debug["graphics"])
      check(g.value("kind", "") == "ekf_plate" && g["label"] == "" &&
        g["color"] == nlohmann::json({1.0, 1.0, 1.0}), "moving target exported unwanted annotations");
    if (argc == 3) {
      rendered.setTo(cv::Scalar(28, 28, 28));
      simulation::draw_tracking_graphics(rendered, debug);
      check(cv::imwrite(argv[2], rendered), "preview PNG write failed");
    }
    hero::Adapter adapter(argv[1]);
    const auto now = std::chrono::steady_clock::now();
    const auto decision = adapter.update({}, "lost", now, now, 15, 0, 0, true);
    check(!decision.command.control && !decision.command.shoot, "empty target produces active command");
    std::cout << "hero simulation geometry and command interface passed\n";
    return 0;
  } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
