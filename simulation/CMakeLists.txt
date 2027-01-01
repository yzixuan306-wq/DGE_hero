find_package(OpenCV 4 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(fmt REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
if(DEFINED OpenVINO_GLIBCXX_USE_CXX11_ABI AND NOT OpenVINO_GLIBCXX_USE_CXX11_ABI STREQUAL "1")
  message(FATAL_ERROR "hero_sim requires an ABI-1 OpenVINO C++ runtime")
endif()
find_package(Threads REQUIRED)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Talos mmap requires Linux")
endif()
set(SIM_ROOT "${PROJECT_SOURCE_DIR}")
add_library(hero_sim_core STATIC
  ${SIM_ROOT}/tasks/auto_aim/armor.cpp
  ${SIM_ROOT}/tasks/auto_aim/classifier.cpp
  ${SIM_ROOT}/tasks/auto_aim/detector.cpp
  ${SIM_ROOT}/tasks/auto_aim/solver.cpp
  ${SIM_ROOT}/tasks/auto_aim/tracker.cpp
  ${SIM_ROOT}/tasks/auto_aim/target.cpp
  ${SIM_ROOT}/tasks/hero/adapter.cpp
  ${SIM_ROOT}/tasks/hero/controller.cpp
  ${SIM_ROOT}/tools/ballistics.cpp
  ${SIM_ROOT}/tools/math_tools.cpp
  ${SIM_ROOT}/tools/extended_kalman_filter.cpp
  ${SIM_ROOT}/tools/img_tools.cpp
  ${SIM_ROOT}/tools/logger.cpp
  ${SIM_ROOT}/tools/exiter.cpp
  inference/yolo.cpp inference/yolo11.cpp inference/yolov5.cpp inference/yolov8.cpp
  talos_client.cpp runtime.cpp)
target_include_directories(hero_sim_core PUBLIC "${SIM_ROOT}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(hero_sim_core PUBLIC Eigen3::Eigen ${OpenCV_LIBS} fmt::fmt
  spdlog::spdlog yaml-cpp openvino::runtime nlohmann_json::nlohmann_json Threads::Threads)
add_executable(hero_sim "${SIM_ROOT}/src/hero.cpp")
target_compile_definitions(hero_sim PRIVATE SP_HERO_SIM=1)
target_link_libraries(hero_sim PRIVATE hero_sim_core)
set_target_properties(hero_sim PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(BUILD_TESTING)
  file(READ "${SIM_ROOT}/configs/hero_sim.yaml" integration_profile)
  string(REPLACE "auto_fire: true" "auto_fire: false" integration_profile "${integration_profile}")
  string(REPLACE "enemy_color: blue" "enemy_color: red" integration_profile "${integration_profile}")
  string(REPLACE "temp_lost_hold_frames: 5" "temp_lost_hold_frames: 0" integration_profile "${integration_profile}")
  string(REPLACE "settle_frames: 1" "settle_frames: 5" integration_profile "${integration_profile}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/integration.yaml" "${integration_profile}")
  foreach(test hero_core_test hero_integration_test hero_sim_transport_test hero_sim_interface_test hero_stability_test hero_association_test hero_plate_selection_test hero_acquisition_test)
    add_executable(${test} "${SIM_ROOT}/tests/${test}.cpp")
    target_link_libraries(${test} PRIVATE hero_sim_core)
    if(test STREQUAL "hero_integration_test")
      add_test(NAME ${test} COMMAND ${test} "${CMAKE_CURRENT_BINARY_DIR}/integration.yaml")
    else()
      add_test(NAME ${test} COMMAND ${test} "${SIM_ROOT}/configs/hero_sim.yaml")
    endif()
  endforeach()
  add_executable(hero_camera_exit_test "${SIM_ROOT}/tests/hero_camera_exit_test.cpp")
  target_link_libraries(hero_camera_exit_test PRIVATE hero_sim_core)
  add_test(NAME hero_camera_exit_test COMMAND hero_camera_exit_test)
  set_tests_properties(hero_camera_exit_test PROPERTIES TIMEOUT 15)

  add_executable(hero_yolov5_confidence_test
    "${SIM_ROOT}/tests/hero_yolov5_confidence_test.cpp"
    "${SIM_ROOT}/tasks/auto_aim/yolos/yolov5.cpp")
  target_include_directories(hero_yolov5_confidence_test PRIVATE "${SIM_ROOT}/tests/stubs")
  target_link_libraries(hero_yolov5_confidence_test PRIVATE hero_sim_core)
  add_test(NAME hero_yolov5_confidence_test COMMAND hero_yolov5_confidence_test "${SIM_ROOT}")

  add_executable(hero_sim_fix_test "${SIM_ROOT}/tests/hero_sim_fix_test.cpp")
  target_link_libraries(hero_sim_fix_test PRIVATE hero_sim_core)
  add_test(NAME hero_sim_fix_test COMMAND hero_sim_fix_test "${SIM_ROOT}")
  set_tests_properties(hero_sim_fix_test PROPERTIES TIMEOUT 30)
endif()
