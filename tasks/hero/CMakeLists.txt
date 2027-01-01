add_library(hero_core STATIC controller.cpp)
target_include_directories(hero_core PUBLIC "${PROJECT_SOURCE_DIR}/.")
target_compile_features(hero_core PUBLIC cxx_std_17)
target_link_libraries(hero_core PUBLIC tools_ballistics)

if(BUILD_TESTING)
  add_executable(hero_core_test ${PROJECT_SOURCE_DIR}/tests/hero_core_test.cpp)
  target_link_libraries(hero_core_test PRIVATE hero_core)
  add_test(NAME hero_core_test COMMAND hero_core_test)
endif()

if(NOT SP_HERO_CORE_ONLY)
  add_library(hero_adapter STATIC adapter.cpp)
  target_link_libraries(hero_adapter PUBLIC hero_core auto_aim io tools yaml-cpp
    Eigen3::Eigen ${OpenCV_LIBS} fmt::fmt spdlog::spdlog)
  add_executable(hero ${PROJECT_SOURCE_DIR}/src/hero.cpp)
  target_link_libraries(hero PRIVATE hero_adapter)
  add_executable(hero_replay ${PROJECT_SOURCE_DIR}/src/hero_replay.cpp)
  target_link_libraries(hero_replay PRIVATE hero_adapter)
  if(BUILD_TESTING)
    file(READ "${PROJECT_SOURCE_DIR}/configs/hero.yaml" hero_integration_profile)
    string(REPLACE "auto_fire: true" "auto_fire: false" hero_integration_profile "${hero_integration_profile}")
    string(REPLACE "temp_lost_hold_frames: 5" "temp_lost_hold_frames: 0" hero_integration_profile "${hero_integration_profile}")
    string(REPLACE "settle_frames: 1" "settle_frames: 5" hero_integration_profile "${hero_integration_profile}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/integration.yaml" "${hero_integration_profile}")
    add_executable(hero_integration_test ${PROJECT_SOURCE_DIR}/tests/hero_integration_test.cpp)
    target_link_libraries(hero_integration_test PRIVATE hero_adapter)
    add_test(NAME hero_integration_test COMMAND hero_integration_test ${CMAKE_CURRENT_BINARY_DIR}/integration.yaml)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      add_executable(hero_cboard_test ${PROJECT_SOURCE_DIR}/tests/hero_cboard_test.cpp)
      target_link_libraries(hero_cboard_test PRIVATE io tools Eigen3::Eigen
        ${OpenCV_LIBS} fmt::fmt spdlog::spdlog util)
      add_test(NAME hero_cboard_test COMMAND hero_cboard_test)
    endif()
    add_executable(hero_camera_exit_test ${PROJECT_SOURCE_DIR}/tests/hero_camera_exit_test.cpp)
    target_compile_definitions(hero_camera_exit_test PRIVATE HERO_CAMERA_TEST_WITH_IO_CAMERA=1)
    target_link_libraries(hero_camera_exit_test PRIVATE io tools ${OpenCV_LIBS} fmt::fmt spdlog::spdlog)
    add_test(NAME hero_camera_exit_test COMMAND hero_camera_exit_test)
    set_tests_properties(hero_camera_exit_test PROPERTIES TIMEOUT 15)

    add_executable(hero_yolov5_confidence_test
      ${PROJECT_SOURCE_DIR}/tests/hero_yolov5_confidence_test.cpp
      ${PROJECT_SOURCE_DIR}/tasks/auto_aim/yolos/yolov5.cpp
      ${PROJECT_SOURCE_DIR}/tasks/auto_aim/armor.cpp
      ${PROJECT_SOURCE_DIR}/tasks/auto_aim/classifier.cpp
      ${PROJECT_SOURCE_DIR}/tasks/auto_aim/detector.cpp)
    target_include_directories(hero_yolov5_confidence_test PRIVATE ${CIX_NOE_INCLUDE_DIR})
    target_link_libraries(hero_yolov5_confidence_test PRIVATE
      tools yaml-cpp ${OpenCV_LIBS} fmt::fmt spdlog::spdlog)
    add_test(NAME hero_yolov5_confidence_test COMMAND hero_yolov5_confidence_test ${PROJECT_SOURCE_DIR})
  endif()
endif()
