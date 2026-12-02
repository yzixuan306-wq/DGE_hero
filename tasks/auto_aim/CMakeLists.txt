cmake_minimum_required(VERSION 3.16)

add_subdirectory(planner/tinympc)

find_path(CIX_NOE_INCLUDE_DIR npu/cix_noe_standard_api.h
  PATHS /usr/share/cix/include /usr/include /usr/local/include
  REQUIRED
)

add_library(auto_aim OBJECT 
    armor.cpp
    classifier.cpp 
    detector.cpp
    solver.cpp
    aimer.cpp
    target.cpp
    tracker.cpp
    voter.cpp
    shooter.cpp
    yolo.cpp
    yolos/noe_engine.cpp
    yolos/yolov5.cpp
    yolos/yolov8.cpp
    yolos/yolo11.cpp
    multithread/commandgener.cpp
    multithread/mt_detector.cpp
    planner/planner.cpp
)

target_include_directories(auto_aim PUBLIC ${CIX_NOE_INCLUDE_DIR})
target_link_libraries(auto_aim PUBLIC io tinympcstatic dl pthread rt)
