cmake_minimum_required(VERSION 3.10)
project(adas_yolov3_object_detection CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/include)

# --- Core library (Detector + RiskAssessment + Utils), reused by the app and tests ---
add_library(adas_core
    src/Detector.cpp
    src/RiskAssessment.cpp
    src/Utils.cpp
)
target_link_libraries(adas_core PUBLIC ${OpenCV_LIBS})

# --- Main executable ---
add_executable(adas_detector src/main.cpp)
target_link_libraries(adas_detector PRIVATE adas_core)

# --- Unit tests (no external test framework required) ---
enable_testing()
add_executable(adas_tests test/test_risk_assessment.cpp)
target_link_libraries(adas_tests PRIVATE adas_core)
add_test(NAME RiskAssessmentTests COMMAND adas_tests)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "Build type:     ${CMAKE_BUILD_TYPE}")
