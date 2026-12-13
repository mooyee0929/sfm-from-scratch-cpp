cmake_minimum_required(VERSION 3.18)
project(sfm_from_scratch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SFM_BUILD_TESTS "Build unit tests (fetches Catch2)" ON)
option(SFM_BUILD_PYTHON "Build pybind11 bindings" OFF)

find_package(OpenMP QUIET)

# Eigen: prefer an installed package config, fall back to EIGEN3_DIR / Eigen3_ROOT.
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  find_path(EIGEN3_INCLUDE_DIR Eigen/Core
            HINTS $ENV{EIGEN3_DIR} $ENV{Eigen3_ROOT}
            PATH_SUFFIXES include/eigen3 eigen3)
  if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen3 not found")
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${EIGEN3_INCLUDE_DIR})
endif()

add_library(sfm
  src/lie.cpp
  src/camera.cpp
  src/two_view.cpp
  src/triangulation.cpp
  src/pnp.cpp
  src/bundle_adjustment.cpp
  src/bal.cpp
  src/synthetic.cpp
  src/features_io.cpp
  src/reconstruction.cpp
  src/colmap_io.cpp
  src/incremental_sfm.cpp
)
target_include_directories(sfm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sfm PUBLIC Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sfm PUBLIC OpenMP::OpenMP_CXX)
endif()
target_compile_options(sfm PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>)

# `sfm reconstruct <images> -o <model>` / `sfm map <features.bin> -o <model>`
add_executable(sfm_cli apps/sfm_cli.cpp)
target_link_libraries(sfm_cli PRIVATE sfm)
set_target_properties(sfm_cli PROPERTIES OUTPUT_NAME sfm)
target_compile_definitions(sfm_cli PRIVATE SFM_PYTHON_DIR="${CMAKE_CURRENT_SOURCE_DIR}/python")

add_executable(bal_bench apps/bal_bench.cpp)
target_link_libraries(bal_bench PRIVATE sfm)

install(TARGETS sfm_cli bal_bench RUNTIME DESTINATION bin)

if(SFM_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.7.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(Catch2)
  add_executable(sfm_tests
    tests/test_lie.cpp
    tests/test_camera.cpp
    tests/test_two_view.cpp
    tests/test_triangulation.cpp
    tests/test_pnp.cpp
    tests/test_bundle_adjustment.cpp
    tests/test_reconstruction.cpp
  )
  target_link_libraries(sfm_tests PRIVATE sfm Catch2::Catch2WithMain)
  include(CTest)
  list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  include(Catch)
  catch_discover_tests(sfm_tests)
endif()

if(SFM_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_sfm python/bindings.cpp)
  target_link_libraries(_sfm PRIVATE sfm)
  # Place the extension next to the pure-Python package (python/sfm_py).
  set_target_properties(_sfm PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/sfm_py)
endif()
