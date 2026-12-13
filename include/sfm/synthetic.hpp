// Synthetic scenes for unit tests and sanity benchmarks.
#pragma once

#include <cstdint>
#include <vector>

#include "sfm/bundle_adjustment.hpp"
#include "sfm/camera.hpp"

namespace sfm {

struct SyntheticOptions {
  int num_cameras = 8;
  int num_points = 300;
  double radius = 6.0;        // camera ring radius around the origin
  double arc = 1.2;           // total arc (radians) covered by the cameras
  double point_extent = 2.0;  // points uniform in [-e, e]^3
  double pixel_noise = 0.0;   // Gaussian std, pixels
  double outlier_ratio = 0.0; // fraction of observations replaced by random pixels
  bool planar = false;        // all points on the plane x = 0 (facing the cameras)
  int width = 1280;
  int height = 960;
  double focal = 1000.0;
  uint64_t seed = 7;
};

struct SyntheticScene {
  std::vector<Camera> cameras;
  std::vector<Vec3> points;
  std::vector<Observation> observations;  // only points visible in the image
  std::vector<char> is_outlier;           // per observation
};

// A pose looking from `center` towards `target` (pinhole convention).
SE3 look_at(const Vec3& center, const Vec3& target, const Vec3& up = Vec3(0, 0, 1));

SyntheticScene make_synthetic_scene(const SyntheticOptions& opts);

}  // namespace sfm
