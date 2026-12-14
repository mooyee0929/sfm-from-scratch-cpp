// Sparse reconstruction model (cameras, images with keypoints, 3D points with tracks).
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "sfm/bundle_adjustment.hpp"
#include "sfm/camera.hpp"

namespace sfm {

struct CameraModel {
  int id = 0;
  std::string model = "RADIAL";  // COLMAP model name used when writing
  int width = 0;
  int height = 0;
  Intrinsics K;
  double fy = 0.0;               // only for PINHOLE models read from disk (0: same as f)
};

struct Image {
  int id = 0;
  std::string name;
  int camera_id = 0;
  SE3 pose;                      // world -> camera
  bool registered = false;
  std::vector<Vec2> keypoints;
  std::vector<int> point3d;      // per keypoint: id of the triangulated point or -1
};

struct TrackElement {
  int image_id = 0;
  int keypoint = 0;
};

struct Point3D {
  Vec3 X = Vec3::Zero();
  std::array<unsigned char, 3> color = {128, 128, 128};
  double error = 0.0;            // mean reprojection error (pixels)
  std::vector<TrackElement> track;
};

struct Reconstruction {
  std::map<int, CameraModel> cameras;
  std::map<int, Image> images;
  std::map<int, Point3D> points;
  int next_point_id = 1;

  int add_point(const Point3D& p);
  void delete_point(int id);
  // Remove one observation of a point; deletes the point if < 2 remain.
  void delete_observation(int image_id, int keypoint);
  int num_registered() const;
  double mean_reprojection_error() const;
  double mean_track_length() const;
  size_t num_observations() const;
  // Recompute Point3D::error from the current poses.
  void update_point_errors();
};

}  // namespace sfm
