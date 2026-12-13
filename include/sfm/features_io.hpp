// Binary exchange format between the Python feature front-end (SIFT + matching
// with OpenCV) and the C++ geometry pipeline.
//
// Layout (little endian):
//   char[4] "SFMF", uint32 version (=1), uint32 num_images
//   per image: uint32 name_len, name bytes, uint32 width, uint32 height,
//              float64 focal_prior (<= 0: unknown), float64 cx, float64 cy,
//              uint32 camera_group, uint32 num_keypoints,
//              float32 xy[num_keypoints][2], uint8 rgb[num_keypoints][3]
//   uint32 num_pairs
//   per pair:  uint32 i, uint32 j, uint32 num_matches, uint32 idx[num_matches][2]
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sfm/lie.hpp"

namespace sfm {

struct FeatureImage {
  std::string name;
  int width = 0;
  int height = 0;
  double focal_prior = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  int camera_group = 0;  // images with the same group share intrinsics
  std::vector<Vec2> keypoints;
  std::vector<std::array<unsigned char, 3>> colors;
};

struct FeatureMatches {
  int i = 0;
  int j = 0;
  std::vector<std::array<int, 2>> matches;  // keypoint index in image i, image j
};

struct FeatureDatabase {
  std::vector<FeatureImage> images;
  std::vector<FeatureMatches> pairs;
};

FeatureDatabase read_features(const std::string& path);
void write_features(const FeatureDatabase& db, const std::string& path);

}  // namespace sfm
