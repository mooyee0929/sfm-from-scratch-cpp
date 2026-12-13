// COLMAP text model I/O (cameras.txt, images.txt, points3D.txt).
// Supported camera models: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL.
#pragma once

#include <string>

#include "sfm/bundle_adjustment.hpp"
#include "sfm/reconstruction.hpp"

namespace sfm {

void write_colmap_text(const Reconstruction& rec, const std::string& dir);
// Reads a COLMAP text model. Keypoints with POINT3D_ID -1 are kept.
Reconstruction read_colmap_text(const std::string& dir);

// Convert a BAL problem to a reconstruction usable by COLMAP (RADIAL model).
// BAL cameras look down -z; mirroring the world and the camera frames by
// D = diag(1, 1, -1) gives R' = D R D, t' = D t, X' = D X, which keeps every
// reprojection residual identical while depths become positive.
Reconstruction bal_to_reconstruction(const BAProblem& p);

// Convert a reconstruction (registered images, all points) to a BA problem.
// `image_ids` and `point_ids` receive the mapping from problem indices.
BAProblem reconstruction_to_problem(const Reconstruction& rec, std::vector<int>* image_ids,
                                    std::vector<int>* point_ids);

}  // namespace sfm
