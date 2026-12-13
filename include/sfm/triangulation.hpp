// Multi-view triangulation: linear DLT and nonlinear (Gauss-Newton)
// refinement of the reprojection error.
#pragma once

#include <vector>

#include "sfm/camera.hpp"
#include "sfm/lie.hpp"

namespace sfm {

// Linear triangulation from >= 2 views. `x` are normalized image coordinates
// (pinhole convention, z = 1) and `poses` are world->camera poses.
// Each row of the DLT system is normalized before the SVD.
Vec3 triangulate_dlt(const std::vector<SE3>& poses, const std::vector<Vec2>& x);

// Gauss-Newton refinement of a 3D point on the pixel reprojection error.
// Returns the final RMS reprojection error in pixels.
double refine_point(const std::vector<Camera>& cams, const std::vector<Vec2>& uv, Vec3* X,
                    int max_iterations = 10);

// Triangulation angle (radians) at X between rays from camera centers c1, c2.
double triangulation_angle(const Vec3& c1, const Vec3& c2, const Vec3& X);

// Depth of X in a camera (z in the camera frame, pinhole convention).
inline double depth(const SE3& pose, const Vec3& X) { return (pose * X).z(); }

}  // namespace sfm
