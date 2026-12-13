// Absolute pose: P3P minimal solver, RANSAC and nonlinear refinement.
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "sfm/camera.hpp"
#include "sfm/lie.hpp"
#include "sfm/two_view.hpp"

namespace sfm {

// Real roots of a polynomial given by coefficients in ascending order
// (c[0] + c[1] x + ...), via the eigenvalues of the companion matrix,
// polished with Newton steps.
std::vector<double> real_polynomial_roots(const std::vector<double>& coeffs);

// P3P: unit bearing vectors f_i (camera frame) of world points X_i.
// Returns up to four world->camera poses consistent with the three rays.
// The solver eliminates the depth ratios u = s2/s1, v = s3/s1 from the three
// law-of-cosines equations, which leaves a quartic in v.
std::vector<SE3> p3p(const std::array<Vec3, 3>& f, const std::array<Vec3, 3>& X);

// Rigid alignment (Kabsch / Umeyama without scale): find R, t minimizing
// sum |dst_i - (R src_i + t)|^2.
SE3 align_rigid(const std::vector<Vec3>& src, const std::vector<Vec3>& dst);

struct PnPResult {
  SE3 pose;
  int num_inliers = 0;
  int iterations = 0;
  std::vector<char> inlier_mask;
};

// P3P inside RANSAC; `opts.threshold` is a pixel reprojection threshold.
// The best model is refined on its inliers with `refine_pose`.
std::optional<PnPResult> pnp_ransac(const std::vector<Vec2>& uv, const std::vector<Vec3>& X,
                                    const Intrinsics& K, const RansacOptions& opts);

// Levenberg-Marquardt on the 6-DoF pose with a Huber loss (delta in pixels,
// <= 0 disables it), using only correspondences with mask != 0.
// Returns the final RMS reprojection error of the used correspondences.
double refine_pose(const std::vector<Vec2>& uv, const std::vector<Vec3>& X, const Intrinsics& K,
                   const std::vector<char>& mask, SE3* pose, int max_iterations = 20,
                   double huber_delta = -1.0);

}  // namespace sfm
