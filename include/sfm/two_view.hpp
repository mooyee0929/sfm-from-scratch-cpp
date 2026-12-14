// Two-view geometry: normalized 8-point (F and E), 4-point homography,
// RANSAC, essential matrix decomposition and cheirality check.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "sfm/lie.hpp"

namespace sfm {

struct RansacOptions {
  double threshold = 1.0;    // inlier threshold, in the units of the input points
  double confidence = 0.999;
  int min_iterations = 50;
  int max_iterations = 10000;
  uint64_t seed = 42;
  // MSAC: rank models by sum(min(e^2, t^2)) instead of the inlier count.
  bool msac = false;
  // LO-RANSAC (Chum et al. 2003): whenever a new best model appears, fit
  // non-minimal samples drawn from its inliers and run iterative least squares
  // with a shrinking threshold; keep whatever scores better.
  bool lo = false;
  int lo_samples = 10;          // inner non-minimal samples per new best model
  int lo_sample_size = 14;      // points per inner sample (capped by the inlier count)
};

struct RansacReport {
  int iterations = 0;
  int num_inliers = 0;
  std::vector<char> inlier_mask;
};

// --- Minimal / linear solvers -------------------------------------------

// Normalized 8-point algorithm (Hartley normalization) on pixel coordinates.
// Needs >= 8 correspondences. Result has rank 2 and unit Frobenius norm.
Mat3 fundamental_8point(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2);

// 8-point on normalized (calibrated) image coordinates, projected onto the
// essential manifold (singular values (1, 1, 0)).
Mat3 essential_8point(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2);

// Five-point essential matrix solver (minimal case, 5 correspondences in
// normalized coordinates). Returns up to 10 real solutions. The null space of
// the epipolar constraints gives E = x X + y Y + z Z + W; det(E) = 0 and
// 2 E E^T E - tr(E E^T) E = 0 give 10 cubics in (x, y, z). Gauss-Jordan
// elimination of their 10 x 20 coefficient matrix expresses every cubic
// monomial in the basis {x^2, xy, xz, y^2, yz, z^2, x, y, z, 1}, which yields
// the action matrix of multiplication by x; its eigenvectors are the roots.
std::vector<Mat3> essential_5point(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2);

// Normalized DLT homography x2 ~ H x1 from >= 4 correspondences.
Mat3 homography_dlt(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2);

// --- Errors ----------------------------------------------------------------

// Squared Sampson distance of x2^T F x1 = 0 (first-order geometric error).
double sampson_error_sq(const Mat3& F, const Vec2& x1, const Vec2& x2);
// Symmetric squared transfer error of a homography (max of both directions).
double homography_error_sq(const Mat3& H, const Vec2& x1, const Vec2& x2);

// --- RANSAC ------------------------------------------------------------------

// Number of RANSAC iterations needed for `confidence` given an inlier ratio.
int ransac_required_iterations(double inlier_ratio, int sample_size, double confidence);

std::optional<Mat3> estimate_fundamental_ransac(const std::vector<Vec2>& x1,
                                                const std::vector<Vec2>& x2,
                                                const RansacOptions& opts, RansacReport* report);
// Inputs are normalized image coordinates; threshold is in normalized units
// (pixel threshold / focal length). Minimal samples use the 5-point solver,
// the inlier refit uses the 8-point algorithm.
std::optional<Mat3> estimate_essential_ransac(const std::vector<Vec2>& x1,
                                              const std::vector<Vec2>& x2,
                                              const RansacOptions& opts, RansacReport* report);
std::optional<Mat3> estimate_homography_ransac(const std::vector<Vec2>& x1,
                                               const std::vector<Vec2>& x2,
                                               const RansacOptions& opts, RansacReport* report);

// --- Pose from E ----------------------------------------------------------

Mat3 essential_from_pose(const Mat3& R, const Vec3& t);
Mat3 fundamental_from_essential(const Mat3& E, const Mat3& K1, const Mat3& K2);

// The four (R, t) candidates of an essential matrix; |t| = 1.
void decompose_essential(const Mat3& E, Mat3* R1, Mat3* R2, Vec3* t);

struct RelativePose {
  Mat3 R = Mat3::Identity();  // camera 2 pose relative to camera 1: X2 = R X1 + t
  Vec3 t = Vec3::Zero();
  int num_in_front = 0;       // correspondences triangulated in front of both cameras
  std::vector<char> in_front_mask;
};

// Choose among the four decompositions by the cheirality test on the
// correspondences selected by `mask` (all if empty). Normalized coordinates.
RelativePose recover_pose(const Mat3& E, const std::vector<Vec2>& x1, const std::vector<Vec2>& x2,
                          const std::vector<char>& mask = {});

}  // namespace sfm
