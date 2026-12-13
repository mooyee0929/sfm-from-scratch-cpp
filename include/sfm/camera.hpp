// Camera model: pinhole with a single focal length and two radial
// distortion coefficients (the "SIMPLE_RADIAL"/"RADIAL" family in COLMAP,
// and the BAL model when `bal_convention` is true).
//
//   P = R X + t                      (world -> camera)
//   p = s * (P.x / P.z, P.y / P.z)   s = +1 (pinhole), -1 (BAL: camera looks down -z)
//   d = 1 + k1 |p|^2 + k2 |p|^4
//   uv = f * d * p + (cx, cy)
#pragma once

#include <Eigen/Core>
#include <optional>

#include "sfm/lie.hpp"

namespace sfm {

struct Intrinsics {
  double f = 1.0;
  double cx = 0.0;
  double cy = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  bool bal_convention = false;

  double sign() const { return bal_convention ? -1.0 : 1.0; }

  // Normalized image point (after the sign flip) -> pixel.
  Vec2 distort_and_scale(const Vec2& p) const {
    const double r2 = p.squaredNorm();
    const double d = 1.0 + k1 * r2 + k2 * r2 * r2;
    return Vec2(f * d * p.x() + cx, f * d * p.y() + cy);
  }

  // Point in camera frame -> pixel. Returns false if behind the camera.
  bool project(const Vec3& Pc, Vec2* uv) const {
    const double z = sign() * Pc.z();
    if (z <= 1e-12) return false;
    const Vec2 p(Pc.x() / Pc.z() * sign(), Pc.y() / Pc.z() * sign());
    *uv = distort_and_scale(p);
    return true;
  }

  // Pixel -> undistorted normalized coordinates (x, y) with z = 1 in the
  // pinhole convention. Distortion is inverted by fixed-point iteration.
  Vec2 unproject(const Vec2& uv) const {
    const Vec2 pd((uv.x() - cx) / f, (uv.y() - cy) / f);
    Vec2 p = pd;
    if (k1 != 0.0 || k2 != 0.0) {
      for (int i = 0; i < 20; ++i) {
        const double r2 = p.squaredNorm();
        const double d = 1.0 + k1 * r2 + k2 * r2 * r2;
        p = pd / d;
      }
    }
    return p * sign();
  }

  // Unit bearing vector in the camera frame.
  Vec3 bearing(const Vec2& uv) const {
    // unproject() returns pinhole-convention coordinates, so the ray is
    // (x, y, 1) in front of a pinhole camera and -(x, y, 1) for BAL.
    const Vec2 p = unproject(uv);
    return (Vec3(p.x(), p.y(), 1.0) * sign()).normalized();
  }
};

// Camera pose + intrinsics.
struct Camera {
  SE3 pose;  // world -> camera
  Intrinsics K;

  bool project(const Vec3& Xw, Vec2* uv) const { return K.project(pose * Xw, uv); }
};

// Reprojection residual and its analytic Jacobian.
//   residual r = project(Exp(dw) R X + t + dt, intr) - obs
// J_pose: 2x6 w.r.t. [dt (3), dw (3)] with left perturbation of R.
// J_intr: 2x3 w.r.t. [f, k1, k2].
// J_point: 2x3 w.r.t. X.
// Returns false if the point is behind the camera (no residual).
bool reprojection_jacobian(const Mat3& R, const Vec3& t, const Intrinsics& K, const Vec3& X,
                           const Vec2& obs, Vec2* residual,
                           Eigen::Matrix<double, 2, 6>* J_pose,
                           Eigen::Matrix<double, 2, 3>* J_intr,
                           Eigen::Matrix<double, 2, 3>* J_point);

}  // namespace sfm
