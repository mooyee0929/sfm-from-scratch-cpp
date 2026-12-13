// SO(3) / SE(3) utilities built on Eigen.
//
// Conventions used throughout the library:
//   * Rotations are stored either as 3x3 matrices or as angle-axis vectors
//     (omega = theta * axis), which is also what BAL and Ceres use.
//   * A camera pose (R, t) maps world points into the camera frame:
//       X_cam = R * X_world + t.
//   * Perturbations are applied on the left: R <- Exp(delta) * R.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace sfm {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;
using Mat34 = Eigen::Matrix<double, 3, 4>;

// Skew-symmetric matrix [v]_x such that [v]_x * w = v x w.
Mat3 hat(const Vec3& v);
// Inverse of hat for a skew-symmetric matrix.
Vec3 vee(const Mat3& m);

// SO(3) exponential map (Rodrigues' formula); numerically safe near zero.
Mat3 so3_exp(const Vec3& omega);
// SO(3) logarithm, returns omega with |omega| in [0, pi].
Vec3 so3_log(const Mat3& R);
// Left Jacobian of SO(3): Exp(omega + d) ~= Exp(J_l(omega) d) Exp(omega).
Mat3 so3_left_jacobian(const Vec3& omega);

// Project a near-rotation matrix to the closest rotation (in Frobenius norm).
Mat3 orthonormalize(const Mat3& M);

// Angle in radians between two rotations.
double rotation_angle(const Mat3& R1, const Mat3& R2);

// Rigid transform X' = R X + t.
struct SE3 {
  Mat3 R = Mat3::Identity();
  Vec3 t = Vec3::Zero();

  SE3() = default;
  SE3(const Mat3& R_, const Vec3& t_) : R(R_), t(t_) {}

  Vec3 operator*(const Vec3& X) const { return R * X + t; }
  SE3 operator*(const SE3& o) const { return SE3(R * o.R, R * o.t + t); }
  SE3 inverse() const { return SE3(R.transpose(), -R.transpose() * t); }
  Mat4 matrix() const;
  Mat34 matrix3x4() const;
  // Camera center in world coordinates when this is a world->camera pose.
  Vec3 center() const { return -R.transpose() * t; }

  // SE(3) exponential map; xi = [rho; omega] (translation part first).
  static SE3 exp(const Vec6& xi);
  Vec6 log() const;
};

}  // namespace sfm
