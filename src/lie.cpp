#include "sfm/lie.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace sfm {

Mat3 hat(const Vec3& v) {
  Mat3 m;
  m << 0, -v.z(), v.y(),
       v.z(), 0, -v.x(),
       -v.y(), v.x(), 0;
  return m;
}

Vec3 vee(const Mat3& m) { return Vec3(m(2, 1), m(0, 2), m(1, 0)); }

Mat3 so3_exp(const Vec3& omega) {
  const double theta2 = omega.squaredNorm();
  const Mat3 W = hat(omega);
  if (theta2 < 1e-12) {
    // Second-order Taylor expansion.
    return Mat3::Identity() + W + 0.5 * W * W;
  }
  const double theta = std::sqrt(theta2);
  const double a = std::sin(theta) / theta;
  const double b = (1.0 - std::cos(theta)) / theta2;
  return Mat3::Identity() + a * W + b * W * W;
}

Vec3 so3_log(const Mat3& R) {
  const double cos_theta = std::clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  if (theta < 1e-6) {
    // R ~= I + [w]_x
    return vee(R - R.transpose()) * 0.5;
  }
  if (M_PI - theta < 1e-2) {
    // Near pi, sin(theta) -> 0 and the antisymmetric part loses precision.
    // Use the symmetric part instead: R + R^T = 2 cos(theta) I + 2 (1 - cos(theta)) a a^T.
    const Mat3 aaT = (R + R.transpose() - 2.0 * cos_theta * Mat3::Identity()) /
                     (2.0 * (1.0 - cos_theta));
    int k = 0;
    aaT.diagonal().maxCoeff(&k);
    Vec3 axis = aaT.col(k) / std::sqrt(std::max(aaT(k, k), 1e-300));
    axis.normalize();
    // The antisymmetric part 2 sin(theta) a fixes the sign (when not exactly pi).
    if (vee(R - R.transpose()).dot(axis) < 0) axis = -axis;
    return axis * theta;
  }
  return vee(R - R.transpose()) * (theta / (2.0 * std::sin(theta)));
}

Mat3 so3_left_jacobian(const Vec3& omega) {
  const double theta2 = omega.squaredNorm();
  const Mat3 W = hat(omega);
  if (theta2 < 1e-12) return Mat3::Identity() + 0.5 * W + W * W / 6.0;
  const double theta = std::sqrt(theta2);
  const double a = (1.0 - std::cos(theta)) / theta2;
  const double b = (theta - std::sin(theta)) / (theta2 * theta);
  return Mat3::Identity() + a * W + b * W * W;
}

Mat3 orthonormalize(const Mat3& M) {
  Eigen::JacobiSVD<Mat3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Mat3 R = svd.matrixU() * svd.matrixV().transpose();
  if (R.determinant() < 0) {
    Mat3 U = svd.matrixU();
    U.col(2) *= -1;
    R = U * svd.matrixV().transpose();
  }
  return R;
}

double rotation_angle(const Mat3& R1, const Mat3& R2) {
  // atan2(sin, cos) instead of acos(cos): acos loses about half the digits near 0
  // (an input error of 1e-16 becomes ~1.5e-8 rad), while the skew part gives sin directly.
  const Mat3 R = R1.transpose() * R2;
  const Vec3 w(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  const double s = 0.5 * w.norm();
  const double c = 0.5 * (R.trace() - 1.0);
  return std::atan2(s, c);
}

Mat4 SE3::matrix() const {
  Mat4 T = Mat4::Identity();
  T.topLeftCorner<3, 3>() = R;
  T.topRightCorner<3, 1>() = t;
  return T;
}

Mat34 SE3::matrix3x4() const {
  Mat34 P;
  P.leftCols<3>() = R;
  P.col(3) = t;
  return P;
}

SE3 SE3::exp(const Vec6& xi) {
  const Vec3 rho = xi.head<3>();
  const Vec3 omega = xi.tail<3>();
  return SE3(so3_exp(omega), so3_left_jacobian(omega) * rho);
}

Vec6 SE3::log() const {
  const Vec3 omega = so3_log(R);
  Vec6 xi;
  xi.head<3>() = so3_left_jacobian(omega).inverse() * t;
  xi.tail<3>() = omega;
  return xi;
}

}  // namespace sfm
