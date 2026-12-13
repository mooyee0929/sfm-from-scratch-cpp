#include "sfm/camera.hpp"

namespace sfm {

bool reprojection_jacobian(const Mat3& R, const Vec3& t, const Intrinsics& K, const Vec3& X,
                           const Vec2& obs, Vec2* residual,
                           Eigen::Matrix<double, 2, 6>* J_pose,
                           Eigen::Matrix<double, 2, 3>* J_intr,
                           Eigen::Matrix<double, 2, 3>* J_point) {
  const Vec3 Pr = R * X;
  const Vec3 P = Pr + t;
  const double s = K.sign();
  if (s * P.z() <= 1e-12) return false;

  const double iz = 1.0 / P.z();
  const double x = s * P.x() * iz;
  const double y = s * P.y() * iz;
  const double r2 = x * x + y * y;
  const double d = 1.0 + K.k1 * r2 + K.k2 * r2 * r2;
  const double dd = K.k1 + 2.0 * K.k2 * r2;  // d(d)/d(r2)

  if (residual) {
    *residual = Vec2(K.f * d * x + K.cx - obs.x(), K.f * d * y + K.cy - obs.y());
  }
  if (!J_pose && !J_intr && !J_point) return true;

  // d(uv)/d(p), p = (x, y)
  Eigen::Matrix2d duv_dp;
  duv_dp << d + 2.0 * x * x * dd, 2.0 * x * y * dd,
            2.0 * x * y * dd, d + 2.0 * y * y * dd;
  duv_dp *= K.f;

  // d(p)/d(P)
  Eigen::Matrix<double, 2, 3> dp_dP;
  dp_dP << iz, 0.0, -P.x() * iz * iz,
           0.0, iz, -P.y() * iz * iz;
  dp_dP *= s;

  const Eigen::Matrix<double, 2, 3> J_P = duv_dp * dp_dP;

  if (J_pose) {
    J_pose->leftCols<3>() = J_P;                 // d/dt
    J_pose->rightCols<3>() = -J_P * hat(Pr);     // d/d(omega), left perturbation
  }
  if (J_point) *J_point = J_P * R;
  if (J_intr) {
    (*J_intr) << d * x, K.f * x * r2, K.f * x * r2 * r2,
                 d * y, K.f * y * r2, K.f * y * r2 * r2;
  }
  return true;
}

}  // namespace sfm
