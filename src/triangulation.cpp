#include "sfm/triangulation.hpp"

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>

namespace sfm {

Vec3 triangulate_dlt(const std::vector<SE3>& poses, const std::vector<Vec2>& x) {
  const int n = static_cast<int>(poses.size());
  Eigen::MatrixXd A(2 * n, 4);
  for (int i = 0; i < n; ++i) {
    const Mat34 P = poses[i].matrix3x4();
    Eigen::RowVector4d r1 = x[i].x() * P.row(2) - P.row(0);
    Eigen::RowVector4d r2 = x[i].y() * P.row(2) - P.row(1);
    A.row(2 * i) = r1 / std::max(r1.norm(), 1e-12);
    A.row(2 * i + 1) = r2 / std::max(r2.norm(), 1e-12);
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
  const Eigen::Vector4d Xh = svd.matrixV().col(3);
  if (std::abs(Xh(3)) < 1e-14) {
    return Vec3::Constant(std::numeric_limits<double>::quiet_NaN());
  }
  return Xh.head<3>() / Xh(3);
}

double refine_point(const std::vector<Camera>& cams, const std::vector<Vec2>& uv, Vec3* X,
                    int max_iterations) {
  auto cost = [&](const Vec3& P, int* valid) {
    double c = 0.0;
    *valid = 0;
    for (size_t i = 0; i < cams.size(); ++i) {
      Vec2 r;
      if (!reprojection_jacobian(cams[i].pose.R, cams[i].pose.t, cams[i].K, P, uv[i], &r, nullptr,
                                 nullptr, nullptr))
        continue;
      c += r.squaredNorm();
      ++*valid;
    }
    return c;
  };
  int valid = 0;
  double c = cost(*X, &valid);
  double lambda = 1e-3;
  for (int it = 0; it < max_iterations; ++it) {
    Mat3 H = Mat3::Zero();
    Vec3 g = Vec3::Zero();
    for (size_t i = 0; i < cams.size(); ++i) {
      Vec2 r;
      Eigen::Matrix<double, 2, 3> J;
      if (!reprojection_jacobian(cams[i].pose.R, cams[i].pose.t, cams[i].K, *X, uv[i], &r,
                                 nullptr, nullptr, &J))
        continue;
      H.noalias() += J.transpose() * J;
      g.noalias() += J.transpose() * r;
    }
    bool improved = false;
    for (int tries = 0; tries < 5 && !improved; ++tries) {
      Mat3 Hd = H;
      Hd.diagonal() *= (1.0 + lambda);
      const Vec3 dx = Hd.ldlt().solve(-g);
      const Vec3 Xn = *X + dx;
      int vn = 0;
      const double cn = cost(Xn, &vn);
      if (vn == valid && cn < c) {
        *X = Xn;
        const double rel = (c - cn) / std::max(c, 1e-30);
        c = cn;
        lambda = std::max(lambda * 0.1, 1e-9);
        improved = true;
        if (rel < 1e-10) it = max_iterations;
      } else {
        lambda *= 10.0;
      }
    }
    if (!improved) break;
  }
  return valid > 0 ? std::sqrt(c / valid) : std::numeric_limits<double>::infinity();
}

double triangulation_angle(const Vec3& c1, const Vec3& c2, const Vec3& X) {
  const Vec3 a = (X - c1).normalized();
  const Vec3 b = (X - c2).normalized();
  return std::acos(std::clamp(a.dot(b), -1.0, 1.0));
}

}  // namespace sfm
