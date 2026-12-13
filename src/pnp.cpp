#include "sfm/pnp.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

namespace sfm {

namespace {

using Poly = std::vector<double>;  // ascending coefficients

Poly poly_mul(const Poly& a, const Poly& b) {
  Poly r(a.size() + b.size() - 1, 0.0);
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < b.size(); ++j) r[i + j] += a[i] * b[j];
  return r;
}

Poly poly_add(const Poly& a, const Poly& b, double sb = 1.0) {
  Poly r(std::max(a.size(), b.size()), 0.0);
  for (size_t i = 0; i < a.size(); ++i) r[i] += a[i];
  for (size_t i = 0; i < b.size(); ++i) r[i] += sb * b[i];
  return r;
}

Poly poly_scale(const Poly& a, double s) {
  Poly r = a;
  for (double& x : r) x *= s;
  return r;
}

double poly_eval(const Poly& c, double x) {
  double v = 0.0;
  for (size_t i = c.size(); i-- > 0;) v = v * x + c[i];
  return v;
}

double poly_eval_deriv(const Poly& c, double x) {
  double v = 0.0;
  for (size_t i = c.size(); i-- > 1;) v = v * x + static_cast<double>(i) * c[i];
  return v;
}

}  // namespace

std::vector<double> real_polynomial_roots(const std::vector<double>& coeffs) {
  Poly c = coeffs;
  double scale = 0.0;
  for (double x : c) scale = std::max(scale, std::abs(x));
  if (scale == 0.0) return {};
  while (c.size() > 1 && std::abs(c.back()) < 1e-12 * scale) c.pop_back();
  const int deg = static_cast<int>(c.size()) - 1;
  if (deg < 1) return {};
  if (deg == 1) return {-c[0] / c[1]};

  Eigen::MatrixXd C = Eigen::MatrixXd::Zero(deg, deg);
  for (int i = 1; i < deg; ++i) C(i, i - 1) = 1.0;
  for (int i = 0; i < deg; ++i) C(i, deg - 1) = -c[i] / c[deg];
  Eigen::EigenSolver<Eigen::MatrixXd> es(C, false);
  std::vector<double> roots;
  for (int i = 0; i < deg; ++i) {
    const std::complex<double> z = es.eigenvalues()(i);
    if (std::abs(z.imag()) > 1e-6 * std::max(1.0, std::abs(z))) continue;
    double x = z.real();
    for (int k = 0; k < 5; ++k) {  // Newton polishing
      const double d = poly_eval_deriv(c, x);
      if (std::abs(d) < 1e-300) break;
      x -= poly_eval(c, x) / d;
    }
    roots.push_back(x);
  }
  return roots;
}

SE3 align_rigid(const std::vector<Vec3>& src, const std::vector<Vec3>& dst) {
  Vec3 cs = Vec3::Zero(), cd = Vec3::Zero();
  for (size_t i = 0; i < src.size(); ++i) {
    cs += src[i];
    cd += dst[i];
  }
  cs /= static_cast<double>(src.size());
  cd /= static_cast<double>(dst.size());
  Mat3 H = Mat3::Zero();
  for (size_t i = 0; i < src.size(); ++i) H += (src[i] - cs) * (dst[i] - cd).transpose();
  Eigen::JacobiSVD<Mat3> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Mat3 D = Mat3::Identity();
  if ((svd.matrixV() * svd.matrixU().transpose()).determinant() < 0) D(2, 2) = -1.0;
  const Mat3 R = svd.matrixV() * D * svd.matrixU().transpose();
  return SE3(R, cd - R * cs);
}

std::vector<SE3> p3p(const std::array<Vec3, 3>& f_in, const std::array<Vec3, 3>& X) {
  std::array<Vec3, 3> f;
  for (int i = 0; i < 3; ++i) f[i] = f_in[i].normalized();
  const double ca = f[1].dot(f[2]);  // angle opposite side a = |X2 - X3|
  const double cb = f[0].dot(f[2]);  // side b = |X1 - X3|
  const double cg = f[0].dot(f[1]);  // side c = |X1 - X2|
  const double a2 = (X[1] - X[2]).squaredNorm();
  const double b2 = (X[0] - X[2]).squaredNorm();
  const double c2 = (X[0] - X[1]).squaredNorm();
  if (b2 < 1e-20 || a2 < 1e-20 || c2 < 1e-20) return {};

  // With s2 = u s1, s3 = v s1 the law of cosines gives
  //   s1^2 (1 + u^2 - 2 u cg) = c^2           (ii)
  //   s1^2 (1 + v^2 - 2 v cb) = b^2
  //   s1^2 (u^2 + v^2 - 2 u v ca) = a^2       (i)
  // Dividing (i), (ii) by the middle one removes s1. Their difference is
  // linear in u:  u = n(v) / m(v). Substituting into (ii) gives a quartic.
  const Poly B = {1.0, -2.0 * cb, 1.0};
  const Poly Kc = poly_scale(B, c2 / b2);
  const Poly Ka = poly_scale(B, a2 / b2);
  const Poly m = {2.0 * cg, -2.0 * ca};
  const Poly n = poly_add(poly_add(Poly{1.0, 0.0, -1.0}, Kc, -1.0), Ka);  // 1 - v^2 - Kc + Ka
  const Poly one_minus_Kc = poly_add(Poly{1.0}, Kc, -1.0);
  Poly quartic = poly_mul(n, n);
  quartic = poly_add(quartic, poly_scale(poly_mul(n, m), -2.0 * cg));
  quartic = poly_add(quartic, poly_mul(one_minus_Kc, poly_mul(m, m)));

  std::vector<SE3> out;
  for (double v : real_polynomial_roots(quartic)) {
    if (v <= 0.0) continue;
    const double mv = poly_eval(m, v);
    if (std::abs(mv) < 1e-12) continue;
    const double u = poly_eval(n, v) / mv;
    if (u <= 0.0) continue;
    const double den = 1.0 + u * u - 2.0 * u * cg;
    if (den <= 1e-15) continue;
    const double s1 = std::sqrt(c2 / den);
    const std::vector<Vec3> Pc = {s1 * f[0], u * s1 * f[1], v * s1 * f[2]};
    // Consistency check on the remaining side length.
    if (std::abs((Pc[0] - Pc[2]).squaredNorm() - b2) > 1e-4 * b2) continue;
    out.push_back(align_rigid({X[0], X[1], X[2]}, Pc));
  }
  return out;
}

double refine_pose(const std::vector<Vec2>& uv, const std::vector<Vec3>& X, const Intrinsics& K,
                   const std::vector<char>& mask, SE3* pose, int max_iterations,
                   double huber_delta) {
  auto weight = [&](double r2) {
    if (huber_delta <= 0.0 || r2 <= huber_delta * huber_delta) return 1.0;
    return huber_delta / std::sqrt(r2);
  };
  auto robust = [&](double r2) {
    if (huber_delta <= 0.0 || r2 <= huber_delta * huber_delta) return r2;
    return 2.0 * huber_delta * std::sqrt(r2) - huber_delta * huber_delta;
  };
  auto cost = [&](const SE3& T, int* used) {
    double c = 0.0;
    *used = 0;
    for (size_t i = 0; i < uv.size(); ++i) {
      if (!mask.empty() && !mask[i]) continue;
      Vec2 r;
      if (!reprojection_jacobian(T.R, T.t, K, X[i], uv[i], &r, nullptr, nullptr, nullptr)) {
        c += 1e6;  // heavy penalty for points behind the camera
        continue;
      }
      c += robust(r.squaredNorm());
      ++*used;
    }
    return c;
  };

  int used = 0;
  double c = cost(*pose, &used);
  double lambda = 1e-4;
  for (int it = 0; it < max_iterations; ++it) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Vec6 g = Vec6::Zero();
    for (size_t i = 0; i < uv.size(); ++i) {
      if (!mask.empty() && !mask[i]) continue;
      Vec2 r;
      Eigen::Matrix<double, 2, 6> J;
      if (!reprojection_jacobian(pose->R, pose->t, K, X[i], uv[i], &r, &J, nullptr, nullptr))
        continue;
      const double w = weight(r.squaredNorm());
      H.noalias() += w * J.transpose() * J;
      g.noalias() += w * J.transpose() * r;
    }
    bool improved = false;
    for (int tries = 0; tries < 6 && !improved; ++tries) {
      Eigen::Matrix<double, 6, 6> Hd = H;
      Hd.diagonal() += lambda * H.diagonal().cwiseMax(1e-9);
      const Vec6 dx = Hd.ldlt().solve(-g);
      if (!dx.allFinite()) break;
      SE3 Tn(so3_exp(dx.tail<3>()) * pose->R, pose->t + dx.head<3>());
      int un = 0;
      const double cn = cost(Tn, &un);
      if (cn < c) {
        const double rel = (c - cn) / std::max(c, 1e-30);
        *pose = Tn;
        c = cn;
        lambda = std::max(lambda / 10.0, 1e-12);
        improved = true;
        if (rel < 1e-10 || dx.norm() < 1e-12) it = max_iterations;
      } else {
        lambda *= 10.0;
      }
    }
    if (!improved) break;
  }
  // Plain RMS (not robustified) for reporting.
  double sq = 0.0;
  int k = 0;
  for (size_t i = 0; i < uv.size(); ++i) {
    if (!mask.empty() && !mask[i]) continue;
    Vec2 r;
    if (!reprojection_jacobian(pose->R, pose->t, K, X[i], uv[i], &r, nullptr, nullptr, nullptr))
      continue;
    sq += r.squaredNorm();
    ++k;
  }
  return k > 0 ? std::sqrt(sq / k) : std::numeric_limits<double>::infinity();
}

std::optional<PnPResult> pnp_ransac(const std::vector<Vec2>& uv, const std::vector<Vec3>& X,
                                    const Intrinsics& K, const RansacOptions& opts) {
  const size_t n = uv.size();
  if (n < 4) return std::nullopt;
  std::vector<Vec3> bearings(n);
  for (size_t i = 0; i < n; ++i) bearings[i] = K.bearing(uv[i]);

  const double thr2 = opts.threshold * opts.threshold;
  auto count_inliers = [&](const SE3& T, std::vector<char>* mask) {
    int count = 0;
    if (mask) mask->assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
      Vec2 p;
      if (!K.project(T * X[i], &p)) continue;
      if ((p - uv[i]).squaredNorm() < thr2) {
        ++count;
        if (mask) (*mask)[i] = 1;
      }
    }
    return count;
  };

  std::mt19937_64 rng(opts.seed);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  PnPResult best;
  best.num_inliers = -1;
  int required = opts.max_iterations;
  int iter = 0;
  for (; iter < required && iter < opts.max_iterations; ++iter) {
    for (int k = 0; k < 3; ++k) {
      std::uniform_int_distribution<size_t> dist(k, n - 1);
      std::swap(idx[k], idx[dist(rng)]);
    }
    const std::array<Vec3, 3> f = {bearings[idx[0]], bearings[idx[1]], bearings[idx[2]]};
    const std::array<Vec3, 3> P = {X[idx[0]], X[idx[1]], X[idx[2]]};
    for (const SE3& T : p3p(f, P)) {
      const int c = count_inliers(T, nullptr);
      if (c > best.num_inliers) {
        best.num_inliers = c;
        best.pose = T;
        required = std::max(opts.min_iterations,
                            ransac_required_iterations(static_cast<double>(c) / n, 3,
                                                       opts.confidence));
      }
    }
  }
  if (best.num_inliers < 3) return std::nullopt;
  best.iterations = iter;

  // Refine on inliers, re-select inliers, refine again.
  for (int round = 0; round < 2; ++round) {
    count_inliers(best.pose, &best.inlier_mask);
    refine_pose(uv, X, K, best.inlier_mask, &best.pose, 20, opts.threshold);
  }
  best.num_inliers = count_inliers(best.pose, &best.inlier_mask);
  return best;
}

}  // namespace sfm
