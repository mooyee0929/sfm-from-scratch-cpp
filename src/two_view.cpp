#include "sfm/two_view.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

#include "sfm/triangulation.hpp"

namespace sfm {

namespace {

// Hartley normalization: translate the centroid to the origin and scale so
// that the mean distance to it is sqrt(2).
Mat3 normalization_transform(const std::vector<Vec2>& x) {
  Vec2 c = Vec2::Zero();
  for (const auto& p : x) c += p;
  c /= static_cast<double>(x.size());
  double mean_dist = 0.0;
  for (const auto& p : x) mean_dist += (p - c).norm();
  mean_dist /= static_cast<double>(x.size());
  const double s = mean_dist > 1e-12 ? std::sqrt(2.0) / mean_dist : 1.0;
  Mat3 T;
  T << s, 0, -s * c.x(),
       0, s, -s * c.y(),
       0, 0, 1;
  return T;
}

std::vector<Vec2> apply(const Mat3& T, const std::vector<Vec2>& x) {
  std::vector<Vec2> out;
  out.reserve(x.size());
  for (const auto& p : x) out.emplace_back((T * p.homogeneous()).hnormalized());
  return out;
}

// Null vector of A^T A (smallest eigenvalue), reshaped row-major to 3x3.
template <int Cols>
Mat3 smallest_null_vector(const Eigen::Matrix<double, Cols, Cols>& AtA) {
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, Cols, Cols>> es(AtA);
  const Eigen::Matrix<double, Cols, 1> v = es.eigenvectors().col(0);
  Mat3 M;
  M << v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8);
  return M;
}

// Solve x2^T F x1 = 0 in the least-squares sense (no rank constraint).
Mat3 linear_epipolar(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2) {
  Eigen::Matrix<double, 9, 9> AtA = Eigen::Matrix<double, 9, 9>::Zero();
  for (size_t i = 0; i < x1.size(); ++i) {
    const double u1 = x1[i].x(), v1 = x1[i].y(), u2 = x2[i].x(), v2 = x2[i].y();
    Eigen::Matrix<double, 9, 1> a;
    a << u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, 1.0;
    AtA.noalias() += a * a.transpose();
  }
  return smallest_null_vector<9>(AtA);
}

Mat3 enforce_rank2(const Mat3& F) {
  Eigen::JacobiSVD<Mat3> svd(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Vec3 s = svd.singularValues();
  s(2) = 0.0;
  return svd.matrixU() * s.asDiagonal() * svd.matrixV().transpose();
}

Mat3 enforce_essential(const Mat3& E) {
  Eigen::JacobiSVD<Mat3> svd(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  return svd.matrixU() * Vec3(1.0, 1.0, 0.0).asDiagonal() * svd.matrixV().transpose();
}

// Generic RANSAC loop. `fit` maps sample indices to an optional model,
// `error` returns the squared error of one correspondence.
template <typename Fit, typename Error>
std::optional<Mat3> ransac(size_t n, int sample_size, const RansacOptions& opts, Fit fit,
                           Error error, RansacReport* report) {
  if (n < static_cast<size_t>(sample_size)) return std::nullopt;
  std::mt19937_64 rng(opts.seed);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  const double thr2 = opts.threshold * opts.threshold;

  std::optional<Mat3> best;
  int best_inliers = -1;
  int required = opts.max_iterations;
  int iter = 0;
  std::vector<int> sample(sample_size);
  for (; iter < required && iter < opts.max_iterations; ++iter) {
    // Partial Fisher-Yates shuffle for a sample without replacement.
    for (int k = 0; k < sample_size; ++k) {
      std::uniform_int_distribution<size_t> dist(k, n - 1);
      std::swap(idx[k], idx[dist(rng)]);
      sample[k] = idx[k];
    }
    const std::optional<Mat3> model = fit(sample);
    if (!model) continue;
    int count = 0;
    for (size_t i = 0; i < n; ++i) count += error(*model, i) < thr2;
    if (count > best_inliers) {
      best_inliers = count;
      best = model;
      required = std::max(opts.min_iterations,
                          ransac_required_iterations(static_cast<double>(count) / n, sample_size,
                                                     opts.confidence));
    }
  }
  if (!best) return std::nullopt;

  // Local optimization: refit on all inliers and repeat while the inlier
  // set grows (a simplified LO-RANSAC step).
  for (int round = 0; round < 10; ++round) {
    std::vector<int> inliers;
    for (size_t i = 0; i < n; ++i)
      if (error(*best, i) < thr2) inliers.push_back(static_cast<int>(i));
    if (inliers.size() < static_cast<size_t>(sample_size)) break;
    const std::optional<Mat3> refit = fit(inliers);
    if (!refit) break;
    int count = 0;
    for (size_t i = 0; i < n; ++i) count += error(*refit, i) < thr2;
    if (count < best_inliers) break;
    const bool grew = count > best_inliers;
    best = refit;
    best_inliers = count;
    if (!grew) break;
  }
  if (report) {
    report->iterations = iter;
    report->num_inliers = 0;
    report->inlier_mask.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
      if (error(*best, i) < thr2) {
        report->inlier_mask[i] = 1;
        ++report->num_inliers;
      }
    }
  }
  return best;
}

template <typename T>
std::vector<T> gather(const std::vector<T>& v, const std::vector<int>& idx) {
  std::vector<T> out;
  out.reserve(idx.size());
  for (int i : idx) out.push_back(v[i]);
  return out;
}

}  // namespace

Mat3 fundamental_8point(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2) {
  const Mat3 T1 = normalization_transform(x1);
  const Mat3 T2 = normalization_transform(x2);
  const Mat3 Fn = enforce_rank2(linear_epipolar(apply(T1, x1), apply(T2, x2)));
  const Mat3 F = T2.transpose() * Fn * T1;
  return F / F.norm();
}

Mat3 essential_8point(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2) {
  const Mat3 T1 = normalization_transform(x1);
  const Mat3 T2 = normalization_transform(x2);
  const Mat3 En = linear_epipolar(apply(T1, x1), apply(T2, x2));
  return enforce_essential(T2.transpose() * En * T1);
}

Mat3 homography_dlt(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2) {
  const Mat3 T1 = normalization_transform(x1);
  const Mat3 T2 = normalization_transform(x2);
  const std::vector<Vec2> a = apply(T1, x1), b = apply(T2, x2);
  Eigen::Matrix<double, 9, 9> AtA = Eigen::Matrix<double, 9, 9>::Zero();
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = a[i].x(), y = a[i].y(), u = b[i].x(), v = b[i].y();
    Eigen::Matrix<double, 9, 1> r1, r2;
    r1 << 0, 0, 0, -x, -y, -1, v * x, v * y, v;
    r2 << x, y, 1, 0, 0, 0, -u * x, -u * y, -u;
    AtA.noalias() += r1 * r1.transpose() + r2 * r2.transpose();
  }
  const Mat3 H = T2.inverse() * smallest_null_vector<9>(AtA) * T1;
  return H / H(2, 2);
}

double sampson_error_sq(const Mat3& F, const Vec2& x1, const Vec2& x2) {
  const Vec3 a = x1.homogeneous(), b = x2.homogeneous();
  const Vec3 Fa = F * a;
  const Vec3 Ftb = F.transpose() * b;
  const double e = b.dot(Fa);
  const double denom = Fa.x() * Fa.x() + Fa.y() * Fa.y() + Ftb.x() * Ftb.x() + Ftb.y() * Ftb.y();
  return denom > 1e-30 ? e * e / denom : 1e30;
}

double homography_error_sq(const Mat3& H, const Vec2& x1, const Vec2& x2) {
  const Vec3 f = H * x1.homogeneous();
  const Vec3 g = H.inverse() * x2.homogeneous();
  if (std::abs(f.z()) < 1e-12 || std::abs(g.z()) < 1e-12) return 1e30;
  return std::max((f.hnormalized() - x2).squaredNorm(), (g.hnormalized() - x1).squaredNorm());
}

int ransac_required_iterations(double inlier_ratio, int sample_size, double confidence) {
  if (inlier_ratio <= 0.0) return std::numeric_limits<int>::max();
  const double p = std::pow(inlier_ratio, sample_size);
  if (p >= 1.0 - 1e-12) return 1;
  const double n = std::log(1.0 - confidence) / std::log(1.0 - p);
  return n > 1e9 ? std::numeric_limits<int>::max() : static_cast<int>(std::ceil(n));
}

std::optional<Mat3> estimate_fundamental_ransac(const std::vector<Vec2>& x1,
                                                const std::vector<Vec2>& x2,
                                                const RansacOptions& opts, RansacReport* report) {
  return ransac(
      x1.size(), 8, opts,
      [&](const std::vector<int>& s) -> std::optional<Mat3> {
        return fundamental_8point(gather(x1, s), gather(x2, s));
      },
      [&](const Mat3& F, size_t i) { return sampson_error_sq(F, x1[i], x2[i]); }, report);
}

std::optional<Mat3> estimate_essential_ransac(const std::vector<Vec2>& x1,
                                              const std::vector<Vec2>& x2,
                                              const RansacOptions& opts, RansacReport* report) {
  return ransac(
      x1.size(), 8, opts,
      [&](const std::vector<int>& s) -> std::optional<Mat3> {
        return essential_8point(gather(x1, s), gather(x2, s));
      },
      [&](const Mat3& E, size_t i) { return sampson_error_sq(E, x1[i], x2[i]); }, report);
}

std::optional<Mat3> estimate_homography_ransac(const std::vector<Vec2>& x1,
                                               const std::vector<Vec2>& x2,
                                               const RansacOptions& opts, RansacReport* report) {
  return ransac(
      x1.size(), 4, opts,
      [&](const std::vector<int>& s) -> std::optional<Mat3> {
        const Mat3 H = homography_dlt(gather(x1, s), gather(x2, s));
        if (!H.allFinite() || std::abs(H.determinant()) < 1e-12) return std::nullopt;
        return H;
      },
      [&](const Mat3& H, size_t i) { return homography_error_sq(H, x1[i], x2[i]); }, report);
}

Mat3 essential_from_pose(const Mat3& R, const Vec3& t) { return hat(t) * R; }

Mat3 fundamental_from_essential(const Mat3& E, const Mat3& K1, const Mat3& K2) {
  return K2.inverse().transpose() * E * K1.inverse();
}

void decompose_essential(const Mat3& E, Mat3* R1, Mat3* R2, Vec3* t) {
  Eigen::JacobiSVD<Mat3> svd(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Mat3 U = svd.matrixU();
  Mat3 V = svd.matrixV();
  if (U.determinant() < 0) U = -U;
  if (V.determinant() < 0) V = -V;
  Mat3 W;
  W << 0, -1, 0,
       1, 0, 0,
       0, 0, 1;
  *R1 = U * W * V.transpose();
  *R2 = U * W.transpose() * V.transpose();
  *t = U.col(2).normalized();
}

RelativePose recover_pose(const Mat3& E, const std::vector<Vec2>& x1, const std::vector<Vec2>& x2,
                          const std::vector<char>& mask) {
  Mat3 Ra, Rb;
  Vec3 t;
  decompose_essential(E, &Ra, &Rb, &t);
  const Mat3 Rs[4] = {Ra, Ra, Rb, Rb};
  const Vec3 ts[4] = {t, -t, t, -t};

  RelativePose best;
  best.num_in_front = -1;
  for (int k = 0; k < 4; ++k) {
    const std::vector<SE3> poses = {SE3(), SE3(Rs[k], ts[k])};
    RelativePose cand;
    cand.R = Rs[k];
    cand.t = ts[k];
    cand.in_front_mask.assign(x1.size(), 0);
    for (size_t i = 0; i < x1.size(); ++i) {
      if (!mask.empty() && !mask[i]) continue;
      const Vec3 X = triangulate_dlt(poses, {x1[i], x2[i]});
      if (!X.allFinite()) continue;
      const double d1 = X.z();
      const double d2 = (Rs[k] * X + ts[k]).z();
      // Points at "infinity" (huge depth relative to the unit baseline) carry
      // no cheirality information; ignore them.
      if (d1 > 0 && d2 > 0 && d1 < 1e4 && d2 < 1e4) {
        cand.in_front_mask[i] = 1;
        ++cand.num_in_front;
      }
    }
    if (cand.num_in_front > best.num_in_front) best = std::move(cand);
  }
  return best;
}

}  // namespace sfm
