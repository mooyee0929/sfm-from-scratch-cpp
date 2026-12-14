#include "sfm/two_view.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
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

// Generic RANSAC loop. `fit` maps sample indices to candidate models (a
// minimal solver may return several; a larger sample gives a least-squares
// fit), `error` returns the squared error of one correspondence.
template <typename Fit, typename Error>
std::optional<Mat3> ransac(size_t n, int sample_size, const RansacOptions& opts, Fit fit,
                           Error error, RansacReport* report) {
  if (n < static_cast<size_t>(sample_size)) return std::nullopt;
  std::mt19937_64 rng(opts.seed);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  const double thr2 = opts.threshold * opts.threshold;

  // Score: higher is better. Inlier count, or minus the MSAC cost.
  struct Score {
    double value = -std::numeric_limits<double>::infinity();
    int inliers = -1;
  };
  auto score_of = [&](const Mat3& model, double t2) {
    Score sc;
    double cost = 0.0;
    int count = 0;
    for (size_t i = 0; i < n; ++i) {
      const double e = error(model, i);
      if (e < t2) {
        ++count;
        cost += e;
      } else {
        cost += t2;
      }
    }
    sc.inliers = count;
    sc.value = opts.msac ? -cost : static_cast<double>(count);
    return sc;
  };
  auto inliers_of = [&](const Mat3& model, double t2) {
    std::vector<int> in;
    for (size_t i = 0; i < n; ++i)
      if (error(model, i) < t2) in.push_back(static_cast<int>(i));
    return in;
  };

  std::optional<Mat3> best;
  Score best_score;
  auto consider = [&](const Mat3& model) {
    const Score sc = score_of(model, thr2);
    if (sc.value > best_score.value) {
      best_score = sc;
      best = model;
      return true;
    }
    return false;
  };

  // LO step around the current best model.
  const int lo_size = std::max(opts.lo_sample_size, sample_size + 1);
  auto local_optimization = [&]() {
    std::vector<int> in = inliers_of(*best, thr2);
    if (static_cast<int>(in.size()) <= lo_size) return;
    for (int s = 0; s < opts.lo_samples; ++s) {
      std::vector<int> sub(lo_size);
      for (int k = 0; k < lo_size; ++k) {
        std::uniform_int_distribution<size_t> dist(k, in.size() - 1);
        std::swap(in[k], in[dist(rng)]);
        sub[k] = in[k];
      }
      for (const Mat3& m : fit(sub)) consider(m);
    }
    // Iterative least squares on the inliers of a threshold that shrinks to the final one.
    for (const double mult : {3.0, 2.0, 1.5, 1.0}) {
      const std::vector<int> wide = inliers_of(*best, mult * mult * thr2);
      if (static_cast<int>(wide.size()) <= sample_size) break;
      const std::vector<Mat3> refits = fit(wide);
      if (refits.empty()) break;
      consider(refits.front());
    }
  };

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
    bool improved = false;
    for (const Mat3& model : fit(sample)) improved |= consider(model);
    if (improved) {
      if (opts.lo) local_optimization();
      required = std::max(opts.min_iterations,
                          ransac_required_iterations(static_cast<double>(best_score.inliers) / n,
                                                     sample_size, opts.confidence));
    }
  }
  if (!best) return std::nullopt;

  // Local optimization: refit on all inliers and repeat while the inlier
  // set grows (a simplified LO-RANSAC step, also run after full LO).
  for (int round = 0; round < 10; ++round) {
    std::vector<int> inliers = inliers_of(*best, thr2);
    if (inliers.size() < static_cast<size_t>(sample_size)) break;
    const std::vector<Mat3> refits = fit(inliers);
    if (refits.empty()) break;
    const Mat3& refit = refits.front();
    const Score sc = score_of(refit, thr2);
    if (sc.inliers < best_score.inliers) break;
    const bool grew = sc.inliers > best_score.inliers;
    best = refit;
    best_score = sc;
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

namespace {

// Dense polynomials in (x, y, z) of total degree <= 3, over the 20 monomials
// ordered [x^3, x^2y, x^2z, xy^2, xyz, xz^2, y^3, y^2z, yz^2, z^3 | x^2, xy, xz,
// y^2, yz, z^2, x, y, z, 1] (cubic monomials first, then the quotient basis).
struct Poly3 {
  std::array<double, 20> c{};
};

constexpr int kExp[20][3] = {{3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1},
                             {1, 0, 2}, {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3},
                             {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1},
                             {0, 0, 2}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}};

int monomial_index(int ex, int ey, int ez) {
  for (int k = 0; k < 20; ++k)
    if (kExp[k][0] == ex && kExp[k][1] == ey && kExp[k][2] == ez) return k;
  return -1;
}

const std::array<std::array<int, 20>, 20>& product_table() {
  static const std::array<std::array<int, 20>, 20> table = [] {
    std::array<std::array<int, 20>, 20> t{};
    for (int a = 0; a < 20; ++a)
      for (int b = 0; b < 20; ++b)
        t[a][b] = monomial_index(kExp[a][0] + kExp[b][0], kExp[a][1] + kExp[b][1],
                                 kExp[a][2] + kExp[b][2]);
    return t;
  }();
  return table;
}

Poly3 operator*(const Poly3& a, const Poly3& b) {
  const auto& t = product_table();
  Poly3 r;
  for (int i = 0; i < 20; ++i) {
    if (a.c[i] == 0.0) continue;
    for (int j = 0; j < 20; ++j) {
      if (b.c[j] == 0.0) continue;
      const int k = t[i][j];
      if (k >= 0) r.c[k] += a.c[i] * b.c[j];  // degree > 3 never occurs here
    }
  }
  return r;
}

Poly3 operator+(const Poly3& a, const Poly3& b) {
  Poly3 r;
  for (int k = 0; k < 20; ++k) r.c[k] = a.c[k] + b.c[k];
  return r;
}

Poly3 operator-(const Poly3& a, const Poly3& b) {
  Poly3 r;
  for (int k = 0; k < 20; ++k) r.c[k] = a.c[k] - b.c[k];
  return r;
}

Poly3 operator*(double s, const Poly3& a) {
  Poly3 r;
  for (int k = 0; k < 20; ++k) r.c[k] = s * a.c[k];
  return r;
}

}  // namespace

std::vector<Mat3> essential_5point(const std::vector<Vec2>& x1, const std::vector<Vec2>& x2) {
  // Epipolar constraints x2^T E x1 = 0 on the row-major entries of E.
  Eigen::Matrix<double, 5, 9> A;
  for (int i = 0; i < 5; ++i) {
    const double u1 = x1[i].x(), v1 = x1[i].y(), u2 = x2[i].x(), v2 = x2[i].y();
    A.row(i) << u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, 1.0;
  }
  Eigen::JacobiSVD<Eigen::Matrix<double, 5, 9>> svd(A, Eigen::ComputeFullV);
  const Eigen::Matrix<double, 9, 9> V = svd.matrixV();
  // E = x X + y Y + z Z + W with X, Y, Z, W the null-space basis (columns 5..8).
  const int ix = monomial_index(1, 0, 0), iy = monomial_index(0, 1, 0),
            iz = monomial_index(0, 0, 1), i1 = monomial_index(0, 0, 0);
  Poly3 E[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const int k = 3 * r + c;
      E[r][c].c[ix] = V(k, 5);
      E[r][c].c[iy] = V(k, 6);
      E[r][c].c[iz] = V(k, 7);
      E[r][c].c[i1] = V(k, 8);
    }
  }
  Poly3 EEt[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      EEt[i][j] = E[i][0] * E[j][0] + E[i][1] * E[j][1] + E[i][2] * E[j][2];
  const Poly3 tr = EEt[0][0] + EEt[1][1] + EEt[2][2];

  Eigen::Matrix<double, 10, 20> M;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Poly3 p = EEt[i][0] * E[0][j] + EEt[i][1] * E[1][j] + EEt[i][2] * E[2][j];
      p = 2.0 * p - tr * E[i][j];
      for (int k = 0; k < 20; ++k) M(3 * i + j, k) = p.c[k];
    }
  }
  const Poly3 det = E[0][0] * (E[1][1] * E[2][2] - E[1][2] * E[2][1]) -
                    E[0][1] * (E[1][0] * E[2][2] - E[1][2] * E[2][0]) +
                    E[0][2] * (E[1][0] * E[2][1] - E[1][1] * E[2][0]);
  for (int k = 0; k < 20; ++k) M(9, k) = det.c[k];

  // Gauss-Jordan: cubic monomials = -G * basis.
  const Eigen::Matrix<double, 10, 10> C = M.leftCols<10>();
  Eigen::FullPivLU<Eigen::Matrix<double, 10, 10>> lu(C);
  if (!lu.isInvertible()) return {};
  const Eigen::Matrix<double, 10, 10> G = lu.solve(M.rightCols<10>());

  // Action matrix of multiplication by x on the basis
  // b = [x^2, xy, xz, y^2, yz, z^2, x, y, z, 1]:  x * b = Mx * b.
  Eigen::Matrix<double, 10, 10> Mx = Eigen::Matrix<double, 10, 10>::Zero();
  for (int r = 0; r < 6; ++r) Mx.row(r) = -G.row(r);  // x^3, x^2y, x^2z, xy^2, xyz, xz^2
  Mx(6, 0) = 1.0;  // x * x = x^2
  Mx(7, 1) = 1.0;  // x * y = xy
  Mx(8, 2) = 1.0;  // x * z = xz
  Mx(9, 6) = 1.0;  // x * 1 = x
  Eigen::EigenSolver<Eigen::Matrix<double, 10, 10>> es(Mx);
  if (es.info() != Eigen::Success) return {};

  // eigenvectors() returns by value: keep a copy (a view of it would dangle).
  const Eigen::Matrix<std::complex<double>, 10, 10> vecs = es.eigenvectors();
  const Eigen::Matrix<std::complex<double>, 10, 1> vals = es.eigenvalues();
  std::vector<Mat3> out;
  for (int k = 0; k < 10; ++k) {
    const std::complex<double> lambda = vals(k);
    if (std::abs(lambda.imag()) > 1e-8 * std::max(1.0, std::abs(lambda))) continue;
    const Eigen::Matrix<std::complex<double>, 10, 1> v = vecs.col(k);
    if (std::abs(v(9)) < 1e-14) continue;
    const double x = (v(6) / v(9)).real();
    const double y = (v(7) / v(9)).real();
    const double z = (v(8) / v(9)).real();
    Eigen::Matrix<double, 9, 1> e = x * V.col(5) + y * V.col(6) + z * V.col(7) + V.col(8);
    Mat3 Em;
    Em << e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7), e(8);
    out.push_back(Em / Em.norm());
  }
  return out;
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
      [&](const std::vector<int>& s) -> std::vector<Mat3> {
        return {fundamental_8point(gather(x1, s), gather(x2, s))};
      },
      [&](const Mat3& F, size_t i) { return sampson_error_sq(F, x1[i], x2[i]); }, report);
}

std::optional<Mat3> estimate_essential_ransac(const std::vector<Vec2>& x1,
                                              const std::vector<Vec2>& x2,
                                              const RansacOptions& opts, RansacReport* report) {
  return ransac(
      x1.size(), 5, opts,
      [&](const std::vector<int>& s) -> std::vector<Mat3> {
        if (s.size() == 5) return essential_5point(gather(x1, s), gather(x2, s));
        return {essential_8point(gather(x1, s), gather(x2, s))};
      },
      [&](const Mat3& E, size_t i) { return sampson_error_sq(E, x1[i], x2[i]); }, report);
}

std::optional<Mat3> estimate_homography_ransac(const std::vector<Vec2>& x1,
                                               const std::vector<Vec2>& x2,
                                               const RansacOptions& opts, RansacReport* report) {
  return ransac(
      x1.size(), 4, opts,
      [&](const std::vector<int>& s) -> std::vector<Mat3> {
        const Mat3 H = homography_dlt(gather(x1, s), gather(x2, s));
        if (!H.allFinite() || std::abs(H.determinant()) < 1e-12) return {};
        return {H};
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
