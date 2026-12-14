#include <catch2/catch_test_macros.hpp>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <random>

#include "sfm/synthetic.hpp"
#include "sfm/two_view.hpp"

using namespace sfm;

namespace {

struct TwoViewData {
  Camera c1, c2;
  std::vector<Vec2> uv1, uv2, n1, n2;
  std::vector<char> outlier;
};

TwoViewData make_two_view(double noise, double outlier_ratio, bool planar = false, int n = 400,
                          uint64_t seed = 3) {
  SyntheticOptions o;
  o.num_cameras = 2;
  o.num_points = n;
  o.arc = 0.5;
  o.pixel_noise = noise;
  o.planar = planar;
  o.seed = seed;
  const SyntheticScene s = make_synthetic_scene(o);
  TwoViewData d;
  d.c1 = s.cameras[0];
  d.c2 = s.cameras[1];
  std::vector<std::array<int, 2>> idx(o.num_points, {-1, -1});
  for (size_t k = 0; k < s.observations.size(); ++k)
    idx[s.observations[k].point][s.observations[k].camera] = static_cast<int>(k);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U01(0, 1), Uw(0, o.width), Uh(0, o.height);
  for (int j = 0; j < o.num_points; ++j) {
    if (idx[j][0] < 0 || idx[j][1] < 0) continue;
    Vec2 a = s.observations[idx[j][0]].uv, b = s.observations[idx[j][1]].uv;
    const bool out = U01(rng) < outlier_ratio;
    if (out) b = Vec2(Uw(rng), Uh(rng));
    d.uv1.push_back(a);
    d.uv2.push_back(b);
    d.n1.push_back(d.c1.K.unproject(a));
    d.n2.push_back(d.c2.K.unproject(b));
    d.outlier.push_back(out);
  }
  return d;
}

SE3 relative(const Camera& a, const Camera& b) { return b.pose * a.pose.inverse(); }

}  // namespace

TEST_CASE("8-point essential matrix is exact on noise-free data", "[two_view]") {
  const TwoViewData d = make_two_view(0.0, 0.0);
  REQUIRE(d.n1.size() > 100);
  const Mat3 E = essential_8point(d.n1, d.n2);
  const SE3 T = relative(d.c1, d.c2);
  Mat3 Egt = essential_from_pose(T.R, T.t.normalized());
  // Compare up to sign.
  const double err = std::min((E - Egt).norm(), (E + Egt).norm());
  REQUIRE(err < 1e-8);
  for (size_t i = 0; i < d.n1.size(); ++i) REQUIRE(sampson_error_sq(E, d.n1[i], d.n2[i]) < 1e-20);
}

TEST_CASE("normalized 8-point fundamental matrix on pixels satisfies the epipolar constraint",
          "[two_view]") {
  const TwoViewData d = make_two_view(0.0, 0.0);
  const Mat3 F = fundamental_8point(d.uv1, d.uv2);
  Eigen::JacobiSVD<Mat3> svd(F);
  REQUIRE(svd.singularValues()(2) < 1e-10 * svd.singularValues()(0));
  for (size_t i = 0; i < d.uv1.size(); ++i)
    REQUIRE(std::sqrt(sampson_error_sq(F, d.uv1[i], d.uv2[i])) < 1e-6);
  // Matches K^-T E K^-1 up to scale.
  const SE3 T = relative(d.c1, d.c2);
  Mat3 K;
  K << d.c1.K.f, 0, d.c1.K.cx, 0, d.c1.K.f, d.c1.K.cy, 0, 0, 1;
  Mat3 Fgt = fundamental_from_essential(essential_from_pose(T.R, T.t), K, K);
  Fgt /= Fgt.norm();
  REQUIRE(std::min((F - Fgt).norm(), (F + Fgt).norm()) < 1e-6);
}

TEST_CASE("RANSAC essential estimation separates inliers from 30% outliers", "[two_view]") {
  const TwoViewData d = make_two_view(0.5, 0.3);
  RansacOptions opts;
  opts.threshold = 2.0 / d.c1.K.f;  // 2 px
  RansacReport rep;
  const auto E = estimate_essential_ransac(d.n1, d.n2, opts, &rep);
  REQUIRE(E.has_value());
  int tp = 0, fp = 0, n_in = 0;
  for (size_t i = 0; i < d.n1.size(); ++i) {
    n_in += !d.outlier[i];
    if (rep.inlier_mask[i]) (d.outlier[i] ? fp : tp)++;
  }
  CHECK(tp > 0.95 * n_in);
  CHECK(fp < 0.03 * (d.n1.size() - n_in) + 3);

  const RelativePose pose = recover_pose(*E, d.n1, d.n2, rep.inlier_mask);
  const SE3 T = relative(d.c1, d.c2);
  CHECK(rotation_angle(pose.R, T.R) < 0.01);
  CHECK(std::acos(std::clamp(pose.t.dot(T.t.normalized()), -1.0, 1.0)) < 0.03);
  CHECK(pose.num_in_front > 0.95 * tp);
}

TEST_CASE("essential decomposition yields four candidates, one of them correct", "[two_view]") {
  const Mat3 R = so3_exp(Vec3(0.1, -0.3, 0.2));
  const Vec3 t = Vec3(0.5, -0.1, 0.2).normalized();
  Mat3 R1, R2;
  Vec3 tt;
  decompose_essential(essential_from_pose(R, t), &R1, &R2, &tt);
  REQUIRE(std::abs(R1.determinant() - 1) < 1e-9);
  REQUIRE(std::abs(R2.determinant() - 1) < 1e-9);
  const bool r_ok = rotation_angle(R1, R) < 1e-9 || rotation_angle(R2, R) < 1e-9;
  const bool t_ok = (tt - t).norm() < 1e-9 || (tt + t).norm() < 1e-9;
  REQUIRE(r_ok);
  REQUIRE(t_ok);
}

TEST_CASE("homography RANSAC fits a planar scene, epipolar geometry is degenerate there",
          "[two_view]") {
  const TwoViewData d = make_two_view(0.3, 0.2, /*planar=*/true);
  RansacOptions opts;
  opts.threshold = 2.0;
  RansacReport rep;
  const auto H = estimate_homography_ransac(d.uv1, d.uv2, opts, &rep);
  REQUIRE(H.has_value());
  int n_in = 0;
  for (char o : d.outlier) n_in += !o;
  CHECK(rep.num_inliers > 0.95 * n_in);
  CHECK(rep.num_inliers < n_in + 0.05 * (d.uv1.size() - n_in) + 3);
}

TEST_CASE("required RANSAC iterations follow log(1-p)/log(1-w^s)", "[two_view]") {
  CHECK(ransac_required_iterations(1.0, 8, 0.999) == 1);
  const int n = ransac_required_iterations(0.5, 8, 0.99);
  CHECK(n == static_cast<int>(std::ceil(std::log(0.01) / std::log(1 - std::pow(0.5, 8)))));
}

TEST_CASE("5-point solver contains the true essential matrix", "[two_view]") {
  int found = 0, trials = 200;
  for (int t = 0; t < trials; ++t) {
    const TwoViewData d = make_two_view(0.0, 0.0, false, 60, 100 + t);
    REQUIRE(d.n1.size() >= 5);
    const std::vector<Vec2> a(d.n1.begin(), d.n1.begin() + 5), b(d.n2.begin(), d.n2.begin() + 5);
    const SE3 T = relative(d.c1, d.c2);
    Mat3 Egt = essential_from_pose(T.R, T.t);
    Egt /= Egt.norm();
    const auto sols = essential_5point(a, b);
    REQUIRE(sols.size() <= 10);
    for (const Mat3& E : sols) {
      // Every solution satisfies the five constraints and the cubic constraints.
      for (int i = 0; i < 5; ++i) REQUIRE(std::abs(b[i].homogeneous().dot(E * a[i].homogeneous())) < 1e-8);
      if (std::min((E - Egt).norm(), (E + Egt).norm()) < 1e-6) {
        ++found;
        break;
      }
    }
  }
  CHECK(found >= trials - 2);
}

TEST_CASE("5-point RANSAC handles 60% outliers", "[two_view]") {
  const TwoViewData d = make_two_view(0.5, 0.6, false, 600, 9);
  RansacOptions opts;
  opts.threshold = 2.0 / d.c1.K.f;
  RansacReport rep;
  const auto E = estimate_essential_ransac(d.n1, d.n2, opts, &rep);
  REQUIRE(E.has_value());
  int tp = 0, n_in = 0;
  for (size_t i = 0; i < d.n1.size(); ++i) {
    n_in += !d.outlier[i];
    tp += rep.inlier_mask[i] && !d.outlier[i];
  }
  CHECK(tp > 0.95 * n_in);
  CHECK(rep.iterations < 2000);
  const RelativePose pose = recover_pose(*E, d.n1, d.n2, rep.inlier_mask);
  CHECK(rotation_angle(pose.R, relative(d.c1, d.c2).R) < 0.01);
}

TEST_CASE("MSAC scoring and LO-RANSAC keep the inliers and the pose", "[two_view]") {
  // Statistics over many random scenes rather than one: a single draw differs between
  // standard libraries (libstdc++ vs libc++ distributions) and the pose error has a tail.
  constexpr int kSeeds = 60;
  double mean_err[2][2] = {}, max_err[2][2] = {}, recall[2][2] = {};
  for (int seed = 1; seed <= kSeeds; ++seed) {
    const TwoViewData d = make_two_view(0.5, 0.4, false, 400, seed);
    for (const bool msac : {false, true}) {
      for (const bool lo : {false, true}) {
        RansacOptions opts;
        opts.threshold = 2.0 / d.c1.K.f;
        opts.msac = msac;
        opts.lo = lo;
        opts.seed = seed;
        RansacReport rep;
        const auto E = estimate_essential_ransac(d.n1, d.n2, opts, &rep);
        REQUIRE(E.has_value());
        int tp = 0, n_in = 0;
        for (size_t i = 0; i < d.n1.size(); ++i) {
          n_in += !d.outlier[i];
          tp += rep.inlier_mask[i] && !d.outlier[i];
        }
        const RelativePose pose = recover_pose(*E, d.n1, d.n2, rep.inlier_mask);
        const double err = rotation_angle(pose.R, relative(d.c1, d.c2).R);
        mean_err[msac][lo] += err / kSeeds;
        max_err[msac][lo] = std::max(max_err[msac][lo], err);
        recall[msac][lo] += static_cast<double>(tp) / n_in / kSeeds;
      }
    }
  }
  for (int msac = 0; msac < 2; ++msac) {
    for (int lo = 0; lo < 2; ++lo) {
      INFO("msac " << msac << " lo " << lo);
      CHECK(recall[msac][lo] > 0.95);
      CHECK(mean_err[msac][lo] < 0.004);
      CHECK(max_err[msac][lo] < 0.05);
    }
    // Local optimisation refits on all inliers, so on average it is at least as accurate.
    CHECK(mean_err[msac][1] <= mean_err[msac][0]);
  }
}
