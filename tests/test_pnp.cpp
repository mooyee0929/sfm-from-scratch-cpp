#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <random>

#include "sfm/pnp.hpp"
#include "sfm/synthetic.hpp"

using namespace sfm;

TEST_CASE("polynomial roots", "[pnp]") {
  // (x - 1)(x + 2)(x - 3)(x - 0.5) = x^4 - 2.5x^3 - 4x^2 + 8.5x - 3
  auto r = real_polynomial_roots({-3.0, 8.5, -4.0, -2.5, 1.0});
  std::sort(r.begin(), r.end());
  REQUIRE(r.size() == 4);
  CHECK(std::abs(r[0] + 2) < 1e-10);
  CHECK(std::abs(r[1] - 0.5) < 1e-10);
  CHECK(std::abs(r[2] - 1) < 1e-10);
  CHECK(std::abs(r[3] - 3) < 1e-10);
  // x^2 + 1 has no real roots.
  CHECK(real_polynomial_roots({1.0, 0.0, 1.0}).empty());
}

TEST_CASE("rigid alignment recovers a transform", "[pnp]") {
  const SE3 T(so3_exp(Vec3(0.3, -0.5, 1.0)), Vec3(1, -2, 0.5));
  std::vector<Vec3> a = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}, {1, 1, 1}};
  std::vector<Vec3> b;
  for (auto& x : a) b.push_back(T * x);
  const SE3 E = align_rigid(a, b);
  REQUIRE(rotation_angle(E.R, T.R) < 1e-10);
  REQUIRE((E.t - T.t).norm() < 1e-10);
}

TEST_CASE("P3P returns the true pose among its solutions", "[pnp]") {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> U(-1, 1);
  int found = 0, trials = 500;
  for (int trial = 0; trial < trials; ++trial) {
    const SE3 T(so3_exp(Vec3(U(rng), U(rng), U(rng))), Vec3(U(rng), U(rng), 5 + U(rng)));
    std::array<Vec3, 3> X, f;
    for (int i = 0; i < 3; ++i) {
      // Points in front of the camera.
      const Vec3 Pc(U(rng), U(rng), 4 + 2 * std::abs(U(rng)));
      X[i] = T.inverse() * Pc;
      f[i] = Pc.normalized();
    }
    for (const SE3& S : p3p(f, X)) {
      if (rotation_angle(S.R, T.R) < 1e-6 && (S.t - T.t).norm() < 1e-6) {
        ++found;
        break;
      }
    }
  }
  CHECK(found >= trials - 2);  // allow a couple of near-degenerate draws
}

TEST_CASE("PnP RANSAC with 40% outliers and refinement", "[pnp]") {
  SyntheticOptions o;
  o.num_cameras = 1;
  o.num_points = 400;
  o.pixel_noise = 0.5;
  o.outlier_ratio = 0.4;
  const SyntheticScene s = make_synthetic_scene(o);
  std::vector<Vec2> uv;
  std::vector<Vec3> X;
  for (const auto& ob : s.observations) {
    uv.push_back(ob.uv);
    X.push_back(s.points[ob.point]);
  }
  RansacOptions opts;
  opts.threshold = 3.0;
  const auto res = pnp_ransac(uv, X, s.cameras[0].K, opts);
  REQUIRE(res.has_value());
  const SE3& T = s.cameras[0].pose;
  CHECK(rotation_angle(res->pose.R, T.R) < 1e-3);
  CHECK((res->pose.center() - T.center()).norm() < 0.01);
  int tp = 0, n_in = 0;
  for (size_t i = 0; i < uv.size(); ++i) {
    n_in += !s.is_outlier[i];
    tp += res->inlier_mask[i] && !s.is_outlier[i];
  }
  CHECK(tp > 0.97 * n_in);
}
