#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <random>

#include "sfm/lie.hpp"

using namespace sfm;
using Catch::Matchers::WithinAbs;

TEST_CASE("hat and vee are inverse and hat is the cross product", "[lie]") {
  const Vec3 v(0.3, -1.2, 2.0), w(-0.7, 0.1, 0.5);
  REQUIRE((vee(hat(v)) - v).norm() < 1e-15);
  REQUIRE((hat(v) * w - v.cross(w)).norm() < 1e-15);
  REQUIRE((hat(v) + hat(v).transpose()).norm() < 1e-15);
}

TEST_CASE("so3 exp/log round trip over random rotations", "[lie]") {
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  for (int i = 0; i < 1000; ++i) {
    Vec3 w(U(rng), U(rng), U(rng));
    w = w.normalized() * (3.1 * std::abs(U(rng)));
    const Mat3 R = so3_exp(w);
    REQUIRE((R.transpose() * R - Mat3::Identity()).norm() < 1e-12);
    REQUIRE_THAT(R.determinant(), WithinAbs(1.0, 1e-12));
    REQUIRE((so3_log(R) - w).norm() < 1e-9);
  }
}

TEST_CASE("so3 exp matches Eigen AngleAxis and handles tiny and near-pi angles", "[lie]") {
  const Vec3 axis = Vec3(1, 2, 3).normalized();
  for (double theta : {1e-10, 1e-5, 0.5, 2.0, M_PI - 1e-6, M_PI}) {
    const Mat3 R = so3_exp(axis * theta);
    const Mat3 Re = Eigen::AngleAxisd(theta, axis).toRotationMatrix();
    REQUIRE((R - Re).norm() < 1e-9);
    const Vec3 w = so3_log(R);
    // At exactly pi the axis sign is ambiguous; compare rotations instead.
    REQUIRE((so3_exp(w) - R).norm() < 1e-6);
  }
}

TEST_CASE("left Jacobian is the derivative of exp", "[lie]") {
  const Vec3 w(0.4, -0.3, 0.9), d(1e-6, -2e-6, 1.5e-6);
  const Mat3 lhs = so3_exp(w + d);
  const Mat3 rhs = so3_exp(so3_left_jacobian(w) * d) * so3_exp(w);
  REQUIRE((lhs - rhs).norm() < 1e-11);
}

TEST_CASE("SE3 composition, inverse and exp/log", "[lie]") {
  const SE3 A(so3_exp(Vec3(0.1, 0.2, -0.3)), Vec3(1, 2, 3));
  const SE3 B(so3_exp(Vec3(-0.4, 0.0, 0.2)), Vec3(-1, 0.5, 0));
  const Vec3 X(0.3, -0.2, 4.0);
  REQUIRE(((A * B) * X - A * (B * X)).norm() < 1e-12);
  REQUIRE(((A * A.inverse()).matrix() - Mat4::Identity()).norm() < 1e-12);
  REQUIRE((A.center() - (-A.R.transpose() * A.t)).norm() < 1e-15);
  Vec6 xi;
  xi << 0.5, -0.2, 1.0, 0.3, -0.1, 0.7;
  REQUIRE((SE3::exp(xi).log() - xi).norm() < 1e-10);
}

TEST_CASE("orthonormalize returns the nearest rotation", "[lie]") {
  const Mat3 R = so3_exp(Vec3(0.3, 0.2, 0.1));
  const Mat3 noisy = R + 1e-3 * Mat3::Ones();
  const Mat3 P = orthonormalize(noisy);
  REQUIRE((P.transpose() * P - Mat3::Identity()).norm() < 1e-12);
  REQUIRE(rotation_angle(P, R) < 2e-3);
}
