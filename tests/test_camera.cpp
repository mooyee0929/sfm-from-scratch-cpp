#include <catch2/catch_test_macros.hpp>

#include "sfm/bundle_adjustment.hpp"
#include "sfm/camera.hpp"
#include "sfm/synthetic.hpp"

using namespace sfm;

TEST_CASE("project and unproject are inverse with radial distortion", "[camera]") {
  for (bool bal : {false, true}) {
    Intrinsics K;
    K.f = 800;
    K.cx = bal ? 0 : 640;
    K.cy = bal ? 0 : 480;
    K.k1 = -0.12;
    K.k2 = 0.03;
    K.bal_convention = bal;
    const double s = K.sign();
    for (double x : {-0.4, 0.0, 0.3}) {
      for (double y : {-0.3, 0.1, 0.35}) {
        const Vec3 Pc = Vec3(x, y, 1.0) * 2.5 * s;
        Vec2 uv;
        REQUIRE(K.project(Pc, &uv));
        const Vec3 b = K.bearing(uv);
        REQUIRE((b - Pc.normalized()).norm() < 1e-9);
      }
    }
    Vec2 behind;
    REQUIRE_FALSE(K.project(Vec3(0, 0, -1.0) * s, &behind));
  }
}

TEST_CASE("analytic reprojection Jacobians match central differences", "[camera]") {
  for (bool bal : {false, true}) {
    SyntheticOptions o;
    o.num_points = 100;
    SyntheticScene s = make_synthetic_scene(o);
    BAProblem p;
    for (auto& c : s.cameras) {
      c.K.k1 = -0.05;
      c.K.k2 = 0.01;
      if (bal) {
        // Flip the camera so that it looks down -z (BAL convention).
        const Mat3 F = Vec3(1, -1, -1).asDiagonal();
        c.pose = SE3(F * c.pose.R, F * c.pose.t);
        c.K.bal_convention = true;
      }
      p.poses.push_back(c.pose);
      p.intrinsics.push_back(c.K);
    }
    p.points = s.points;
    p.observations = s.observations;
    const JacobianCheck jc = check_jacobians(p, 500, 1e-6);
    REQUIRE(jc.num_checked > 100);
    CHECK(jc.max_rel_error < 1e-6);
  }
}
