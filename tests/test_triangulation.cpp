#include <catch2/catch_test_macros.hpp>
#include <random>

#include "sfm/synthetic.hpp"
#include "sfm/triangulation.hpp"

using namespace sfm;

TEST_CASE("DLT triangulation is exact without noise for 2 and 5 views", "[triangulation]") {
  SyntheticOptions o;
  o.num_cameras = 5;
  o.num_points = 50;
  const SyntheticScene s = make_synthetic_scene(o);
  for (int nv : {2, 5}) {
    for (int j = 0; j < o.num_points; ++j) {
      std::vector<SE3> poses;
      std::vector<Vec2> x;
      for (int i = 0; i < nv; ++i) {
        Vec2 uv;
        if (!s.cameras[i].project(s.points[j], &uv)) continue;
        poses.push_back(s.cameras[i].pose);
        x.push_back(s.cameras[i].K.unproject(uv));
      }
      if (poses.size() < 2) continue;
      REQUIRE((triangulate_dlt(poses, x) - s.points[j]).norm() < 1e-8);
    }
  }
}

TEST_CASE("nonlinear refinement does not increase reprojection error", "[triangulation]") {
  SyntheticOptions o;
  o.num_cameras = 4;
  o.num_points = 100;
  o.pixel_noise = 1.0;
  const SyntheticScene s = make_synthetic_scene(o);
  std::vector<std::vector<int>> obs_of_point(o.num_points);
  for (size_t k = 0; k < s.observations.size(); ++k)
    obs_of_point[s.observations[k].point].push_back(static_cast<int>(k));
  double sum_before = 0, sum_after = 0, err_dlt = 0, err_ref = 0;
  int n = 0;
  for (int j = 0; j < o.num_points; ++j) {
    if (obs_of_point[j].size() < 3) continue;
    std::vector<SE3> poses;
    std::vector<Camera> cams;
    std::vector<Vec2> x, uv;
    for (int k : obs_of_point[j]) {
      const auto& ob = s.observations[k];
      cams.push_back(s.cameras[ob.camera]);
      poses.push_back(s.cameras[ob.camera].pose);
      uv.push_back(ob.uv);
      x.push_back(s.cameras[ob.camera].K.unproject(ob.uv));
    }
    Vec3 X = triangulate_dlt(poses, x);
    err_dlt += (X - s.points[j]).norm();
    Vec3 X0 = X;
    sum_before += refine_point(cams, uv, &X0, 0);
    sum_after += refine_point(cams, uv, &X, 10);
    err_ref += (X - s.points[j]).norm();
    ++n;
  }
  REQUIRE(n > 50);
  CHECK(sum_after <= sum_before + 1e-9);
  CHECK(err_ref / n < 0.02);  // ~1 px noise at ~6 m with f = 1000
}

TEST_CASE("triangulation angle", "[triangulation]") {
  CHECK(std::abs(triangulation_angle(Vec3(-1, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0)) - M_PI / 2) <
        1e-12);
}
