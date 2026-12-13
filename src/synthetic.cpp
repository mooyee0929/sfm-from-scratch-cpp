#include "sfm/synthetic.hpp"

#include <cmath>
#include <random>

namespace sfm {

SE3 look_at(const Vec3& center, const Vec3& target, const Vec3& up) {
  const Vec3 z = (target - center).normalized();  // optical axis
  Vec3 x = z.cross(up);
  if (x.norm() < 1e-9) x = z.cross(Vec3(1, 0, 0));
  x.normalize();
  const Vec3 y = z.cross(x);  // image y points "down" relative to up
  Mat3 R;                     // rows are the camera axes in world coordinates
  R.row(0) = x.transpose();
  R.row(1) = y.transpose();
  R.row(2) = z.transpose();
  return SE3(R, -R * center);
}

SyntheticScene make_synthetic_scene(const SyntheticOptions& o) {
  std::mt19937_64 rng(o.seed);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  std::normal_distribution<double> N(0.0, 1.0);

  SyntheticScene s;
  Intrinsics K;
  K.f = o.focal;
  K.cx = o.width / 2.0;
  K.cy = o.height / 2.0;
  for (int i = 0; i < o.num_cameras; ++i) {
    const double a = o.num_cameras > 1 ? -o.arc / 2 + o.arc * i / (o.num_cameras - 1) : 0.0;
    const Vec3 c(o.radius * std::cos(a), o.radius * std::sin(a), 1.0 + 0.3 * U(rng));
    const Vec3 target(0.2 * U(rng), 0.2 * U(rng), 0.2 * U(rng));
    s.cameras.push_back({look_at(c, target), K});
  }
  for (int j = 0; j < o.num_points; ++j) {
    Vec3 X(U(rng), U(rng), U(rng));
    X *= o.point_extent;
    if (o.planar) X.x() = 0.0;  // the plane x = 0 faces the camera ring
    s.points.push_back(X);
  }
  std::uniform_real_distribution<double> Uw(0.0, o.width), Uh(0.0, o.height), U01(0.0, 1.0);
  for (int i = 0; i < o.num_cameras; ++i) {
    for (int j = 0; j < o.num_points; ++j) {
      Vec2 uv;
      if (!s.cameras[i].project(s.points[j], &uv)) continue;
      if (uv.x() < 0 || uv.y() < 0 || uv.x() >= o.width || uv.y() >= o.height) continue;
      bool outlier = false;
      if (o.outlier_ratio > 0.0 && U01(rng) < o.outlier_ratio) {
        uv = Vec2(Uw(rng), Uh(rng));
        outlier = true;
      } else if (o.pixel_noise > 0.0) {
        uv += o.pixel_noise * Vec2(N(rng), N(rng));
      }
      s.observations.push_back({i, j, uv});
      s.is_outlier.push_back(outlier);
    }
  }
  return s;
}

}  // namespace sfm
