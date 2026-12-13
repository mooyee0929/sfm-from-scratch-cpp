#include "sfm/bal.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace sfm {

BAProblem load_bal(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (!f) throw std::runtime_error("cannot open " + path);
  int nc = 0, np = 0, no = 0;
  if (std::fscanf(f, "%d %d %d", &nc, &np, &no) != 3) {
    std::fclose(f);
    throw std::runtime_error("bad BAL header in " + path);
  }
  BAProblem p;
  p.observations.resize(no);
  for (int i = 0; i < no; ++i) {
    Observation& o = p.observations[i];
    double x, y;
    if (std::fscanf(f, "%d %d %lf %lf", &o.camera, &o.point, &x, &y) != 4) {
      std::fclose(f);
      throw std::runtime_error("bad BAL observation in " + path);
    }
    o.uv = Vec2(x, y);
  }
  p.poses.resize(nc);
  p.intrinsics.resize(nc);
  for (int c = 0; c < nc; ++c) {
    double v[9];
    for (double& x : v) {
      if (std::fscanf(f, "%lf", &x) != 1) {
        std::fclose(f);
        throw std::runtime_error("bad BAL camera in " + path);
      }
    }
    p.poses[c].R = so3_exp(Vec3(v[0], v[1], v[2]));
    p.poses[c].t = Vec3(v[3], v[4], v[5]);
    Intrinsics& K = p.intrinsics[c];
    K.f = v[6];
    K.k1 = v[7];
    K.k2 = v[8];
    K.cx = K.cy = 0.0;
    K.bal_convention = true;
  }
  p.points.resize(np);
  for (int i = 0; i < np; ++i) {
    double x, y, z;
    if (std::fscanf(f, "%lf %lf %lf", &x, &y, &z) != 3) {
      std::fclose(f);
      throw std::runtime_error("bad BAL point in " + path);
    }
    p.points[i] = Vec3(x, y, z);
  }
  std::fclose(f);
  return p;
}

void save_bal(const BAProblem& p, const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + path);
  std::fprintf(f, "%zu %zu %zu\n", p.poses.size(), p.points.size(), p.observations.size());
  for (const auto& o : p.observations)
    std::fprintf(f, "%d %d %.17g %.17g\n", o.camera, o.point, o.uv.x(), o.uv.y());
  for (size_t c = 0; c < p.poses.size(); ++c) {
    const Vec3 w = so3_log(p.poses[c].R);
    const Vec3& t = p.poses[c].t;
    const Intrinsics& K = p.intrinsics[c];
    for (double v : {w.x(), w.y(), w.z(), t.x(), t.y(), t.z(), K.f, K.k1, K.k2})
      std::fprintf(f, "%.17g\n", v);
  }
  for (const auto& X : p.points) std::fprintf(f, "%.17g\n%.17g\n%.17g\n", X.x(), X.y(), X.z());
  std::fclose(f);
}

}  // namespace sfm
