#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <filesystem>
#include <random>

#include "sfm/colmap_io.hpp"
#include "sfm/features_io.hpp"
#include "sfm/incremental_sfm.hpp"
#include "sfm/pnp.hpp"
#include "sfm/synthetic.hpp"

using namespace sfm;
namespace fs = std::filesystem;

namespace {

// Feature database from a synthetic scene: each visible projection becomes a
// keypoint; matches are the true correspondences plus random wrong ones.
FeatureDatabase make_database(const SyntheticScene& s, double outlier_matches, uint64_t seed) {
  FeatureDatabase db;
  const int nc = static_cast<int>(s.cameras.size());
  std::vector<std::unordered_map<int, int>> kp_of_point(nc);
  for (int c = 0; c < nc; ++c) {
    FeatureImage im;
    im.name = "img_" + std::to_string(c) + ".png";
    im.width = 1280;
    im.height = 960;
    im.focal_prior = s.cameras[c].K.f;
    im.cx = s.cameras[c].K.cx;
    im.cy = s.cameras[c].K.cy;
    im.camera_group = 0;
    db.images.push_back(im);
  }
  for (const auto& o : s.observations) {
    kp_of_point[o.camera][o.point] = static_cast<int>(db.images[o.camera].keypoints.size());
    db.images[o.camera].keypoints.push_back(o.uv);
    db.images[o.camera].colors.push_back({200, 100, 50});
  }
  std::mt19937_64 rng(seed);
  for (int i = 0; i < nc; ++i) {
    for (int j = i + 1; j < nc; ++j) {
      FeatureMatches fm;
      fm.i = i;
      fm.j = j;
      for (const auto& [pt, ki] : kp_of_point[i]) {
        auto it = kp_of_point[j].find(pt);
        if (it != kp_of_point[j].end()) fm.matches.push_back({ki, it->second});
      }
      const int n_out = static_cast<int>(outlier_matches * fm.matches.size());
      std::uniform_int_distribution<int> ui(0, static_cast<int>(db.images[i].keypoints.size()) - 1);
      std::uniform_int_distribution<int> uj(0, static_cast<int>(db.images[j].keypoints.size()) - 1);
      for (int k = 0; k < n_out; ++k) fm.matches.push_back({ui(rng), uj(rng)});
      if (!fm.matches.empty()) db.pairs.push_back(fm);
    }
  }
  return db;
}

}  // namespace

TEST_CASE("feature file round trip", "[io]") {
  SyntheticOptions o;
  o.num_cameras = 3;
  const SyntheticScene s = make_synthetic_scene(o);
  const FeatureDatabase db = make_database(s, 0.1, 1);
  const fs::path path = fs::temp_directory_path() / "sfm_test_features.bin";
  write_features(db, path.string());
  const FeatureDatabase rd = read_features(path.string());
  REQUIRE(rd.images.size() == db.images.size());
  REQUIRE(rd.pairs.size() == db.pairs.size());
  REQUIRE(rd.images[1].name == db.images[1].name);
  REQUIRE(rd.images[2].keypoints.size() == db.images[2].keypoints.size());
  REQUIRE((rd.images[2].keypoints[5] - db.images[2].keypoints[5]).norm() < 1e-3);
  REQUIRE(rd.pairs[0].matches == db.pairs[0].matches);
  fs::remove(path);
}

TEST_CASE("incremental SfM recovers a synthetic scene up to a similarity", "[sfm]") {
  SyntheticOptions o;
  o.num_cameras = 12;
  o.num_points = 1500;
  o.arc = 2.0;
  o.pixel_noise = 0.5;
  o.seed = 99;
  const SyntheticScene s = make_synthetic_scene(o);
  const FeatureDatabase db = make_database(s, 0.15, 2);
  IncrementalOptions opts;
  opts.verbose = false;
  IncrementalStats st;
  const Reconstruction rec = incremental_sfm(db, opts, &st);
  REQUIRE(st.num_registered == o.num_cameras);
  CHECK(st.mean_reproj_error < 1.0);
  std::vector<int> views(o.num_points, 0);
  for (const auto& ob : s.observations) ++views[ob.point];
  const auto multi_view = std::count_if(views.begin(), views.end(), [](int v) { return v >= 2; });
  INFO("points " << st.num_points << " of " << multi_view << " seen twice or more");
  CHECK(st.num_points > 0.85 * multi_view);

  // Align estimated camera centres to the truth with a similarity transform
  // (scale from centre spreads, then rigid alignment of the scaled centres).
  std::vector<Vec3> est, gt;
  for (int c = 0; c < o.num_cameras; ++c) {
    est.push_back(rec.images.at(c + 1).pose.center());
    gt.push_back(s.cameras[c].pose.center());
  }
  Vec3 me = Vec3::Zero(), mg = Vec3::Zero();
  for (int c = 0; c < o.num_cameras; ++c) {
    me += est[c] / o.num_cameras;
    mg += gt[c] / o.num_cameras;
  }
  double se = 0, sg = 0;
  for (int c = 0; c < o.num_cameras; ++c) {
    se += (est[c] - me).norm();
    sg += (gt[c] - mg).norm();
  }
  std::vector<Vec3> scaled;
  for (auto& e : est) scaled.push_back((e - me) * (sg / se) + mg);
  const SE3 T = align_rigid(scaled, gt);
  double max_err = 0;
  for (int c = 0; c < o.num_cameras; ++c) max_err = std::max(max_err, (T * scaled[c] - gt[c]).norm());
  CHECK(max_err < 0.02);  // camera ring radius is 6

  // Relative rotations are exact up to noise.
  for (int c = 1; c < o.num_cameras; ++c) {
    const Mat3 Rrel_est = rec.images.at(c + 1).pose.R * rec.images.at(1).pose.R.transpose();
    const Mat3 Rrel_gt = s.cameras[c].pose.R * s.cameras[0].pose.R.transpose();
    CHECK(rotation_angle(Rrel_est, Rrel_gt) < 0.2 * M_PI / 180);
  }

  // COLMAP text round trip keeps poses, points and tracks.
  const fs::path dir = fs::temp_directory_path() / "sfm_test_model";
  write_colmap_text(rec, dir.string());
  const Reconstruction rd = read_colmap_text(dir.string());
  REQUIRE(rd.images.size() == static_cast<size_t>(st.num_registered));
  REQUIRE(rd.points.size() == rec.points.size());
  for (const auto& [id, im] : rec.images) {
    CHECK((rd.images.at(id).pose.matrix() - im.pose.matrix()).norm() < 1e-9);
  }
  const auto& p0 = *rec.points.begin();
  CHECK(rd.points.at(p0.first).track.size() == p0.second.track.size());
  fs::remove_all(dir);
}

TEST_CASE("BAL problems survive the COLMAP conversion with identical residuals", "[io]") {
  SyntheticOptions o;
  o.num_cameras = 4;
  o.num_points = 50;
  const SyntheticScene s = make_synthetic_scene(o);
  BAProblem p;
  const Mat3 F = Vec3(1, -1, -1).asDiagonal();
  for (auto c : s.cameras) {
    c.pose = SE3(F * c.pose.R, F * c.pose.t);
    c.K.bal_convention = true;
    c.K.cx = c.K.cy = 0;
    c.K.k1 = -0.02;
    p.poses.push_back(c.pose);
    p.intrinsics.push_back(c.K);
  }
  p.points = s.points;
  for (auto ob : s.observations) {
    ob.uv += Vec2(3.0, -2.0);  // non-zero residuals
    p.observations.push_back(ob);
  }
  const Reconstruction rec = bal_to_reconstruction(p);
  std::vector<int> imgs, pts;
  const BAProblem q = reconstruction_to_problem(rec, &imgs, &pts);
  REQUIRE(q.observations.size() == p.observations.size());
  CHECK(std::abs(ba_cost(q) - ba_cost(p)) < 1e-9 * ba_cost(p));
}

TEST_CASE("unknown focal length: grid search + BA refinement recover it", "[sfm]") {
  SyntheticOptions o;
  o.num_cameras = 10;
  o.num_points = 1500;
  o.arc = 1.6;
  o.pixel_noise = 0.5;
  o.seed = 123;
  const SyntheticScene s = make_synthetic_scene(o);
  FeatureDatabase db = make_database(s, 0.1, 3);
  for (auto& im : db.images) im.focal_prior = 0.0;  // no EXIF, no calibration
  IncrementalOptions opts;
  opts.verbose = false;
  opts.refine_intrinsics = true;
  IncrementalStats st;
  const Reconstruction rec = incremental_sfm(db, opts, &st);
  const double f_true = s.cameras[0].K.f;  // 1000 px, image 1280 x 960
  INFO("search factor " << st.focal_search_factor);
  CHECK(std::abs(st.focal_search_factor * 1280.0 - f_true) < 0.1 * f_true);
  REQUIRE(st.num_registered == o.num_cameras);
  const double f_est = rec.cameras.begin()->second.K.f;
  INFO("refined focal " << f_est);
  CHECK(std::abs(f_est - f_true) < 0.01 * f_true);
}

TEST_CASE("shared intrinsics: mean distortion + final BA with the shared camera fit the written model",
          "[sfm]") {
  SyntheticOptions o;
  o.num_cameras = 10;
  o.num_points = 1500;
  o.arc = 1.6;
  o.pixel_noise = 0.5;
  o.seed = 123;
  const SyntheticScene s = make_synthetic_scene(o);
  FeatureDatabase db = make_database(s, 0.1, 3);
  for (auto& im : db.images) im.focal_prior = 0.9 * s.cameras[0].K.f;  // EXIF-like prior, 10% off
  IncrementalOptions opts;
  opts.verbose = false;
  opts.refine_intrinsics = true;
  opts.mean_distortion = true;
  opts.final_shared_ba = true;
  IncrementalStats st;
  const Reconstruction rec = incremental_sfm(db, opts, &st);
  REQUIRE(st.num_registered == o.num_cameras);
  REQUIRE(rec.cameras.size() == 1);
  const Intrinsics& K = rec.cameras.begin()->second.K;
  INFO("f " << K.f << " k1 " << K.k1 << " reprojection " << st.mean_reproj_error);
  CHECK(std::abs(K.f - s.cameras[0].K.f) < 0.01 * s.cameras[0].K.f);
  CHECK(std::abs(K.k1) < 0.01);  // the synthetic cameras have no distortion
  // The reported error is measured with the one written camera; with 0.5 px noise it must
  // stay near the noise level.
  CHECK(st.mean_reproj_error < 0.8);
}
