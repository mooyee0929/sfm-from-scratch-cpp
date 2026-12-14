#include "sfm/incremental_sfm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "sfm/pnp.hpp"
#include "sfm/triangulation.hpp"
#include "sfm/two_view.hpp"

namespace sfm {

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kDeg = M_PI / 180.0;

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Adds the time between construction and destruction to *dst.
struct ScopedTimer {
  double* dst;
  Clock::time_point t0 = Clock::now();
  explicit ScopedTimer(double* d) : dst(d) {}
  ~ScopedTimer() { *dst += seconds_since(t0); }
};

struct UnionFind {
  std::vector<int> parent;
  explicit UnionFind(int n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  int find(int x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  }
  void unite(int a, int b) {
    a = find(a);
    b = find(b);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);
  }
};

// State of one reconstruction run.
class Mapper {
 public:
  Mapper(const FeatureDatabase& db, const IncrementalOptions& opts) : db_(db), opts_(opts) {}

  // init_poses: image name -> pose. Empty: incremental mapping from an
  // initial pair. Otherwise every listed image starts registered at its pose
  // (e.g. from a feed-forward model) and the model is built by triangulation
  // and global BA with a shrinking outlier threshold.
  Reconstruction run(IncrementalStats* stats, const std::map<std::string, SE3>& init_poses = {},
                     const MapExtras& extras = {});

 private:
  int image_id(int idx) const { return idx + 1; }
  int image_index(int id) const { return id - 1; }
  Image& image(int idx) { return rec_.images.at(image_id(idx)); }
  const Intrinsics& K(int idx) const {
    return rec_.cameras.at(rec_.images.at(image_id(idx)).camera_id).K;
  }
  Camera camera(int idx) const {
    const Image& im = rec_.images.at(image_id(idx));
    return {im.pose, rec_.cameras.at(im.camera_id).K};
  }

  void log(const char* fmt, ...) const;
  bool initialize();
  bool register_next_image();
  int triangulate_image(int idx);
  void local_ba(int idx);
  void global_ba(int iterations);
  void run_ba(const std::vector<int>& variable_images, const std::vector<int>& point_ids,
              int iterations, bool global);
  double search_focal(const std::vector<Intrinsics>& Ks);
  int filter_points(const std::vector<int>& point_ids);
  void build_correspondences();
  int complete_points(const std::vector<int>& point_ids);
  int merge_points(const std::vector<int>& point_ids);
  void complete_and_merge(const std::vector<int>& point_ids);
  void add_observation(int pid, int idx, int kp);
  void finalize_colors();

  const FeatureDatabase& db_;
  bool from_poses(const std::map<std::string, SE3>& init_poses);
  bool choose_gauge(const std::map<std::string, SE3>& init_poses);
  bool warm_start(const Reconstruction& prev, const std::map<std::string, SE3>& init_poses);
  void final_refinement(int iterations);
  IncrementalOptions opts_;  // a copy: from_poses changes the outlier threshold
  Reconstruction rec_;
  std::vector<VerifiedPair> pairs_;
  std::vector<std::vector<int>> kp_track_;               // image idx -> kp -> track
  std::vector<std::vector<std::array<int, 2>>> tracks_;  // track -> (image idx, kp)
  std::vector<int> track_point_;                         // track -> point id or -1
  std::vector<char> tried_and_failed_;
  // image idx -> keypoint -> verified matches (image idx, keypoint); built only
  // when track completion or merging is on.
  std::vector<std::vector<std::vector<std::array<int, 2>>>> corr_;
  int init_i_ = -1, init_j_ = -1;
  int last_global_size_ = 0;
  IncrementalStats st_;
};

void Mapper::log(const char* fmt, ...) const {
  if (!opts_.verbose) return;
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fflush(stderr);
}

void Mapper::add_observation(int pid, int idx, int kp) {
  Point3D& p = rec_.points.at(pid);
  p.track.push_back({image_id(idx), kp});
  image(idx).point3d[kp] = pid;
}

bool Mapper::initialize() {
  // Time spent here, minus the global BA (solver, filter, re-triangulation) it runs.
  const auto t_init = Clock::now();
  const double nested0 = st_.seconds_global_ba + st_.seconds_filter + st_.seconds_triangulate;
  struct InitTimer {
    IncrementalStats& st;
    Clock::time_point t0;
    double nested0;
    ~InitTimer() {
      st.seconds_init += seconds_since(t0) -
                         (st.seconds_global_ba + st.seconds_filter + st.seconds_triangulate - nested0);
    }
  } init_timer{st_, t_init, nested0};
  std::vector<int> order(pairs_.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return pairs_[a].inliers.size() > pairs_[b].inliers.size();
  });
  int tried = 0;
  for (int pi : order) {
    const VerifiedPair& vp = pairs_[pi];
    if (static_cast<int>(vp.inliers.size()) < opts_.init_min_inliers) break;
    if (vp.num_h_inliers > opts_.init_max_h_ratio * static_cast<double>(vp.inliers.size())) continue;
    if (++tried > 50) break;
    const int i = vp.i, j = vp.j;
    std::vector<Vec2> n1, n2;
    for (const auto& m : vp.inliers) {
      n1.push_back(K(i).unproject(db_.images[i].keypoints[m[0]]));
      n2.push_back(K(j).unproject(db_.images[j].keypoints[m[1]]));
    }
    RansacOptions ro;
    ro.threshold = opts_.verify_max_error_px / K(i).f;
    ro.seed = opts_.seed + 17;
    ro.msac = opts_.ransac_msac;
    ro.lo = opts_.ransac_lo;
    RansacReport rep;
    const auto E = estimate_essential_ransac(n1, n2, ro, &rep);
    if (!E) continue;
    const RelativePose rp = recover_pose(*E, n1, n2, rep.inlier_mask);
    const SE3 Ti, Tj(rp.R, rp.t);
    const Camera ci{Ti, K(i)}, cj{Tj, K(j)};
    const Vec3 c1 = Ti.center(), c2 = Tj.center();

    struct Candidate {
      int track, kpi, kpj;
      Vec3 X;
    };
    std::vector<Candidate> good;
    std::vector<double> angles;
    for (size_t k = 0; k < vp.inliers.size(); ++k) {
      if (!rp.in_front_mask[k]) continue;
      const int kpi = vp.inliers[k][0], kpj = vp.inliers[k][1];
      const int t = kp_track_[i][kpi];
      if (t < 0 || kp_track_[j][kpj] != t) continue;
      Vec3 X = triangulate_dlt({Ti, Tj}, {n1[k], n2[k]});
      if (!X.allFinite()) continue;
      refine_point({ci, cj}, {db_.images[i].keypoints[kpi], db_.images[j].keypoints[kpj]}, &X, 5);
      Vec2 u1, u2;
      if (!ci.project(X, &u1) || !cj.project(X, &u2)) continue;
      if ((u1 - db_.images[i].keypoints[kpi]).norm() > opts_.max_reproj_error_px ||
          (u2 - db_.images[j].keypoints[kpj]).norm() > opts_.max_reproj_error_px)
        continue;
      const double ang = triangulation_angle(c1, c2, X);
      angles.push_back(ang);
      if (ang < opts_.tri_min_angle_deg * kDeg) continue;
      good.push_back({t, kpi, kpj, X});
    }
    if (angles.empty()) continue;
    std::nth_element(angles.begin(), angles.begin() + angles.size() / 2, angles.end());
    const double median = angles[angles.size() / 2];
    log("init candidate (%d,%d): %zu inliers, %zu points, median angle %.2f deg\n", i, j,
        vp.inliers.size(), good.size(), median / kDeg);
    if (median < opts_.init_min_angle_deg * kDeg ||
        static_cast<int>(good.size()) < opts_.init_min_inliers)
      continue;

    image(i).pose = Ti;
    image(i).registered = true;
    image(j).pose = Tj;
    image(j).registered = true;
    for (const auto& g : good) {
      Point3D p;
      p.X = g.X;
      p.track = {{image_id(i), g.kpi}, {image_id(j), g.kpj}};
      track_point_[g.track] = rec_.add_point(p);
    }
    init_i_ = i;
    init_j_ = j;
    st_.init_i = i;
    st_.init_j = j;
    global_ba(opts_.global_ba_iterations);
    log("initialized with images %d and %d: %zu points\n", i, j, rec_.points.size());
    return true;
  }
  return false;
}

int Mapper::triangulate_image(int idx) {
  ScopedTimer timer(&st_.seconds_triangulate);
  int added = 0;
  const auto& kps = db_.images[idx].keypoints;
  for (size_t kp = 0; kp < kps.size(); ++kp) {
    const int t = kp_track_[idx][kp];
    if (t < 0 || track_point_[t] >= 0) continue;
    std::vector<int> imgs, kpts;
    for (const auto& el : tracks_[t]) {
      if (!image(el[0]).registered) continue;
      // A keypoint added to another point by track completion stays there.
      if (image(el[0]).point3d[el[1]] >= 0) continue;
      imgs.push_back(el[0]);
      kpts.push_back(el[1]);
    }
    if (imgs.size() < 2) continue;
    std::vector<SE3> poses;
    std::vector<Vec2> norm;
    for (size_t k = 0; k < imgs.size(); ++k) {
      poses.push_back(image(imgs[k]).pose);
      norm.push_back(K(imgs[k]).unproject(db_.images[imgs[k]].keypoints[kpts[k]]));
    }
    Vec3 X = triangulate_dlt(poses, norm);
    if (!X.allFinite()) continue;
    // Keep the observations that agree with the point.
    std::vector<Camera> cams;
    std::vector<Vec2> uvs;
    std::vector<int> keep;
    for (size_t k = 0; k < imgs.size(); ++k) {
      const Camera c = camera(imgs[k]);
      Vec2 uv;
      if (!c.project(X, &uv)) continue;
      if ((uv - db_.images[imgs[k]].keypoints[kpts[k]]).norm() > opts_.max_reproj_error_px)
        continue;
      cams.push_back(c);
      uvs.push_back(db_.images[imgs[k]].keypoints[kpts[k]]);
      keep.push_back(static_cast<int>(k));
    }
    if (keep.size() < 2) continue;
    refine_point(cams, uvs, &X, 5);
    double max_angle = 0.0;
    for (size_t a = 0; a < keep.size(); ++a)
      for (size_t b = a + 1; b < keep.size(); ++b)
        max_angle = std::max(max_angle, triangulation_angle(cams[a].pose.center(),
                                                            cams[b].pose.center(), X));
    if (max_angle < opts_.tri_min_angle_deg * kDeg) continue;
    Point3D p;
    p.X = X;
    for (int k : keep) p.track.push_back({image_id(imgs[k]), kpts[k]});
    // Re-check after refinement.
    bool ok = true;
    for (size_t k = 0; k < cams.size() && ok; ++k) {
      Vec2 uv;
      ok = cams[k].project(X, &uv) && (uv - uvs[k]).norm() <= opts_.max_reproj_error_px;
    }
    if (!ok) continue;
    track_point_[t] = rec_.add_point(p);
    ++added;
  }
  return added;
}

void Mapper::run_ba(const std::vector<int>& variable_images, const std::vector<int>& point_ids,
                    int iterations, bool global) {
  // Intrinsics are refined only in global BA once the model is well constrained.
  const bool refine = opts_.refine_intrinsics && global &&
                      rec_.num_registered() >= opts_.refine_intrinsics_min_images;
  BAProblem p;
  std::unordered_map<int, int> cam_index;  // image idx -> problem camera
  std::vector<int> cam_image;
  std::unordered_set<int> variable(variable_images.begin(), variable_images.end());
  auto get_cam = [&](int idx) {
    auto it = cam_index.find(idx);
    if (it != cam_index.end()) return it->second;
    const int c = static_cast<int>(p.poses.size());
    cam_index[idx] = c;
    cam_image.push_back(idx);
    p.poses.push_back(image(idx).pose);
    p.intrinsics.push_back(K(idx));
    return c;
  };
  for (int idx : variable_images) get_cam(idx);
  std::vector<int> used_points;
  for (int pid : point_ids) {
    auto it = rec_.points.find(pid);
    if (it == rec_.points.end()) continue;
    const int j = static_cast<int>(p.points.size());
    p.points.push_back(it->second.X);
    used_points.push_back(pid);
    for (const auto& el : it->second.track) {
      const int idx = image_index(el.image_id);
      p.observations.push_back({get_cam(idx), j, db_.images[idx].keypoints[el.keypoint]});
    }
  }
  if (p.observations.empty()) return;
  p.ensure_masks();
  for (size_t c = 0; c < p.poses.size(); ++c) {
    const int idx = cam_image[c];
    if (!variable.count(idx) || idx == init_i_) {
      p.hold_camera_constant(static_cast<int>(c));
      continue;
    }
    if (!refine) {
      p.camera_constant[c][6] = p.camera_constant[c][7] = p.camera_constant[c][8] = true;
    } else if (!opts_.refine_k2) {
      p.camera_constant[c][8] = true;
    }
    if (idx == init_j_) {
      // Fix the scale gauge: hold the largest translation component.
      int k = 0;
      image(idx).pose.t.cwiseAbs().maxCoeff(&k);
      p.camera_constant[c][k] = true;
    }
  }
  BAOptions bo;
  bo.max_iterations = iterations;
  bo.huber_delta = opts_.ba_huber_px;
  bo.cauchy = opts_.ba_cauchy;
  bo.num_threads = opts_.num_threads;
  {
    ScopedTimer timer(global ? &st_.seconds_global_ba : &st_.seconds_local_ba);
    const BASummary sum = bundle_adjust(&p, bo);
    if (global)
      log("  global BA: %d/%d iterations (%s), %.2fs\n", sum.iterations, iterations,
          sum.termination.c_str(), sum.total_seconds);
  }

  std::unordered_map<int, std::pair<double, int>> focal_sum;
  for (size_t c = 0; c < p.poses.size(); ++c) {
    const int idx = cam_image[c];
    if (!variable.count(idx)) continue;
    image(idx).pose = p.poses[c];
    if (refine) {
      auto& fs = focal_sum[image(idx).camera_id];
      fs.first += p.intrinsics[c].f;
      fs.second += 1;
    }
  }
  if (refine) {
    // Images sharing a camera model get the mean of their refined focal.
    for (const auto& [cid, fs] : focal_sum) rec_.cameras.at(cid).K.f = fs.first / fs.second;
    for (size_t c = 0; c < p.poses.size(); ++c) {
      const int idx = cam_image[c];
      if (!variable.count(idx)) continue;
      Intrinsics& Kc = rec_.cameras.at(image(idx).camera_id).K;
      Kc.k1 = p.intrinsics[c].k1;
      Kc.k2 = p.intrinsics[c].k2;
    }
  }
  for (size_t j = 0; j < used_points.size(); ++j) rec_.points.at(used_points[j]).X = p.points[j];
}

int Mapper::filter_points(const std::vector<int>& point_ids) {
  ScopedTimer timer(&st_.seconds_filter);
  int removed = 0;
  for (int pid : point_ids) {
    auto it = rec_.points.find(pid);
    if (it == rec_.points.end()) continue;
    std::vector<TrackElement> bad;
    for (const auto& el : it->second.track) {
      const int idx = image_index(el.image_id);
      Vec2 uv;
      if (!camera(idx).project(it->second.X, &uv) ||
          (uv - db_.images[idx].keypoints[el.keypoint]).norm() > opts_.max_reproj_error_px)
        bad.push_back(el);
    }
    for (const auto& el : bad) {
      ++removed;
      rec_.delete_observation(el.image_id, el.keypoint);
    }
    it = rec_.points.find(pid);
    if (it == rec_.points.end()) continue;
    double max_angle = 0.0;
    const auto& tr = it->second.track;
    for (size_t a = 0; a < tr.size(); ++a)
      for (size_t b = a + 1; b < tr.size(); ++b)
        max_angle = std::max(max_angle,
                             triangulation_angle(rec_.images.at(tr[a].image_id).pose.center(),
                                                 rec_.images.at(tr[b].image_id).pose.center(),
                                                 it->second.X));
    if (max_angle < opts_.tri_min_angle_deg * kDeg) {
      removed += static_cast<int>(tr.size());
      rec_.delete_point(pid);
    }
  }
  // Keep the track -> point table consistent with deletions.
  for (int& tp : track_point_)
    if (tp >= 0 && !rec_.points.count(tp)) tp = -1;
  return removed;
}

void Mapper::local_ba(int idx) {
  // Neighbours: registered images sharing the most points with `idx`.
  std::unordered_map<int, int> shared;
  std::vector<int> point_ids;
  for (int pid : image(idx).point3d) {
    if (pid < 0) continue;
    for (const auto& el : rec_.points.at(pid).track) {
      const int o = image_index(el.image_id);
      if (o != idx) ++shared[o];
    }
  }
  std::vector<std::pair<int, int>> ranked(shared.begin(), shared.end());
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
  std::vector<int> local = {idx};
  for (size_t k = 0; k < ranked.size() && static_cast<int>(local.size()) < opts_.local_ba_images; ++k)
    local.push_back(ranked[k].first);
  std::set<int> pts;
  for (int li : local)
    for (int pid : image(li).point3d)
      if (pid >= 0) pts.insert(pid);
  point_ids.assign(pts.begin(), pts.end());
  run_ba(local, point_ids, opts_.local_ba_iterations, false);
  filter_points(point_ids);
  complete_and_merge(point_ids);
  ++st_.num_local_ba;
}

void Mapper::global_ba(int iterations) {
  std::vector<int> imgs, pts;
  for (const auto& [id, im] : rec_.images)
    if (im.registered) imgs.push_back(image_index(id));
  for (const auto& [pid, p] : rec_.points) pts.push_back(pid);
  run_ba(imgs, pts, iterations, true);
  filter_points(pts);
  // Re-triangulate tracks that could not be triangulated (or were filtered)
  // earlier, now that the poses are refined.
  int added = 0;
  for (int idx : imgs) added += triangulate_image(idx);
  if (added > 0) log("  global BA: re-triangulated %d points\n", added);
  if (opts_.complete_tracks || opts_.merge_tracks) {
    std::vector<int> all;
    for (const auto& [pid, p] : rec_.points) all.push_back(pid);
    complete_and_merge(all);
  }
  last_global_size_ = static_cast<int>(imgs.size());
  ++st_.num_global_ba;
}

bool Mapper::register_next_image() {
  const auto t_reg = Clock::now();
  const int n = static_cast<int>(db_.images.size());
  std::vector<std::pair<int, int>> cands;  // (score, idx)
  for (int idx = 0; idx < n; ++idx) {
    if (image(idx).registered || tried_and_failed_[idx] > 2) continue;
    int score = 0;
    for (int t : kp_track_[idx])
      if (t >= 0 && track_point_[t] >= 0) ++score;
    if (score >= opts_.pnp_min_inliers) cands.emplace_back(score, idx);
  }
  std::sort(cands.rbegin(), cands.rend());
  int tried = 0;
  for (const auto& [score, idx] : cands) {
    if (++tried > opts_.max_candidates_per_round) break;
    std::vector<Vec2> uv;
    std::vector<Vec3> X;
    std::vector<int> kps;
    for (size_t kp = 0; kp < kp_track_[idx].size(); ++kp) {
      const int t = kp_track_[idx][kp];
      if (t < 0 || track_point_[t] < 0) continue;
      uv.push_back(db_.images[idx].keypoints[kp]);
      X.push_back(rec_.points.at(track_point_[t]).X);
      kps.push_back(static_cast<int>(kp));
    }
    RansacOptions ro;
    ro.threshold = opts_.pnp_max_error_px;
    ro.seed = opts_.seed + 1000 + idx;
    const auto res = pnp_ransac(uv, X, K(idx), ro);
    if (!res || res->num_inliers < opts_.pnp_min_inliers ||
        res->num_inliers < opts_.pnp_min_inlier_ratio * static_cast<double>(uv.size())) {
      log("  image %d: PnP failed (%d/%zu inliers)\n", idx, res ? res->num_inliers : 0, uv.size());
      ++tried_and_failed_[idx];
      continue;
    }
    st_.seconds_register += seconds_since(t_reg);
    image(idx).pose = res->pose;
    image(idx).registered = true;
    int added_obs = 0;
    for (size_t k = 0; k < kps.size(); ++k) {
      if (!res->inlier_mask[k]) continue;
      const int pid = track_point_[kp_track_[idx][kps[k]]];
      add_observation(pid, idx, kps[k]);
      ++added_obs;
    }
    const int new_pts = triangulate_image(idx);
    local_ba(idx);
    const int nreg = rec_.num_registered();
    if (nreg >= opts_.global_ba_growth * last_global_size_) global_ba(opts_.global_ba_iterations);
    log("registered image %d (%s): %d/%zu PnP inliers, +%d points, %d images, %zu points\n", idx,
        db_.images[idx].name.c_str(), added_obs, uv.size(), new_pts, nreg, rec_.points.size());
    return true;
  }
  st_.seconds_register += seconds_since(t_reg);
  return false;
}

void Mapper::build_correspondences() {
  const int n = static_cast<int>(db_.images.size());
  corr_.assign(n, {});
  for (int i = 0; i < n; ++i) corr_[i].resize(db_.images[i].keypoints.size());
  for (const auto& vp : pairs_)
    for (const auto& m : vp.inliers) {
      corr_[vp.i][m[0]].push_back({vp.j, m[1]});
      corr_[vp.j][m[1]].push_back({vp.i, m[0]});
    }
}

int Mapper::complete_points(const std::vector<int>& point_ids) {
  int added = 0;
  const double thr2 = opts_.max_reproj_error_px * opts_.max_reproj_error_px;
  for (int pid : point_ids) {
    auto it = rec_.points.find(pid);
    if (it == rec_.points.end()) continue;
    std::unordered_set<int> in_track;
    std::vector<std::array<int, 2>> queue;
    for (const auto& el : it->second.track) {
      in_track.insert(image_index(el.image_id));
      queue.push_back({image_index(el.image_id), el.keypoint});
    }
    for (size_t q = 0; q < queue.size(); ++q) {
      for (const auto& c : corr_[queue[q][0]][queue[q][1]]) {
        const int j = c[0], kp = c[1];
        if (in_track.count(j) || !image(j).registered || image(j).point3d[kp] >= 0) continue;
        Vec2 uv;
        if (!camera(j).project(rec_.points.at(pid).X, &uv) ||
            (uv - db_.images[j].keypoints[kp]).squaredNorm() > thr2)
          continue;
        add_observation(pid, j, kp);
        in_track.insert(j);
        queue.push_back({j, kp});
        ++added;
      }
    }
  }
  return added;
}

int Mapper::merge_points(const std::vector<int>& point_ids) {
  int merged = 0;
  const double thr2 = opts_.max_reproj_error_px * opts_.max_reproj_error_px;
  for (int pid : point_ids) {
    bool again = true;
    while (again) {
      again = false;
      auto it = rec_.points.find(pid);
      if (it == rec_.points.end()) break;
      // Other points reached by a verified match of one of this point's keypoints.
      std::set<int> others;
      for (const auto& el : it->second.track)
        for (const auto& c : corr_[image_index(el.image_id)][el.keypoint]) {
          const int q = image(c[0]).point3d[c[1]];
          if (q >= 0 && q != pid) others.insert(q);
        }
      for (int qid : others) {
        const Point3D& a = rec_.points.at(pid);
        auto jt = rec_.points.find(qid);
        if (jt == rec_.points.end()) continue;
        const Point3D& b = jt->second;
        std::unordered_set<int> imgs;
        for (const auto& el : a.track) imgs.insert(el.image_id);
        bool conflict = false;
        for (const auto& el : b.track) conflict |= imgs.count(el.image_id) > 0;
        if (conflict) continue;
        const double na = static_cast<double>(a.track.size()), nb = static_cast<double>(b.track.size());
        const Vec3 X = (na * a.X + nb * b.X) / (na + nb);
        bool ok = true;
        for (const auto* tr : {&a.track, &b.track})
          for (const auto& el : *tr) {
            if (!ok) break;
            const int idx = image_index(el.image_id);
            Vec2 uv;
            ok = camera(idx).project(X, &uv) &&
                 (uv - db_.images[idx].keypoints[el.keypoint]).squaredNorm() <= thr2;
          }
        if (!ok) continue;
        const std::vector<TrackElement> moved = b.track;
        rec_.delete_point(qid);
        rec_.points.at(pid).X = X;
        for (const auto& el : moved) add_observation(pid, image_index(el.image_id), el.keypoint);
        for (int& tp : track_point_)
          if (tp == qid) tp = pid;
        ++merged;
        again = true;
        break;
      }
    }
  }
  return merged;
}

void Mapper::complete_and_merge(const std::vector<int>& point_ids) {
  if (opts_.complete_tracks) st_.num_completed_obs += complete_points(point_ids);
  if (opts_.merge_tracks) st_.num_merged_points += merge_points(point_ids);
}

void Mapper::finalize_colors() {
  for (auto& [pid, p] : rec_.points) {
    double c[3] = {0, 0, 0};
    for (const auto& el : p.track) {
      const auto& col = db_.images[image_index(el.image_id)].colors;
      if (static_cast<size_t>(el.keypoint) >= col.size()) continue;
      for (int k = 0; k < 3; ++k) c[k] += col[el.keypoint][k];
    }
    for (int k = 0; k < 3; ++k)
      p.color[k] = static_cast<unsigned char>(std::lround(c[k] / std::max<size_t>(1, p.track.size())));
  }
}

double Mapper::search_focal(const std::vector<Intrinsics>& Ks) {
  // Best-matched pairs between images whose focal length is unknown.
  std::vector<int> order;
  for (size_t p = 0; p < db_.pairs.size(); ++p) {
    const auto& fm = db_.pairs[p];
    if (db_.images[fm.i].focal_prior <= 0 && db_.images[fm.j].focal_prior <= 0)
      order.push_back(static_cast<int>(p));
  }
  if (order.empty()) return 0.0;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return db_.pairs[a].matches.size() > db_.pairs[b].matches.size();
  });
  order.resize(std::min<size_t>(order.size(), static_cast<size_t>(opts_.focal_search_pairs)));
  const int steps = std::max(2, opts_.focal_search_steps);
  std::vector<int> score(steps, 0);
  std::vector<double> factors(steps);
  for (int k = 0; k < steps; ++k) {
    const double a = std::log(opts_.focal_search_min_factor), b = std::log(opts_.focal_search_max_factor);
    factors[k] = std::exp(a + (b - a) * k / (steps - 1));
  }
#pragma omp parallel for schedule(dynamic) num_threads(std::max(1, opts_.num_threads))
  for (int k = 0; k < steps; ++k) {
    int total = 0;
    for (int p : order) {
      const auto& fm = db_.pairs[p];
      Intrinsics Ki = Ks[fm.i], Kj = Ks[fm.j];
      Ki.f = factors[k] * std::max(db_.images[fm.i].width, db_.images[fm.i].height);
      Kj.f = factors[k] * std::max(db_.images[fm.j].width, db_.images[fm.j].height);
      std::vector<Vec2> n1, n2;
      for (const auto& m : fm.matches) {
        n1.push_back(Ki.unproject(db_.images[fm.i].keypoints[m[0]]));
        n2.push_back(Kj.unproject(db_.images[fm.j].keypoints[m[1]]));
      }
      RansacOptions ro;
      ro.threshold = opts_.verify_max_error_px / (0.5 * (Ki.f + Kj.f));
      ro.max_iterations = 2000;
      ro.seed = opts_.seed + 7 * static_cast<uint64_t>(p);
      RansacReport rep;
      if (estimate_essential_ransac(n1, n2, ro, &rep)) total += rep.num_inliers;
    }
    score[k] = total;
  }
  const int best = static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
  log("focal search: best factor %.3f (%d inliers on %zu pairs)\n", factors[best], score[best],
      order.size());
  return factors[best];
}

void Mapper::final_refinement(int iterations) {
  for (int r = 0; r < opts_.final_refinements; ++r) {
    const size_t before = rec_.num_observations();
    global_ba(iterations);
    const size_t after = rec_.num_observations();
    const double change = before ? std::abs(static_cast<double>(after) - before) / before : 1.0;
    if (opts_.final_change_ratio > 0 && r >= 1 && change < opts_.final_change_ratio) break;
  }
}

// Gauge: hold the first image with an initial pose; fix the scale on the image
// farthest from it (by the initial poses).
bool Mapper::choose_gauge(const std::map<std::string, SE3>& init_poses) {
  const int n = static_cast<int>(db_.images.size());
  std::vector<int> reg;
  std::vector<Vec3> c;
  for (int idx = 0; idx < n; ++idx) {
    auto it = init_poses.find(db_.images[idx].name);
    if (it == init_poses.end()) continue;
    reg.push_back(idx);
    c.push_back(it->second.center());
  }
  if (reg.size() < 2) return false;
  init_i_ = reg.front();
  init_j_ = reg[1];
  double far = -1.0;
  for (size_t k = 1; k < reg.size(); ++k) {
    const double d = (c[k] - c[0]).norm();
    if (d > far) {
      far = d;
      init_j_ = reg[k];
    }
  }
  st_.init_i = init_i_;
  st_.init_j = init_j_;
  return true;
}

bool Mapper::from_poses(const std::map<std::string, SE3>& init_poses) {
  const auto t_init = Clock::now();
  const double nested0 = st_.seconds_global_ba + st_.seconds_filter + st_.seconds_triangulate;
  const int n = static_cast<int>(db_.images.size());
  std::vector<int> reg;
  for (int idx = 0; idx < n; ++idx) {
    auto it = init_poses.find(db_.images[idx].name);
    if (it == init_poses.end()) continue;
    image(idx).pose = it->second;
    image(idx).registered = true;
    reg.push_back(idx);
  }
  if (!choose_gauge(init_poses)) return false;
  st_.seconds_init += seconds_since(t_init) -
                      (st_.seconds_global_ba + st_.seconds_filter + st_.seconds_triangulate - nested0);
  // Shrinking outlier threshold: the initial poses are a few degrees off, so the
  // first triangulation needs a wide gate.
  const double final_thr = opts_.max_reproj_error_px;
  const int rounds = std::max(1, opts_.hybrid_rounds);
  for (int r = 0; r < rounds; ++r) {
    const double mult = rounds == 1 ? 1.0 : std::pow(16.0, static_cast<double>(rounds - 1 - r) / (rounds - 1));
    opts_.max_reproj_error_px = mult * final_thr;
    for (int idx : reg) triangulate_image(idx);
    global_ba(r + 1 < rounds ? opts_.hybrid_round_iterations : opts_.global_ba_iterations);
    log("from poses: threshold %.1f px, %zu points\n", opts_.max_reproj_error_px, rec_.points.size());
  }
  opts_.max_reproj_error_px = final_thr;
  // Images that ended up with too little support are unregistered and handed
  // to PnP registration like any image without an initial pose.
  int dropped = 0;
  for (int idx : reg) {
    int obs = 0;
    for (int pid : image(idx).point3d) obs += pid >= 0;
    if (obs >= opts_.pnp_min_inliers || idx == init_i_ || idx == init_j_) continue;
    for (size_t kp = 0; kp < image(idx).point3d.size(); ++kp)
      if (image(idx).point3d[kp] >= 0) rec_.delete_observation(image_id(idx), static_cast<int>(kp));
    image(idx).registered = false;
    ++dropped;
  }
  for (int& tp : track_point_)
    if (tp >= 0 && !rec_.points.count(tp)) tp = -1;
  if (dropped > 0) log("from poses: %d images dropped for re-registration\n", dropped);
  last_global_size_ = rec_.num_registered();
  return true;
}

bool Mapper::warm_start(const Reconstruction& prev, const std::map<std::string, SE3>& init_poses) {
  const auto t_init = Clock::now();
  const double nested0 = st_.seconds_global_ba + st_.seconds_filter + st_.seconds_triangulate;
  if (!choose_gauge(init_poses)) return false;
  st_.warm_start = 1;
  const int n = static_cast<int>(db_.images.size());
  std::unordered_map<std::string, int> idx_of;
  for (int idx = 0; idx < n; ++idx) idx_of[db_.images[idx].name] = idx;
  // previous image id -> database index (-1: not in this database)
  std::unordered_map<int, int> prev_idx;
  for (const auto& [id, im] : prev.images) {
    auto it = idx_of.find(im.name);
    prev_idx[id] = it == idx_of.end() ? -1 : it->second;
  }
  // Images that keep their pose: registered before with enough support, and the gauge images.
  for (const auto& [id, im] : prev.images) {
    const int idx = prev_idx[id];
    if (idx < 0 || !im.registered) continue;
    int obs = 0;
    for (int pid : im.point3d) obs += pid >= 0 && prev.points.count(pid);
    if (obs < opts_.pnp_min_inliers && idx != init_i_ && idx != init_j_) continue;
    image(idx).pose = im.pose;
    image(idx).registered = true;
    ++st_.num_warm_images;
  }
  for (int g : {init_i_, init_j_}) {
    if (image(g).registered) continue;
    image(g).pose = init_poses.at(db_.images[g].name);
    image(g).registered = true;
  }
  // Re-attach the previous points to the new tracks: each point goes to the track
  // holding most of its (still registered) observations; the others are dropped
  // (track completion below adds back those that agree).
  for (const auto& [pid, p] : prev.points) {
    std::map<int, std::vector<std::array<int, 2>>> by_track;
    for (const auto& el : p.track) {
      auto it = prev_idx.find(el.image_id);
      if (it == prev_idx.end() || it->second < 0) continue;
      const int idx = it->second;
      if (!image(idx).registered || el.keypoint < 0 ||
          el.keypoint >= static_cast<int>(kp_track_[idx].size()))
        continue;
      const int t = kp_track_[idx][el.keypoint];
      if (t >= 0) by_track[t].push_back({idx, el.keypoint});
    }
    int best = -1;
    size_t best_n = 1;
    for (const auto& [t, els] : by_track)
      if (els.size() > best_n && track_point_[t] < 0) best = t, best_n = els.size();
    if (best < 0) continue;
    Point3D q;
    q.X = p.X;
    bool free = true;
    for (const auto& el : by_track[best]) {
      free &= image(el[0]).point3d[el[1]] < 0;
      q.track.push_back({image_id(el[0]), el[1]});
    }
    if (!free) continue;
    track_point_[best] = rec_.add_point(q);
    ++st_.num_warm_points;
  }
  // Points of the previous model that no longer reproject are removed by the
  // filter in global_ba; new tracks among the kept images are triangulated now.
  std::vector<int> reg;
  for (int idx = 0; idx < n; ++idx)
    if (image(idx).registered) reg.push_back(idx);
  for (int idx : reg) triangulate_image(idx);
  if (opts_.complete_tracks || opts_.merge_tracks) {
    std::vector<int> all;
    for (const auto& [pid, p] : rec_.points) all.push_back(pid);
    complete_and_merge(all);
  }
  st_.seconds_init += seconds_since(t_init) -
                      (st_.seconds_global_ba + st_.seconds_filter + st_.seconds_triangulate - nested0);
  global_ba(opts_.warm_ba_iterations);
  log("warm start: %d images kept, %d points carried over, %zu points after global BA\n",
      st_.num_warm_images, st_.num_warm_points, rec_.points.size());
  last_global_size_ = rec_.num_registered();
  return true;
}

Reconstruction Mapper::run(IncrementalStats* stats, const std::map<std::string, SE3>& init_poses,
                           const MapExtras& extras) {
  const auto t0 = Clock::now();
  const int n = static_cast<int>(db_.images.size());
  st_.num_images = n;
  std::vector<Intrinsics> Ks(n);
  for (int i = 0; i < n; ++i) {
    const FeatureImage& fi = db_.images[i];
    const int cid = fi.camera_group + 1;
    if (!rec_.cameras.count(cid)) {
      CameraModel cm;
      cm.id = cid;
      cm.model = opts_.refine_intrinsics ? "RADIAL" : "SIMPLE_PINHOLE";
      cm.width = fi.width;
      cm.height = fi.height;
      cm.K.f = fi.focal_prior > 0 ? fi.focal_prior
                                  : opts_.default_focal_factor * std::max(fi.width, fi.height);
      cm.K.cx = fi.cx;
      cm.K.cy = fi.cy;
      rec_.cameras[cid] = cm;
    }
    Image im;
    im.id = image_id(i);
    im.name = fi.name;
    im.camera_id = cid;
    im.keypoints = fi.keypoints;
    im.point3d.assign(fi.keypoints.size(), -1);
    rec_.images[im.id] = std::move(im);
    Ks[i] = rec_.cameras.at(cid).K;
  }
  tried_and_failed_.assign(n, 0);

  bool unknown_focal = false;
  for (const auto& fi : db_.images) unknown_focal |= fi.focal_prior <= 0;
  if (unknown_focal && opts_.focal_search) {
    const auto tf = Clock::now();
    const double factor = search_focal(Ks);
    st_.seconds_focal_search = seconds_since(tf);
    if (factor > 0) {
      st_.focal_search_factor = factor;
      for (int i = 0; i < n; ++i) {
        const FeatureImage& fi = db_.images[i];
        if (fi.focal_prior > 0) continue;
        CameraModel& cm = rec_.cameras.at(fi.camera_group + 1);
        cm.K.f = factor * std::max(fi.width, fi.height);
        Ks[i] = cm.K;
      }
    }
  }

  const auto tv = Clock::now();
  pairs_ = verify_pairs(db_, Ks, opts_, extras.verified_cache, &st_.num_pairs_cached);
  st_.seconds_verify = seconds_since(tv);
  if (extras.verified_out) {
    std::map<std::pair<int, int>, const VerifiedPair*> kept;
    for (const auto& vp : pairs_) kept[{vp.i, vp.j}] = &vp;
    extras.verified_out->clear();
    for (const auto& fm : db_.pairs) {
      auto it = kept.find({fm.i, fm.j});
      if (it != kept.end()) {
        extras.verified_out->push_back(*it->second);
      } else {
        VerifiedPair vp;
        vp.i = fm.i;
        vp.j = fm.j;
        extras.verified_out->push_back(vp);
      }
    }
  }
  st_.num_pairs_input = static_cast<int>(db_.pairs.size());
  st_.num_pairs_verified = static_cast<int>(pairs_.size());
  log("verified %zu / %zu pairs in %.1fs\n", pairs_.size(), db_.pairs.size(), st_.seconds_verify);

  const auto tt = Clock::now();
  int num_tracks = 0;
  kp_track_ = build_tracks(db_, pairs_, &num_tracks);
  st_.num_tracks = num_tracks;
  tracks_.assign(num_tracks, {});
  for (int i = 0; i < n; ++i)
    for (size_t kp = 0; kp < kp_track_[i].size(); ++kp)
      if (kp_track_[i][kp] >= 0) tracks_[kp_track_[i][kp]].push_back({i, static_cast<int>(kp)});
  track_point_.assign(num_tracks, -1);
  if (opts_.complete_tracks || opts_.merge_tracks) build_correspondences();
  st_.seconds_tracks = seconds_since(tt);
  log("%d tracks\n", num_tracks);

  const bool ok = extras.warm_model ? warm_start(*extras.warm_model, init_poses)
                  : init_poses.empty() ? initialize()
                                       : from_poses(init_poses);
  if (ok) {
    while (register_next_image()) {
    }
    final_refinement(extras.warm_model ? opts_.warm_ba_iterations : opts_.global_ba_iterations);
  } else {
    log("initialization failed\n");
  }
  // Drop images that never registered from the point->image tables.
  finalize_colors();
  rec_.update_point_errors();
  st_.num_registered = rec_.num_registered();
  st_.num_points = static_cast<int>(rec_.points.size());
  st_.mean_reproj_error = rec_.mean_reprojection_error();
  st_.mean_track_length = rec_.mean_track_length();
  st_.seconds_total = seconds_since(t0);
  if (stats) *stats = st_;
  return rec_;
}

}  // namespace

std::vector<VerifiedPair> verify_pairs(const FeatureDatabase& db,
                                       const std::vector<Intrinsics>& Ks,
                                       const IncrementalOptions& opts,
                                       const std::vector<VerifiedPair>* cache, int* num_cached) {
  std::vector<VerifiedPair> out(db.pairs.size());
  std::vector<char> ok(db.pairs.size(), 0), done(db.pairs.size(), 0);
  if (cache) {
    std::map<std::pair<int, int>, const VerifiedPair*> c;
    for (const auto& vp : *cache) c[{vp.i, vp.j}] = &vp;
    for (size_t p = 0; p < db.pairs.size(); ++p) {
      auto it = c.find({db.pairs[p].i, db.pairs[p].j});
      if (it == c.end()) continue;
      done[p] = 1;
      if (num_cached) ++*num_cached;
      if (static_cast<int>(it->second->inliers.size()) < opts.verify_min_inliers) continue;
      out[p] = *it->second;
      ok[p] = 1;
    }
  }
#pragma omp parallel for schedule(dynamic) num_threads(std::max(1, opts.num_threads))
  for (int p = 0; p < static_cast<int>(db.pairs.size()); ++p) {
    if (done[p]) continue;
    const FeatureMatches& fm = db.pairs[p];
    if (static_cast<int>(fm.matches.size()) < opts.verify_min_inliers) continue;
    std::vector<Vec2> n1, n2, x1, x2;
    for (const auto& m : fm.matches) {
      x1.push_back(db.images[fm.i].keypoints[m[0]]);
      x2.push_back(db.images[fm.j].keypoints[m[1]]);
      n1.push_back(Ks[fm.i].unproject(x1.back()));
      n2.push_back(Ks[fm.j].unproject(x2.back()));
    }
    RansacOptions ro;
    ro.threshold = opts.verify_max_error_px / (0.5 * (Ks[fm.i].f + Ks[fm.j].f));
    ro.seed = opts.seed + static_cast<uint64_t>(p);
    ro.msac = opts.ransac_msac;
    ro.lo = opts.ransac_lo;
    RansacReport rep;
    if (!estimate_essential_ransac(n1, n2, ro, &rep) || rep.num_inliers < opts.verify_min_inliers)
      continue;
    RansacOptions rh = ro;
    rh.threshold = opts.verify_max_error_px;
    rh.msac = rh.lo = false;  // homography is only used for the H/E inlier ratio
    RansacReport hrep;
    estimate_homography_ransac(x1, x2, rh, &hrep);
    VerifiedPair vp;
    vp.i = fm.i;
    vp.j = fm.j;
    vp.num_h_inliers = hrep.num_inliers;
    for (size_t k = 0; k < fm.matches.size(); ++k)
      if (rep.inlier_mask[k]) vp.inliers.push_back(fm.matches[k]);
    out[p] = std::move(vp);
    ok[p] = 1;
  }
  std::vector<VerifiedPair> kept;
  for (size_t p = 0; p < out.size(); ++p)
    if (ok[p]) kept.push_back(std::move(out[p]));
  return kept;
}

std::vector<std::vector<int>> build_tracks(const FeatureDatabase& db,
                                           const std::vector<VerifiedPair>& pairs,
                                           int* num_tracks) {
  const int n = static_cast<int>(db.images.size());
  std::vector<int> offset(n + 1, 0);
  for (int i = 0; i < n; ++i)
    offset[i + 1] = offset[i] + static_cast<int>(db.images[i].keypoints.size());
  auto image_of = [&](int node) {
    return static_cast<int>(std::upper_bound(offset.begin(), offset.end(), node) -
                            offset.begin()) - 1;
  };
  UnionFind uf(offset[n]);
  std::vector<char> used(offset[n], 0);
  // Images contained in each component (indexed by root), kept sorted.
  std::unordered_map<int, std::vector<int>> comp_images;
  auto images_of = [&](int root) -> std::vector<int>& {
    auto it = comp_images.find(root);
    if (it == comp_images.end()) it = comp_images.emplace(root, std::vector<int>{image_of(root)}).first;
    return it->second;
  };
  // Merge pairs with more inliers first: their matches are more reliable.
  std::vector<int> order(pairs.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return pairs[a].inliers.size() > pairs[b].inliers.size();
  });
  for (int pi : order) {
    const auto& vp = pairs[pi];
    for (const auto& m : vp.inliers) {
      const int a = offset[vp.i] + m[0], b = offset[vp.j] + m[1];
      const int ra = uf.find(a), rb = uf.find(b);
      if (ra == rb) continue;
      std::vector<int>& ia = images_of(ra);
      std::vector<int>& ib = images_of(rb);
      // Refuse merges that would put two keypoints of one image in a track.
      bool conflict = false;
      for (size_t x = 0, y = 0; x < ia.size() && y < ib.size();) {
        if (ia[x] == ib[y]) {
          conflict = true;
          break;
        }
        (ia[x] < ib[y]) ? ++x : ++y;
      }
      if (conflict) continue;
      std::vector<int> merged;
      std::merge(ia.begin(), ia.end(), ib.begin(), ib.end(), std::back_inserter(merged));
      uf.unite(ra, rb);
      const int root = uf.find(ra);
      comp_images.erase(ra);
      comp_images.erase(rb);
      comp_images[root] = std::move(merged);
      used[a] = used[b] = 1;
    }
  }
  std::unordered_map<int, std::vector<int>> groups;
  for (int node = 0; node < offset[n]; ++node)
    if (used[node]) groups[uf.find(node)].push_back(node);
  std::vector<std::vector<int>> kp_track(n);
  for (int i = 0; i < n; ++i) kp_track[i].assign(db.images[i].keypoints.size(), -1);
  std::vector<int> roots;
  for (const auto& [root, nodes] : groups) roots.push_back(root);
  std::sort(roots.begin(), roots.end());  // deterministic track ids
  int next = 0;
  for (int root : roots) {
    const auto& nodes = groups[root];
    if (nodes.size() < 2) continue;
    for (int node : nodes) kp_track[image_of(node)][node - offset[image_of(node)]] = next;
    ++next;
  }
  *num_tracks = next;
  return kp_track;
}

Reconstruction incremental_sfm(const FeatureDatabase& db, const IncrementalOptions& opts,
                               IncrementalStats* stats) {
  Mapper m(db, opts);
  return m.run(stats);
}

Reconstruction map_from_poses(const FeatureDatabase& db,
                              const std::map<std::string, SE3>& init_poses,
                              const IncrementalOptions& opts, const MapExtras& extras,
                              IncrementalStats* stats) {
  Mapper m(db, opts);
  return m.run(stats, init_poses, extras);
}

void write_verified_pairs(const std::vector<VerifiedPair>& pairs, const std::string& path) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
  f.write("SFMV", 4);
  u32(1);
  u32(static_cast<uint32_t>(pairs.size()));
  for (const auto& vp : pairs) {
    u32(vp.i);
    u32(vp.j);
    u32(vp.num_h_inliers);
    u32(static_cast<uint32_t>(vp.inliers.size()));
    for (const auto& m : vp.inliers) {
      const int32_t a[2] = {m[0], m[1]};
      f.write(reinterpret_cast<const char*>(a), 8);
    }
  }
}

std::vector<VerifiedPair> read_verified_pairs(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  auto u32 = [&]() {
    uint32_t v = 0;
    if (!f.read(reinterpret_cast<char*>(&v), 4)) throw std::runtime_error("truncated " + path);
    return v;
  };
  char magic[4];
  if (!f.read(magic, 4) || std::memcmp(magic, "SFMV", 4) != 0 || u32() != 1)
    throw std::runtime_error("not a verified-pairs file: " + path);
  std::vector<VerifiedPair> out(u32());
  for (auto& vp : out) {
    vp.i = static_cast<int>(u32());
    vp.j = static_cast<int>(u32());
    vp.num_h_inliers = static_cast<int>(u32());
    vp.inliers.resize(u32());
    for (auto& m : vp.inliers) {
      int32_t a[2];
      if (!f.read(reinterpret_cast<char*>(a), 8)) throw std::runtime_error("truncated " + path);
      m = {a[0], a[1]};
    }
  }
  return out;
}

Reconstruction refine_from_poses(const FeatureDatabase& db,
                                 const std::map<std::string, SE3>& init_poses,
                                 const IncrementalOptions& opts, IncrementalStats* stats) {
  Mapper m(db, opts);
  return m.run(stats, init_poses);
}

}  // namespace sfm
