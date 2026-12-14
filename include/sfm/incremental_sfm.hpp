// Incremental structure from motion:
//   geometric verification -> tracks -> initial pair -> repeated
//   (PnP registration, triangulation, local BA, filtering) -> global BA.
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "sfm/features_io.hpp"
#include "sfm/reconstruction.hpp"

namespace sfm {

struct IncrementalOptions {
  // Geometric verification.
  double verify_max_error_px = 4.0;     // essential-matrix RANSAC threshold
  int verify_min_inliers = 15;       // COLMAP's two-view default
  // Initialization.
  int init_min_inliers = 100;
  double init_min_angle_deg = 4.0;      // median triangulation angle
  double init_max_h_ratio = 0.8;        // homography inliers / essential inliers
  // Registration.
  double pnp_max_error_px = 8.0;
  int pnp_min_inliers = 20;
  double pnp_min_inlier_ratio = 0.2;
  int max_candidates_per_round = 10;
  // Triangulation and filtering.
  double tri_min_angle_deg = 1.5;
  double max_reproj_error_px = 4.0;
  // Bundle adjustment.
  double ba_huber_px = 2.0;
  int local_ba_images = 8;
  int local_ba_iterations = 25;
  double global_ba_growth = 1.15;       // run global BA when the model grew by this factor
  int global_ba_iterations = 50;
  bool refine_intrinsics = false;       // refine f and k1 (and k2 if refine_k2) in global BA
  bool refine_k2 = false;
  int refine_intrinsics_min_images = 5; // ...once this many images are registered
  // Unknown focal (focal_prior <= 0): search f = factor * max(w, h) over a log grid
  // for the value that maximizes 5-point inliers on the best-matched pairs.
  bool focal_search = true;
  double focal_search_min_factor = 0.3;
  double focal_search_max_factor = 3.0;
  int focal_search_steps = 31;
  int focal_search_pairs = 8;
  // Default focal (pixels) relative to max(width, height) when unknown.
  double default_focal_factor = 1.2;
  // --- Accuracy options (all off by default = the original pipeline) ---
  bool ransac_msac = false;             // MSAC scoring in two-view RANSAC
  bool ransac_lo = false;               // LO-RANSAC in two-view RANSAC
  bool ba_cauchy = false;               // Cauchy instead of Huber loss (scale ba_huber_px)
  // Track completion: add observations of a 3D point in registered images
  // where a verified match of one of its keypoints reprojects within
  // max_reproj_error_px. Track merging: merge two 3D points linked by a
  // verified match if the merged point reprojects within that threshold in
  // every observation. Both run after local BA and after global BA.
  bool complete_tracks = false;
  bool merge_tracks = false;
  // Final refinement: up to this many rounds of global BA + filtering (+
  // completion/merging), stopping early once the number of observations
  // changes by less than final_change_ratio (0: never stop early).
  int final_refinements = 2;
  double final_change_ratio = 0.0;
  // refine_from_poses: number of global BA rounds while the outlier threshold
  // shrinks geometrically from 16x to 1x max_reproj_error_px, and the BA
  // iterations of every round but the last (which uses global_ba_iterations).
  int hybrid_rounds = 5;
  int hybrid_round_iterations = 50;
  // Warm start (map_from_poses with a previous model): BA iterations of the global
  // BA after re-attaching the previous state and of the final refinement.
  int warm_ba_iterations = 15;
  int num_threads = 4;
  bool verbose = true;
  uint64_t seed = 0;
};

struct VerifiedPair {
  int i = 0, j = 0;                     // image indices (feature database order)
  std::vector<std::array<int, 2>> inliers;
  int num_h_inliers = 0;
};

struct IncrementalStats {
  int num_pairs_input = 0;
  int num_pairs_verified = 0;
  int num_pairs_cached = 0;             // verification results reused from a cache
  int warm_start = 0;                   // 1: started from a previous model (map_warm)
  int num_warm_images = 0;              // images kept at their previous pose
  int num_warm_points = 0;              // points carried over from the previous model
  int num_tracks = 0;
  int init_i = -1, init_j = -1;
  int num_registered = 0;
  int num_images = 0;
  int num_points = 0;
  double mean_reproj_error = 0.0;
  double mean_track_length = 0.0;
  int num_local_ba = 0;
  int num_global_ba = 0;
  int num_completed_obs = 0;            // observations added by track completion
  int num_merged_points = 0;
  double focal_search_factor = 0.0;      // 0: no search was needed
  double seconds_focal_search = 0.0;
  double seconds_verify = 0.0;
  double seconds_tracks = 0.0;
  double seconds_init = 0.0;            // initial pair search, excluding its global BA
  double seconds_register = 0.0;        // PnP RANSAC + pose refinement
  double seconds_triangulate = 0.0;     // incl. re-triangulation after global BA
  double seconds_local_ba = 0.0;        // solver only
  double seconds_global_ba = 0.0;       // solver only
  double seconds_filter = 0.0;
  double seconds_total = 0.0;
};

// Run the whole pipeline. Image ids in the returned reconstruction are
// database index + 1; camera ids follow FeatureImage::camera_group + 1.
Reconstruction incremental_sfm(const FeatureDatabase& db, const IncrementalOptions& opts,
                               IncrementalStats* stats = nullptr);

// Global variant from given poses (image name -> world-to-camera pose, any
// scale), e.g. from a feed-forward model: triangulate every track and run
// global BA with an outlier threshold that shrinks from 16x to 1x
// max_reproj_error_px; images left with too little support, and images
// without a pose, go through PnP registration as in incremental_sfm.
Reconstruction refine_from_poses(const FeatureDatabase& db,
                                 const std::map<std::string, SE3>& init_poses,
                                 const IncrementalOptions& opts, IncrementalStats* stats = nullptr);

// Inputs/outputs of the closed-loop (pair selection) variants of the mapper.
struct MapExtras {
  // Verification results of an earlier run on the same feature file (pairs in
  // database order; an entry with no inliers records a pair that failed). A
  // database pair found here is not verified again.
  const std::vector<VerifiedPair>* verified_cache = nullptr;
  // Warm start: a previous model on the same images and keypoints. Its images
  // with at least pnp_min_inliers observations (and the two gauge images) keep
  // their pose, its points are re-attached to the new tracks; new tracks are
  // triangulated, the model is refined by global BA from that state, and the
  // other images (weakly supported, or without a previous pose) go through PnP
  // registration with local BA. Needs init_poses (for the gauge: same choice as
  // refine_from_poses).
  const Reconstruction* warm_model = nullptr;
  // Filled with one entry per database pair (failed pairs without inliers).
  std::vector<VerifiedPair>* verified_out = nullptr;
};

// refine_from_poses (warm_model == nullptr) or the warm start above.
Reconstruction map_from_poses(const FeatureDatabase& db,
                              const std::map<std::string, SE3>& init_poses,
                              const IncrementalOptions& opts, const MapExtras& extras,
                              IncrementalStats* stats = nullptr);

// Binary cache of verified pairs: "SFMV", uint32 version (=1), uint32 count,
// per pair uint32 i, j, num_h_inliers, n, int32 inliers[n][2].
void write_verified_pairs(const std::vector<VerifiedPair>& pairs, const std::string& path);
std::vector<VerifiedPair> read_verified_pairs(const std::string& path);

// Individual stages, exposed for testing.
std::vector<VerifiedPair> verify_pairs(const FeatureDatabase& db,
                                       const std::vector<Intrinsics>& intrinsics,
                                       const IncrementalOptions& opts,
                                       const std::vector<VerifiedPair>* cache = nullptr,
                                       int* num_cached = nullptr);

// Union-find tracks over verified matches, merging pairs with the most inliers
// first; a merge that would put two keypoints of one image into the same track
// is refused. Returns per image, per keypoint, a track id or -1.
std::vector<std::vector<int>> build_tracks(const FeatureDatabase& db,
                                           const std::vector<VerifiedPair>& pairs,
                                           int* num_tracks);

}  // namespace sfm
