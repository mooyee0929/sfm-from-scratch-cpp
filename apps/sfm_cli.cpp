// Command-line front door.
//
//   sfm reconstruct <image_dir> -o <model_dir> [--calibration DIR] [--max-size N]
//                   [--num-features N] [--focal-px F] [--refine-intrinsics]
//                   [--no-focal-search] [--threads N] [--quiet]
//                   [--frontend-arg ARG]... [--opt NAME=VALUE]...
//       Runs the Python SIFT front-end (python -m sfm_py.frontend), then the
//       C++ incremental mapper; writes a COLMAP text model + stats.json.
//   sfm map <features.bin> -o <model_dir> [--init-poses DIR] [--refine-intrinsics] [--threads N]
//           [--quiet] [--opt NAME=VALUE]...
//       Mapper only, on an existing feature file. With --init-poses DIR (a COLMAP
//       text model), every image of DIR starts at its pose and the model is
//       refined globally instead of grown incrementally.
//       Closed-loop pair selection (scripts/igps): --verified-cache FILE reuses the
//       verification of the pairs listed in FILE, --save-verified FILE writes the
//       verification of every pair, --warm-start DIR (needs --init-poses) starts
//       from the model in DIR instead of from scratch (see MapExtras).
//
// --frontend-arg passes one argument through to the Python front-end (e.g.
// --frontend-arg --matcher --frontend-arg bf). --opt sets one field of
// IncrementalOptions by name (see set_option below), for ablations.
//
// The Python interpreter is taken from $SFM_PYTHON (default: python3).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "sfm/colmap_io.hpp"
#include "sfm/features_io.hpp"
#include "sfm/incremental_sfm.hpp"

#ifndef SFM_PYTHON_DIR
#define SFM_PYTHON_DIR ""
#endif

namespace fs = std::filesystem;
using namespace sfm;

namespace {

std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out += c;
  }
  return out + "'";
}

// Sets IncrementalOptions::<name> from a string. Returns false for unknown names.
bool set_option(IncrementalOptions* o, const std::string& name, const std::string& v) {
  struct Field {
    const char* name;
    double* d = nullptr;
    int* i = nullptr;
    bool* b = nullptr;
  };
  const Field fields[] = {
      {"verify_max_error_px", &o->verify_max_error_px},
      {"verify_min_inliers", nullptr, &o->verify_min_inliers},
      {"init_min_inliers", nullptr, &o->init_min_inliers},
      {"init_min_angle_deg", &o->init_min_angle_deg},
      {"pnp_max_error_px", &o->pnp_max_error_px},
      {"pnp_min_inliers", nullptr, &o->pnp_min_inliers},
      {"tri_min_angle_deg", &o->tri_min_angle_deg},
      {"max_reproj_error_px", &o->max_reproj_error_px},
      {"ba_huber_px", &o->ba_huber_px},
      {"local_ba_images", nullptr, &o->local_ba_images},
      {"local_ba_iterations", nullptr, &o->local_ba_iterations},
      {"global_ba_growth", &o->global_ba_growth},
      {"global_ba_iterations", nullptr, &o->global_ba_iterations},
      {"ransac_msac", nullptr, nullptr, &o->ransac_msac},
      {"ransac_lo", nullptr, nullptr, &o->ransac_lo},
      {"ba_cauchy", nullptr, nullptr, &o->ba_cauchy},
      {"complete_tracks", nullptr, nullptr, &o->complete_tracks},
      {"merge_tracks", nullptr, nullptr, &o->merge_tracks},
      {"final_refinements", nullptr, &o->final_refinements},
      {"final_change_ratio", &o->final_change_ratio},
      {"hybrid_rounds", nullptr, &o->hybrid_rounds},
      {"hybrid_round_iterations", nullptr, &o->hybrid_round_iterations},
      {"warm_ba_iterations", nullptr, &o->warm_ba_iterations},
  };
  if (name == "seed") {
    o->seed = std::stoull(v);
    return true;
  }
  for (const Field& f : fields) {
    if (name != f.name) continue;
    if (f.d) *f.d = std::stod(v);
    if (f.i) *f.i = std::stoi(v);
    if (f.b) *f.b = v == "1" || v == "true";
    return true;
  }
  return false;
}

int usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  sfm reconstruct <image_dir> -o <model_dir> [--calibration DIR] [--max-size N]\n"
               "                  [--num-features N] [--focal-px F] [--refine-intrinsics]\n"
               "                  [--no-focal-search] [--threads N] [--quiet]\n"
               "                  [--frontend-arg ARG]... [--opt NAME=VALUE]...\n"
               "  sfm map <features.bin> -o <model_dir> [--init-poses DIR] [--refine-intrinsics]\n"
               "          [--threads N] [--quiet] [--opt NAME=VALUE]...\n"
               "          [--warm-start DIR] [--verified-cache FILE] [--save-verified FILE]\n");
  return 1;
}

void write_stats(const IncrementalStats& s, const std::string& path, double frontend_seconds) {
  std::ofstream f(path);
  f << "{\n"
    << "  \"num_images\": " << s.num_images << ",\n"
    << "  \"num_registered\": " << s.num_registered << ",\n"
    << "  \"num_points\": " << s.num_points << ",\n"
    << "  \"mean_reproj_error_px\": " << s.mean_reproj_error << ",\n"
    << "  \"mean_track_length\": " << s.mean_track_length << ",\n"
    << "  \"num_pairs_input\": " << s.num_pairs_input << ",\n"
    << "  \"num_pairs_verified\": " << s.num_pairs_verified << ",\n"
    << "  \"num_pairs_cached\": " << s.num_pairs_cached << ",\n"
    << "  \"warm_start\": " << s.warm_start << ",\n"
    << "  \"num_warm_images\": " << s.num_warm_images << ",\n"
    << "  \"num_warm_points\": " << s.num_warm_points << ",\n"
    << "  \"num_tracks\": " << s.num_tracks << ",\n"
    << "  \"init_pair\": [" << s.init_i << ", " << s.init_j << "],\n"
    << "  \"num_local_ba\": " << s.num_local_ba << ",\n"
    << "  \"num_global_ba\": " << s.num_global_ba << ",\n"
    << "  \"num_completed_obs\": " << s.num_completed_obs << ",\n"
    << "  \"num_merged_points\": " << s.num_merged_points << ",\n"
    << "  \"focal_search_factor\": " << s.focal_search_factor << ",\n"
    << "  \"seconds_focal_search\": " << s.seconds_focal_search << ",\n"
    << "  \"seconds_verify\": " << s.seconds_verify << ",\n"
    << "  \"seconds_tracks\": " << s.seconds_tracks << ",\n"
    << "  \"seconds_init\": " << s.seconds_init << ",\n"
    << "  \"seconds_register\": " << s.seconds_register << ",\n"
    << "  \"seconds_triangulate\": " << s.seconds_triangulate << ",\n"
    << "  \"seconds_local_ba\": " << s.seconds_local_ba << ",\n"
    << "  \"seconds_global_ba\": " << s.seconds_global_ba << ",\n"
    << "  \"seconds_filter\": " << s.seconds_filter << ",\n"
    << "  \"seconds_mapper\": " << s.seconds_total << ",\n"
    << "  \"seconds_frontend\": " << frontend_seconds << "\n"
    << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return usage();
  const std::string cmd = argv[1];
  const std::string input = argv[2];
  std::string out_dir, calibration, focal_px, frontend_args, init_poses_dir;
  std::string warm_dir, verified_cache, save_verified;
  int max_size = 1600, num_features = 12000;
  IncrementalOptions opts;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "-o" || a == "--output") out_dir = next();
    else if (a == "--calibration") calibration = next();
    else if (a == "--focal-px") focal_px = next();
    else if (a == "--no-focal-search") opts.focal_search = false;
    else if (a == "--max-size") max_size = std::stoi(next());
    else if (a == "--num-features") num_features = std::stoi(next());
    else if (a == "--refine-intrinsics") opts.refine_intrinsics = true;
    else if (a == "--threads") opts.num_threads = std::stoi(next());
    else if (a == "--quiet") opts.verbose = false;
    else if (a == "--init-poses") init_poses_dir = next();
    else if (a == "--warm-start") warm_dir = next();
    else if (a == "--verified-cache") verified_cache = next();
    else if (a == "--save-verified") save_verified = next();
    else if (a == "--frontend-arg") frontend_args += " " + shell_quote(next());
    else if (a == "--opt") {
      const std::string kv = next();
      const size_t eq = kv.find('=');
      if (eq == std::string::npos || !set_option(&opts, kv.substr(0, eq), kv.substr(eq + 1))) {
        std::fprintf(stderr, "unknown option %s\n", kv.c_str());
        return 1;
      }
    } else return usage();
  }
  if (out_dir.empty()) return usage();
  fs::create_directories(out_dir);

  std::string features = input;
  double frontend_seconds = 0.0;
  if (cmd == "reconstruct") {
    features = (fs::path(out_dir) / "features.bin").string();
    const char* py = std::getenv("SFM_PYTHON");
    std::string command = std::string("PYTHONPATH=") + shell_quote(SFM_PYTHON_DIR) +
                          "${PYTHONPATH:+:$PYTHONPATH} " + (py ? py : "python3") +
                          " -m sfm_py.frontend " + shell_quote(input) + " -o " +
                          shell_quote(features) + " --max-size " + std::to_string(max_size) +
                          " --num-features " + std::to_string(num_features) + " --threads " +
                          std::to_string(opts.num_threads);
    if (!calibration.empty()) command += " --calibration " + shell_quote(calibration);
    if (!focal_px.empty()) command += " --focal-px " + shell_quote(focal_px);
    command += frontend_args;
    const auto t0 = std::chrono::steady_clock::now();
    if (std::system(command.c_str()) != 0) {
      std::fprintf(stderr, "feature front-end failed: %s\n", command.c_str());
      return 2;
    }
    frontend_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  } else if (cmd != "map") {
    return usage();
  }

  const FeatureDatabase db = read_features(features);
  IncrementalStats stats;
  Reconstruction rec;
  const bool extras_used = !warm_dir.empty() || !verified_cache.empty() || !save_verified.empty();
  if (extras_used && init_poses_dir.empty()) {
    std::fprintf(stderr, "--warm-start, --verified-cache and --save-verified need --init-poses\n");
    return 1;
  }
  if (init_poses_dir.empty()) {
    rec = incremental_sfm(db, opts, &stats);
  } else {
    std::map<std::string, SE3> poses;
    for (const auto& [id, im] : read_colmap_text(init_poses_dir).images) poses[im.name] = im.pose;
    if (!extras_used) {
      rec = refine_from_poses(db, poses, opts, &stats);
    } else {
      MapExtras ex;
      std::vector<VerifiedPair> cache, out;
      Reconstruction warm;
      if (!verified_cache.empty()) {
        cache = read_verified_pairs(verified_cache);
        ex.verified_cache = &cache;
      }
      if (!warm_dir.empty()) {
        warm = read_colmap_text(warm_dir);
        ex.warm_model = &warm;
      }
      if (!save_verified.empty()) ex.verified_out = &out;
      rec = map_from_poses(db, poses, opts, ex, &stats);
      if (!save_verified.empty()) write_verified_pairs(out, save_verified);
    }
  }
  write_colmap_text(rec, out_dir);
  write_stats(stats, (fs::path(out_dir) / "stats.json").string(), frontend_seconds);
  std::printf("registered %d / %d images, %d points, mean reprojection error %.3f px\n",
              stats.num_registered, stats.num_images, stats.num_points, stats.mean_reproj_error);
  return stats.num_registered >= 2 ? 0 : 3;
}
