// Command-line front door.
//
//   sfm reconstruct <image_dir> -o <model_dir> [--calibration DIR] [--max-size N]
//                   [--num-features N] [--focal-px F] [--refine-intrinsics]
//                   [--no-focal-search] [--threads N] [--quiet]
//       Runs the Python SIFT front-end (python -m sfm_py.frontend), then the
//       C++ incremental mapper; writes a COLMAP text model + stats.json.
//   sfm map <features.bin> -o <model_dir> [--refine-intrinsics] [--threads N] [--quiet]
//       Mapper only, on an existing feature file.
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

int usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  sfm reconstruct <image_dir> -o <model_dir> [--calibration DIR] [--max-size N]\n"
               "                  [--num-features N] [--focal-px F] [--refine-intrinsics]\n"
               "                  [--no-focal-search] [--threads N] [--quiet]\n"
               "  sfm map <features.bin> -o <model_dir> [--refine-intrinsics] [--threads N] "
               "[--quiet]\n");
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
    << "  \"num_tracks\": " << s.num_tracks << ",\n"
    << "  \"init_pair\": [" << s.init_i << ", " << s.init_j << "],\n"
    << "  \"num_local_ba\": " << s.num_local_ba << ",\n"
    << "  \"num_global_ba\": " << s.num_global_ba << ",\n"
    << "  \"focal_search_factor\": " << s.focal_search_factor << ",\n"
    << "  \"seconds_verify\": " << s.seconds_verify << ",\n"
    << "  \"seconds_mapper\": " << s.seconds_total << ",\n"
    << "  \"seconds_frontend\": " << frontend_seconds << "\n"
    << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return usage();
  const std::string cmd = argv[1];
  const std::string input = argv[2];
  std::string out_dir, calibration, focal_px;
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
    else return usage();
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
  const Reconstruction rec = incremental_sfm(db, opts, &stats);
  write_colmap_text(rec, out_dir);
  write_stats(stats, (fs::path(out_dir) / "stats.json").string(), frontend_seconds);
  std::printf("registered %d / %d images, %d points, mean reprojection error %.3f px\n",
              stats.num_registered, stats.num_images, stats.num_points, stats.mean_reproj_error);
  return stats.num_registered >= 2 ? 0 : 3;
}
