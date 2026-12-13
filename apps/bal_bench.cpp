// Run the bundle adjuster on a BAL problem and print a JSON summary.
//
//   bal_bench <problem.txt> [--solver auto|dense|sparse] [--huber DELTA]
//             [--max-iters N] [--threads N] [--out result.json] [--verbose]
//             [--export-colmap DIR]   (write the initial problem as a COLMAP model and exit)
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "sfm/bal.hpp"
#include "sfm/bundle_adjustment.hpp"
#include "sfm/colmap_io.hpp"

using namespace sfm;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s problem.txt [options]\n", argv[0]);
    return 1;
  }
  std::string path = argv[1], out_path, solver = "auto", export_dir;
  BAOptions opt;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--solver") solver = next();
    else if (a == "--huber") opt.huber_delta = std::stod(next());
    else if (a == "--max-iters") opt.max_iterations = std::stoi(next());
    else if (a == "--threads") opt.num_threads = std::stoi(next());
    else if (a == "--out") out_path = next();
    else if (a == "--verbose") opt.verbose = true;
    else if (a == "--export-colmap") export_dir = next();
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 1;
    }
  }
  if (solver == "dense") opt.linear_solver = LinearSolver::kDenseSchur;
  else if (solver == "sparse") opt.linear_solver = LinearSolver::kSparseSchur;

  BAProblem p = load_bal(path);
  if (!export_dir.empty()) {
    Reconstruction rec = bal_to_reconstruction(p);
    write_colmap_text(rec, export_dir);
    std::printf("{\"exported\": \"%s\", \"initial_cost\": %.10e}\n", export_dir.c_str(), ba_cost(p));
    return 0;
  }
  const JacobianCheck jc = check_jacobians(p, 2000, 1e-6);
  const BASummary s = bundle_adjust(&p, opt);

  char buf[2048];
  std::snprintf(buf, sizeof(buf),
                "{\"problem\": \"%s\", \"num_cameras\": %zu, \"num_points\": %zu, "
                "\"num_observations\": %zu, \"solver\": \"%s\", \"huber_delta\": %g, "
                "\"threads\": %d, \"initial_cost\": %.10e, \"final_cost\": %.10e, "
                "\"initial_rms_px\": %.6f, \"final_rms_px\": %.6f, \"iterations\": %d, "
                "\"successful_steps\": %d, \"termination\": \"%s\", \"total_seconds\": %.4f, "
                "\"linearize_seconds\": %.4f, \"schur_seconds\": %.4f, \"solve_seconds\": %.4f, "
                "\"jacobian_check\": {\"num_checked\": %d, \"max_abs_error\": %.3e, "
                "\"max_rel_error\": %.3e}}",
                path.substr(path.find_last_of('/') + 1).c_str(), p.poses.size(), p.points.size(),
                p.observations.size(), s.linear_solver.c_str(), opt.huber_delta, opt.num_threads,
                s.initial_cost, s.final_cost, s.initial_rms(), s.final_rms(), s.iterations,
                s.successful_steps, s.termination.c_str(), s.total_seconds, s.linearize_seconds,
                s.schur_seconds, s.solve_seconds, jc.num_checked, jc.max_abs_error,
                jc.max_rel_error);
  std::cout << buf << std::endl;
  if (!out_path.empty()) std::ofstream(out_path) << buf << "\n";
  return 0;
}
