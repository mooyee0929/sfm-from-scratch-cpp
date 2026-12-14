// Bundle adjustment: Levenberg-Marquardt with analytic Jacobians, the Schur
// complement on the point blocks (reduced camera system), and a Huber loss.
//
// Parameters per camera (9): [t (3), omega (3), f, k1, k2]. Rotations are
// updated on the manifold: R <- Exp(d_omega) R. Points are 3-vectors.
// Any subset of camera parameters, whole cameras or points can be held
// constant (used to fix the gauge).
//
// Cost (Ceres convention): 0.5 * sum_i rho(|r_i|^2), with rho = identity or
// Huber: rho(s) = s for s <= d^2, 2 d sqrt(s) - d^2 otherwise, or Cauchy:
// rho(s) = d^2 log(1 + s / d^2).
#pragma once

#include <array>
#include <string>
#include <vector>

#include "sfm/camera.hpp"
#include "sfm/lie.hpp"

namespace sfm {

struct Observation {
  int camera = 0;
  int point = 0;
  Vec2 uv = Vec2::Zero();
};

struct BAProblem {
  std::vector<SE3> poses;          // world -> camera
  std::vector<Intrinsics> intrinsics;  // one per camera
  std::vector<Vec3> points;
  std::vector<Observation> observations;

  // Constant-parameter masks; empty means "all free".
  // Camera order: [tx, ty, tz, wx, wy, wz, f, k1, k2].
  std::vector<std::array<bool, 9>> camera_constant;
  std::vector<char> point_constant;

  void hold_intrinsics_constant();      // fix f, k1, k2 of every camera
  void hold_camera_constant(int cam);   // fix all 9 parameters of a camera
  void ensure_masks();
};

enum class LinearSolver { kAuto, kDenseSchur, kSparseSchur };

struct BAOptions {
  int max_iterations = 50;           // counts successful and unsuccessful steps
  double function_tolerance = 1e-6;  // |dcost| / cost
  double gradient_tolerance = 1e-10;  // max |g_i|
  double parameter_tolerance = 1e-8;  // |dx| / (|x| + tol)
  double initial_lambda = 1e-4;
  double min_relative_decrease = 1e-3;
  double huber_delta = -1.0;          // pixels; <= 0: plain least squares
  bool cauchy = false;                // with huber_delta > 0: Cauchy loss of that scale instead
  LinearSolver linear_solver = LinearSolver::kAuto;
  int num_threads = 1;                // OpenMP threads if compiled with OpenMP
  bool verbose = false;
};

struct BAIteration {
  int iteration = 0;
  double cost = 0.0;
  double lambda = 0.0;
  bool success = false;
  double seconds = 0.0;
};

struct BASummary {
  double initial_cost = 0.0;
  double final_cost = 0.0;
  int iterations = 0;
  int successful_steps = 0;
  double total_seconds = 0.0;
  double linearize_seconds = 0.0;
  double schur_seconds = 0.0;
  double solve_seconds = 0.0;
  std::string termination;
  std::string linear_solver;
  int num_residuals = 0;
  std::vector<BAIteration> log;

  double initial_rms() const;  // pixels, from 0.5 * sum |r|^2 (exact for no loss)
  double final_rms() const;
};

// Solve the problem in place.
BASummary bundle_adjust(BAProblem* problem, const BAOptions& options);

// 0.5 * sum rho(|r|^2) at the current parameters.
// cauchy: rho(s) = d^2 log(1 + s / d^2) instead of Huber.
double ba_cost(const BAProblem& problem, double huber_delta = -1.0, bool cauchy = false);

// Maximum absolute and relative difference between the analytic Jacobians and
// central finite differences, over the first `max_observations` observations.
struct JacobianCheck {
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
  int num_checked = 0;
};
JacobianCheck check_jacobians(const BAProblem& problem, int max_observations = 1000,
                              double step = 1e-6);

}  // namespace sfm
