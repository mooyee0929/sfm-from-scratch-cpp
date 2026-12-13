#include <catch2/catch_test_macros.hpp>
#include <random>

#include "sfm/bundle_adjustment.hpp"
#include "sfm/synthetic.hpp"

using namespace sfm;

namespace {

struct Perturbed {
  BAProblem problem;
  SyntheticScene truth;
};

// Ground-truth scene with noisy observations, then perturb cameras and points.
Perturbed make_problem(double pixel_noise, double outliers, double pose_noise, double point_noise,
                       uint64_t seed = 11, int cams = 10, int pts = 400) {
  SyntheticOptions o;
  o.num_cameras = cams;
  o.num_points = pts;
  o.pixel_noise = pixel_noise;
  o.outlier_ratio = outliers;
  o.seed = seed;
  Perturbed out;
  out.truth = make_synthetic_scene(o);
  std::mt19937_64 rng(seed + 1);
  std::normal_distribution<double> N(0, 1);
  BAProblem& p = out.problem;
  for (const auto& c : out.truth.cameras) {
    SE3 T = c.pose;
    T.R = so3_exp(pose_noise * Vec3(N(rng), N(rng), N(rng))) * T.R;
    T.t += pose_noise * Vec3(N(rng), N(rng), N(rng));
    p.poses.push_back(T);
    p.intrinsics.push_back(c.K);
  }
  for (const auto& X : out.truth.points)
    p.points.push_back(X + point_noise * Vec3(N(rng), N(rng), N(rng)));
  p.observations = out.truth.observations;
  return out;
}

double mean_point_error(const BAProblem& p, const SyntheticScene& s) {
  double e = 0;
  for (size_t i = 0; i < p.points.size(); ++i) e += (p.points[i] - s.points[i]).norm();
  return e / p.points.size();
}

}  // namespace

TEST_CASE("BA converges to the noise floor from a perturbed start", "[ba]") {
  Perturbed d = make_problem(0.5, 0.0, 0.01, 0.05);
  // Fix the gauge with the true first camera and one coordinate of the second.
  d.problem.poses[0] = d.truth.cameras[0].pose;
  d.problem.poses[1].t = d.truth.cameras[1].pose.t;
  d.problem.hold_intrinsics_constant();
  d.problem.hold_camera_constant(0);
  d.problem.camera_constant[1][0] = true;
  BAOptions opt;
  const BASummary s = bundle_adjust(&d.problem, opt);
  INFO("termination " << s.termination << " iters " << s.iterations);
  CHECK(s.final_cost < s.initial_cost);
  // With sigma = 0.5 px, the per-observation RMS of a 2D residual is ~0.5*sqrt(2)
  // minus the degrees of freedom absorbed by the model.
  CHECK(s.final_rms() < 0.5 * std::sqrt(2.0) * 1.05);
  CHECK(s.final_rms() > 0.5 * std::sqrt(2.0) * 0.8);
  CHECK(mean_point_error(d.problem, d.truth) < 0.01);
  CHECK(s.termination != "lambda too large");
}

TEST_CASE("dense and sparse Schur solvers agree", "[ba]") {
  Perturbed a = make_problem(0.5, 0.0, 0.01, 0.05, 21);
  Perturbed b = a;
  BAOptions oa, ob;
  oa.linear_solver = LinearSolver::kDenseSchur;
  ob.linear_solver = LinearSolver::kSparseSchur;
  a.problem.hold_camera_constant(0);
  b.problem.hold_camera_constant(0);
  const BASummary sa = bundle_adjust(&a.problem, oa);
  const BASummary sb = bundle_adjust(&b.problem, ob);
  CHECK(sa.linear_solver == "dense_schur");
  CHECK(sb.linear_solver == "sparse_schur");
  CHECK(std::abs(sa.final_cost - sb.final_cost) < 1e-6 * sa.final_cost);
  CHECK(sa.iterations == sb.iterations);
}

TEST_CASE("Schur-complement step equals the full normal-equation step", "[ba]") {
  // One LM iteration from the same start must give the same cost whether the
  // problem is solved dense or sparse; separately verify against a dense full
  // (cameras + points) solve on a tiny problem.
  Perturbed d = make_problem(0.0, 0.0, 0.005, 0.02, 31, 4, 30);
  d.problem.hold_camera_constant(0);
  d.problem.hold_intrinsics_constant();
  BAProblem& p = d.problem;
  p.ensure_masks();
  const int nc = static_cast<int>(p.poses.size()), np = static_cast<int>(p.points.size());
  const int n = 9 * nc + 3 * np;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
  Eigen::VectorXd g = Eigen::VectorXd::Zero(n);
  for (const auto& o : p.observations) {
    Vec2 r;
    Eigen::Matrix<double, 2, 6> Jp6;
    Eigen::Matrix<double, 2, 3> Ji, Jx;
    reprojection_jacobian(p.poses[o.camera].R, p.poses[o.camera].t, p.intrinsics[o.camera],
                          p.points[o.point], o.uv, &r, &Jp6, &Ji, &Jx);
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(2, n);
    J.block<2, 6>(0, 9 * o.camera) = Jp6;
    J.block<2, 3>(0, 9 * o.camera + 6) = Ji;
    for (int j = 0; j < 9; ++j)
      if (p.camera_constant[o.camera][j]) J.col(9 * o.camera + j).setZero();
    J.block<2, 3>(0, 9 * nc + 3 * o.point) = Jx;
    H += J.transpose() * J;
    g += J.transpose() * r;
  }
  const double lambda = 1e-4;
  Eigen::MatrixXd Hd = H;
  for (int i = 0; i < n; ++i) Hd(i, i) = H(i, i) == 0 ? 1.0 : H(i, i) + lambda * std::clamp(H(i, i), 1e-6, 1e32);
  const Eigen::VectorXd dx = Hd.ldlt().solve(-g);
  BAProblem full = p;
  for (int c = 0; c < nc; ++c) {
    full.poses[c].t += dx.segment<3>(9 * c);
    full.poses[c].R = so3_exp(dx.segment<3>(9 * c + 3)) * full.poses[c].R;
  }
  for (int i = 0; i < np; ++i) full.points[i] += dx.segment<3>(9 * nc + 3 * i);

  BAProblem schur = p;
  BAOptions opt;
  opt.max_iterations = 1;
  opt.initial_lambda = lambda;
  const BASummary s = bundle_adjust(&schur, opt);
  REQUIRE(s.successful_steps == 1);
  CHECK(std::abs(ba_cost(full) - s.final_cost) < 1e-9 * std::max(1.0, s.final_cost) + 1e-12);
}

TEST_CASE("Huber loss is robust to outliers where least squares is not", "[ba]") {
  Perturbed ls = make_problem(0.5, 0.05, 0.005, 0.02, 41);
  Perturbed hub = ls;
  for (Perturbed* d : {&ls, &hub}) {
    d->problem.hold_intrinsics_constant();
    d->problem.hold_camera_constant(0);
    d->problem.poses[0] = d->truth.cameras[0].pose;
  }
  BAOptions o_ls, o_h;
  o_h.huber_delta = 2.0;
  bundle_adjust(&ls.problem, o_ls);
  bundle_adjust(&hub.problem, o_h);
  const double e_ls = mean_point_error(ls.problem, ls.truth);
  const double e_h = mean_point_error(hub.problem, hub.truth);
  INFO("least squares " << e_ls << " huber " << e_h);
  CHECK(e_h < 0.5 * e_ls);
}

TEST_CASE("BA refines focal length and distortion when they are free", "[ba]") {
  Perturbed d = make_problem(0.2, 0.0, 0.002, 0.01, 51, 12, 600);
  for (size_t c = 1; c < d.problem.intrinsics.size(); ++c) d.problem.intrinsics[c].f *= 1.02;
  d.problem.hold_camera_constant(0);
  d.problem.poses[0] = d.truth.cameras[0].pose;
  BAOptions opt;
  const BASummary s = bundle_adjust(&d.problem, opt);
  double ferr = 0;
  for (size_t c = 1; c < d.problem.intrinsics.size(); ++c)
    ferr = std::max(ferr, std::abs(d.problem.intrinsics[c].f - 1000.0));
  INFO("max focal error " << ferr << " termination " << s.termination);
  CHECK(ferr < 5.0);
}

TEST_CASE("constant parameters stay constant", "[ba]") {
  Perturbed d = make_problem(0.5, 0.0, 0.01, 0.05, 61);
  d.problem.hold_camera_constant(2);
  d.problem.ensure_masks();
  d.problem.point_constant[5] = 1;
  const SE3 T2 = d.problem.poses[2];
  const Vec3 X5 = d.problem.points[5];
  bundle_adjust(&d.problem, BAOptions{});
  CHECK((d.problem.poses[2].matrix() - T2.matrix()).norm() == 0.0);
  CHECK((d.problem.points[5] - X5).norm() == 0.0);
}
