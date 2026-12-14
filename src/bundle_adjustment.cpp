#include "sfm/bundle_adjustment.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sfm {

namespace {

using Mat9 = Eigen::Matrix<double, 9, 9>;
using Mat93 = Eigen::Matrix<double, 9, 3>;
using Mat29 = Eigen::Matrix<double, 2, 9>;
using Mat23 = Eigen::Matrix<double, 2, 3>;
using Vec9 = Eigen::Matrix<double, 9, 1>;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

double huber_rho(double s, double delta, bool cauchy = false) {
  if (delta <= 0.0) return s;
  if (cauchy) return delta * delta * std::log1p(s / (delta * delta));
  if (s <= delta * delta) return s;
  return 2.0 * delta * std::sqrt(s) - delta * delta;
}

// rho'(s): the weight of a residual in the Gauss-Newton normal equations.
double huber_weight(double s, double delta, bool cauchy = false) {
  if (delta <= 0.0) return 1.0;
  if (cauchy) return 1.0 / (1.0 + s / (delta * delta));
  if (s <= delta * delta) return 1.0;
  return delta / std::sqrt(s);
}

// Pairs of cameras that share at least one point, and for every point the
// block index of each pair of its observations.
struct SchurStructure {
  int num_cameras = 0;
  std::vector<std::pair<int, int>> blocks;  // (row cam, col cam), row <= col
  std::vector<int> point_obs_offset;        // CSR over points -> observations
  std::vector<int> point_obs;
  std::vector<int> point_pair_offset;       // CSR over points -> pair block ids
  std::vector<int> point_pair_block;
  std::vector<int> diag_block;              // camera -> block index of (c, c)
};

SchurStructure build_structure(const BAProblem& p) {
  SchurStructure s;
  s.num_cameras = static_cast<int>(p.poses.size());
  const int np = static_cast<int>(p.points.size());
  s.point_obs_offset.assign(np + 1, 0);
  for (const auto& o : p.observations) ++s.point_obs_offset[o.point + 1];
  for (int i = 0; i < np; ++i) s.point_obs_offset[i + 1] += s.point_obs_offset[i];
  s.point_obs.resize(p.observations.size());
  std::vector<int> fill(s.point_obs_offset.begin(), s.point_obs_offset.end() - 1);
  for (size_t k = 0; k < p.observations.size(); ++k)
    s.point_obs[fill[p.observations[k].point]++] = static_cast<int>(k);

  auto key = [&](int a, int b) {
    return static_cast<uint64_t>(a) * static_cast<uint64_t>(s.num_cameras) + b;
  };
  std::vector<uint64_t> keys;
  for (int c = 0; c < s.num_cameras; ++c) keys.push_back(key(c, c));
  for (int pt = 0; pt < np; ++pt) {
    for (int a = s.point_obs_offset[pt]; a < s.point_obs_offset[pt + 1]; ++a) {
      for (int b = a + 1; b < s.point_obs_offset[pt + 1]; ++b) {
        int ca = p.observations[s.point_obs[a]].camera;
        int cb = p.observations[s.point_obs[b]].camera;
        if (ca > cb) std::swap(ca, cb);
        keys.push_back(key(ca, cb));
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  for (uint64_t k : keys)
    s.blocks.emplace_back(static_cast<int>(k / s.num_cameras), static_cast<int>(k % s.num_cameras));
  auto find = [&](int a, int b) {
    if (a > b) std::swap(a, b);
    return static_cast<int>(std::lower_bound(keys.begin(), keys.end(), key(a, b)) - keys.begin());
  };
  s.diag_block.resize(s.num_cameras);
  for (int c = 0; c < s.num_cameras; ++c) s.diag_block[c] = find(c, c);
  s.point_pair_offset.assign(np + 1, 0);
  for (int pt = 0; pt < np; ++pt) {
    for (int a = s.point_obs_offset[pt]; a < s.point_obs_offset[pt + 1]; ++a) {
      for (int b = a; b < s.point_obs_offset[pt + 1]; ++b) {
        s.point_pair_block.push_back(find(p.observations[s.point_obs[a]].camera,
                                          p.observations[s.point_obs[b]].camera));
      }
    }
    s.point_pair_offset[pt + 1] = static_cast<int>(s.point_pair_block.size());
  }
  return s;
}

struct Linearization {
  std::vector<Vec2> r;
  std::vector<Mat29> Jc;
  std::vector<Mat23> Jp;
  std::vector<double> w;
  std::vector<char> valid;
};

void apply_step(const BAProblem& src, const Eigen::VectorXd& dc, const std::vector<Vec3>& dp,
                BAProblem* dst) {
  const int nc = static_cast<int>(src.poses.size());
  for (int c = 0; c < nc; ++c) {
    const Vec9 d = dc.segment<9>(9 * c);
    dst->poses[c].t = src.poses[c].t + d.head<3>();
    dst->poses[c].R = so3_exp(d.segment<3>(3)) * src.poses[c].R;
    dst->intrinsics[c].f = src.intrinsics[c].f + d(6);
    dst->intrinsics[c].k1 = src.intrinsics[c].k1 + d(7);
    dst->intrinsics[c].k2 = src.intrinsics[c].k2 + d(8);
  }
  for (size_t i = 0; i < src.points.size(); ++i) dst->points[i] = src.points[i] + dp[i];
}

}  // namespace

void BAProblem::ensure_masks() {
  if (camera_constant.size() != poses.size()) {
    std::array<bool, 9> none{};
    camera_constant.assign(poses.size(), none);
  }
  if (point_constant.size() != points.size()) point_constant.assign(points.size(), 0);
}

void BAProblem::hold_intrinsics_constant() {
  ensure_masks();
  for (auto& m : camera_constant) m[6] = m[7] = m[8] = true;
}

void BAProblem::hold_camera_constant(int cam) {
  ensure_masks();
  camera_constant[cam].fill(true);
}

double BASummary::initial_rms() const {
  return num_residuals > 0 ? std::sqrt(2.0 * initial_cost / num_residuals) : 0.0;
}
double BASummary::final_rms() const {
  return num_residuals > 0 ? std::sqrt(2.0 * final_cost / num_residuals) : 0.0;
}

double ba_cost(const BAProblem& p, double huber_delta, bool cauchy) {
  double c = 0.0;
  for (const auto& o : p.observations) {
    Vec2 r;
    if (!reprojection_jacobian(p.poses[o.camera].R, p.poses[o.camera].t, p.intrinsics[o.camera],
                               p.points[o.point], o.uv, &r, nullptr, nullptr, nullptr))
      continue;
    c += huber_rho(r.squaredNorm(), huber_delta, cauchy);
  }
  return 0.5 * c;
}

BASummary bundle_adjust(BAProblem* problem, const BAOptions& opt) {
  const auto t_start = Clock::now();
  BAProblem& P = *problem;
  P.ensure_masks();
  const int nc = static_cast<int>(P.poses.size());
  const int np = static_cast<int>(P.points.size());
  const int no = static_cast<int>(P.observations.size());

#ifdef _OPENMP
  omp_set_num_threads(std::max(1, opt.num_threads));
#endif

  BASummary sum;
  sum.num_residuals = no;
  const SchurStructure S = build_structure(P);
  const bool dense =
      opt.linear_solver == LinearSolver::kDenseSchur ||
      (opt.linear_solver == LinearSolver::kAuto && 9 * nc <= 450);
  sum.linear_solver = dense ? "dense_schur" : "sparse_schur";

  Linearization L;
  L.r.resize(no);
  L.Jc.resize(no);
  L.Jp.resize(no);
  L.w.resize(no);
  L.valid.resize(no);

  std::vector<Mat9> U(nc);
  std::vector<Eigen::Matrix3d> V(np);
  std::vector<Mat93> W(no);
  Eigen::VectorXd gc(9 * nc);
  std::vector<Vec3> gp(np);
  std::vector<Mat9> blocks(S.blocks.size());

  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> sparse_solver;
  bool pattern_analyzed = false;
  std::vector<Eigen::Triplet<double>> triplets;

  double cost = ba_cost(P, opt.huber_delta, opt.cauchy);
  sum.initial_cost = cost;
  double lambda = opt.initial_lambda;
  double nu = 2.0;
  BAProblem candidate = P;
  bool relinearize = true;
  sum.termination = "max iterations";

  for (int iter = 0; iter < opt.max_iterations; ++iter) {
    const auto t_iter = Clock::now();
    if (relinearize) {
      const auto t0 = Clock::now();
#pragma omp parallel for schedule(static)
      for (int k = 0; k < no; ++k) {
        const Observation& o = P.observations[k];
        Eigen::Matrix<double, 2, 6> Jpose;
        Mat23 Jintr, Jpt;
        Vec2 r;
        const bool ok = reprojection_jacobian(P.poses[o.camera].R, P.poses[o.camera].t,
                                              P.intrinsics[o.camera], P.points[o.point], o.uv, &r,
                                              &Jpose, &Jintr, &Jpt);
        L.valid[k] = ok;
        if (!ok) continue;
        L.r[k] = r;
        L.Jc[k].leftCols<6>() = Jpose;
        L.Jc[k].rightCols<3>() = Jintr;
        const auto& mask = P.camera_constant[o.camera];
        for (int j = 0; j < 9; ++j)
          if (mask[j]) L.Jc[k].col(j).setZero();
        L.Jp[k] = P.point_constant[o.point] ? Mat23::Zero() : Jpt;
        L.w[k] = huber_weight(r.squaredNorm(), opt.huber_delta, opt.cauchy);
      }
      // Accumulate the normal-equation blocks.
      for (auto& u : U) u.setZero();
      gc.setZero();
#pragma omp parallel for schedule(static)
      for (int pt = 0; pt < np; ++pt) {
        V[pt].setZero();
        gp[pt].setZero();
        for (int a = S.point_obs_offset[pt]; a < S.point_obs_offset[pt + 1]; ++a) {
          const int k = S.point_obs[a];
          if (!L.valid[k]) {
            W[k].setZero();
            continue;
          }
          V[pt].noalias() += L.w[k] * L.Jp[k].transpose() * L.Jp[k];
          gp[pt].noalias() += L.w[k] * L.Jp[k].transpose() * L.r[k];
          W[k].noalias() = L.w[k] * L.Jc[k].transpose() * L.Jp[k];
        }
      }
      for (int k = 0; k < no; ++k) {
        if (!L.valid[k]) continue;
        const int c = P.observations[k].camera;
        U[c].noalias() += L.w[k] * L.Jc[k].transpose() * L.Jc[k];
        gc.segment<9>(9 * c).noalias() += L.w[k] * L.Jc[k].transpose() * L.r[k];
      }
      sum.linearize_seconds += seconds_since(t0);

      double gmax = gc.cwiseAbs().maxCoeff();
      for (const auto& g : gp) gmax = std::max(gmax, g.cwiseAbs().maxCoeff());
      if (gmax < opt.gradient_tolerance) {
        sum.termination = "gradient tolerance";
        break;
      }
      relinearize = false;
    }

    // --- Damped Schur complement -------------------------------------------
    const auto t_schur = Clock::now();
    std::vector<Eigen::Matrix3d> Vinv(np);
    std::vector<Vec3> Dp(np);
#pragma omp parallel for schedule(static)
    for (int pt = 0; pt < np; ++pt) {
      Eigen::Matrix3d Vd = V[pt];
      for (int j = 0; j < 3; ++j) {
        if (V[pt](j, j) == 0.0) {
          Vd(j, j) = 1.0;  // constant or unobserved parameter
          Dp[pt](j) = 0.0;
        } else {
          Dp[pt](j) = std::clamp(V[pt](j, j), 1e-6, 1e32);
          Vd(j, j) += lambda * Dp[pt](j);
        }
      }
      bool invertible = false;
      Vd.computeInverseWithCheck(Vinv[pt], invertible, 1e-300);
      if (!invertible || !Vinv[pt].allFinite()) Vinv[pt].setZero();
    }
    std::vector<Vec9> Dc(nc);
    for (auto& b : blocks) b.setZero();
    for (int c = 0; c < nc; ++c) {
      Mat9& B = blocks[S.diag_block[c]];
      B = U[c];
      for (int j = 0; j < 9; ++j) {
        if (U[c](j, j) == 0.0) {
          B(j, j) = 1.0;
          Dc[c](j) = 0.0;
        } else {
          Dc[c](j) = std::clamp(U[c](j, j), 1e-6, 1e32);
          B(j, j) += lambda * Dc[c](j);
        }
      }
    }
    Eigen::VectorXd rhs = -gc;
    for (int pt = 0; pt < np; ++pt) {
      const int o0 = S.point_obs_offset[pt], o1 = S.point_obs_offset[pt + 1];
      int pair = S.point_pair_offset[pt];
      const Vec3 Vg = Vinv[pt] * gp[pt];
      for (int a = o0; a < o1; ++a) {
        const int ka = S.point_obs[a];
        const int ca = P.observations[ka].camera;
        const Mat93 WVa = W[ka] * Vinv[pt];
        rhs.segment<9>(9 * ca).noalias() += W[ka] * Vg;
        for (int b = a; b < o1; ++b, ++pair) {
          const int kb = S.point_obs[b];
          const int cb = P.observations[kb].camera;
          Mat9& B = blocks[S.point_pair_block[pair]];
          if (ca <= cb) {
            B.noalias() -= WVa * W[kb].transpose();
            if (a != b && ca == cb) B.noalias() -= W[kb] * Vinv[pt] * W[ka].transpose();
          } else {
            B.noalias() -= W[kb] * Vinv[pt] * W[ka].transpose();
          }
        }
      }
    }
    sum.schur_seconds += seconds_since(t_schur);

    // --- Solve the reduced camera system ------------------------------------
    const auto t_solve = Clock::now();
    Eigen::VectorXd dc(9 * nc);
    bool solved = true;
    if (dense) {
      Eigen::MatrixXd A = Eigen::MatrixXd::Zero(9 * nc, 9 * nc);
      for (size_t bi = 0; bi < S.blocks.size(); ++bi) {
        const auto [i, j] = S.blocks[bi];
        A.block<9, 9>(9 * i, 9 * j) = blocks[bi];
        if (i != j) A.block<9, 9>(9 * j, 9 * i) = blocks[bi].transpose();
      }
      Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
      dc = ldlt.solve(rhs);
      solved = ldlt.info() == Eigen::Success && dc.allFinite();
    } else {
      triplets.clear();
      triplets.reserve(S.blocks.size() * 81);
      for (size_t bi = 0; bi < S.blocks.size(); ++bi) {
        const auto [i, j] = S.blocks[bi];
        const Mat9& B = blocks[bi];
        // Store the lower triangle: block (j, i) = B^T for i < j.
        for (int r = 0; r < 9; ++r) {
          for (int c = 0; c < 9; ++c) {
            if (i == j) {
              if (r >= c) triplets.emplace_back(9 * i + r, 9 * i + c, B(r, c));
            } else {
              triplets.emplace_back(9 * j + r, 9 * i + c, B(c, r));
            }
          }
        }
      }
      Eigen::SparseMatrix<double> A(9 * nc, 9 * nc);
      A.setFromTriplets(triplets.begin(), triplets.end());
      if (!pattern_analyzed) {
        sparse_solver.analyzePattern(A);
        pattern_analyzed = true;
      }
      sparse_solver.factorize(A);
      solved = sparse_solver.info() == Eigen::Success;
      if (solved) dc = sparse_solver.solve(rhs);
      solved = solved && dc.allFinite();
    }

    // Back-substitute the point updates.
    std::vector<Vec3> dp(np, Vec3::Zero());
    if (solved) {
#pragma omp parallel for schedule(static)
      for (int pt = 0; pt < np; ++pt) {
        Vec3 acc = -gp[pt];
        for (int a = S.point_obs_offset[pt]; a < S.point_obs_offset[pt + 1]; ++a) {
          const int k = S.point_obs[a];
          acc.noalias() -= W[k].transpose() * dc.segment<9>(9 * P.observations[k].camera);
        }
        dp[pt] = Vinv[pt] * acc;
      }
    }
    sum.solve_seconds += seconds_since(t_solve);

    BAIteration log;
    log.iteration = iter;
    log.lambda = lambda;
    bool accepted = false;
    if (solved) {
      // Predicted decrease of the (damped) Gauss-Newton model:
      //   L(0) - L(d) = 0.5 * (lambda * d^T D d - g^T d).
      double model = 0.0, step_sq = 0.0, x_sq = 0.0;
      for (int c = 0; c < nc; ++c) {
        const Vec9 d = dc.segment<9>(9 * c);
        model += lambda * (Dc[c].array() * d.array().square()).sum() -
                 gc.segment<9>(9 * c).dot(d);
        step_sq += d.squaredNorm();
        x_sq += P.poses[c].t.squaredNorm() + P.intrinsics[c].f * P.intrinsics[c].f;
      }
      for (int pt = 0; pt < np; ++pt) {
        model += lambda * (Dp[pt].array() * dp[pt].array().square()).sum() - gp[pt].dot(dp[pt]);
        step_sq += dp[pt].squaredNorm();
        x_sq += P.points[pt].squaredNorm();
      }
      model *= 0.5;

      if (std::sqrt(step_sq) <= opt.parameter_tolerance * (std::sqrt(x_sq) + opt.parameter_tolerance)) {
        sum.termination = "parameter tolerance";
        sum.iterations = iter + 1;
        log.cost = cost;
        log.seconds = seconds_since(t_iter);
        sum.log.push_back(log);
        break;
      }

      apply_step(P, dc, dp, &candidate);
      const double new_cost = ba_cost(candidate, opt.huber_delta, opt.cauchy);
      const double rho = model > 0.0 ? (cost - new_cost) / model : -1.0;
      if (std::isfinite(new_cost) && rho > opt.min_relative_decrease) {
        accepted = true;
        const double rel = (cost - new_cost) / std::max(cost, 1e-300);
        std::swap(P.poses, candidate.poses);
        std::swap(P.intrinsics, candidate.intrinsics);
        std::swap(P.points, candidate.points);
        candidate.poses = P.poses;
        candidate.intrinsics = P.intrinsics;
        candidate.points = P.points;
        cost = new_cost;
        lambda *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
        nu = 2.0;
        relinearize = true;
        ++sum.successful_steps;
        if (rel < opt.function_tolerance) {
          sum.termination = "function tolerance";
          sum.iterations = iter + 1;
          log.cost = cost;
          log.success = true;
          log.seconds = seconds_since(t_iter);
          sum.log.push_back(log);
          break;
        }
      }
    }
    if (!accepted) {
      lambda *= nu;
      nu *= 2.0;
      if (lambda > 1e16) {
        sum.termination = "lambda too large";
        sum.iterations = iter + 1;
        break;
      }
    }
    log.cost = cost;
    log.success = accepted;
    log.seconds = seconds_since(t_iter);
    sum.log.push_back(log);
    sum.iterations = iter + 1;
    if (opt.verbose) {
      std::printf("iter %3d cost %.6e lambda %.2e %s %.3fs\n", iter, cost, log.lambda,
                  accepted ? "ok" : "rej", log.seconds);
    }
  }
  sum.final_cost = cost;
  sum.total_seconds = seconds_since(t_start);
  return sum;
}

JacobianCheck check_jacobians(const BAProblem& p, int max_observations, double h) {
  JacobianCheck out;
  const int n = std::min<int>(max_observations, static_cast<int>(p.observations.size()));
  for (int k = 0; k < n; ++k) {
    const Observation& o = p.observations[k];
    const SE3& T = p.poses[o.camera];
    const Intrinsics& K = p.intrinsics[o.camera];
    const Vec3& X = p.points[o.point];
    Vec2 r;
    Eigen::Matrix<double, 2, 6> Jpose;
    Mat23 Jintr, Jpt;
    if (!reprojection_jacobian(T.R, T.t, K, X, o.uv, &r, &Jpose, &Jintr, &Jpt)) continue;
    Eigen::Matrix<double, 2, 12> Ja, Jn;
    Ja << Jpose, Jintr, Jpt;
    for (int j = 0; j < 12; ++j) {
      Vec2 rp, rm;
      auto eval = [&](double s, Vec2* out_r) {
        Mat3 R = T.R;
        Vec3 t = T.t, Xp = X;
        Intrinsics Kp = K;
        if (j < 3) t(j) += s;
        else if (j < 6) R = so3_exp(Vec3::Unit(j - 3) * s) * T.R;
        else if (j == 6) Kp.f += s;
        else if (j == 7) Kp.k1 += s;
        else if (j == 8) Kp.k2 += s;
        else Xp(j - 9) += s;
        reprojection_jacobian(R, t, Kp, Xp, o.uv, out_r, nullptr, nullptr, nullptr);
      };
      // Scale the step to the parameter magnitude for f.
      const double hj = (j == 6) ? h * std::max(1.0, K.f) : h;
      eval(hj, &rp);
      eval(-hj, &rm);
      Jn.col(j) = (rp - rm) / (2.0 * hj);
    }
    const double abs_err = (Ja - Jn).cwiseAbs().maxCoeff();
    const double rel_err = abs_err / std::max(1e-8, Ja.cwiseAbs().maxCoeff());
    out.max_abs_error = std::max(out.max_abs_error, abs_err);
    out.max_rel_error = std::max(out.max_rel_error, rel_err);
    ++out.num_checked;
  }
  return out;
}

}  // namespace sfm
