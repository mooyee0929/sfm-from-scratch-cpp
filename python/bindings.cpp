// pybind11 bindings: geometry solvers, bundle adjustment and the mapper.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sfm/bal.hpp"
#include "sfm/bundle_adjustment.hpp"
#include "sfm/colmap_io.hpp"
#include "sfm/features_io.hpp"
#include "sfm/incremental_sfm.hpp"
#include "sfm/pnp.hpp"
#include "sfm/triangulation.hpp"
#include "sfm/two_view.hpp"

namespace py = pybind11;
using namespace sfm;

namespace {

using RowPoints = Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;

std::vector<Vec2> to_points(const RowPoints& m) {
  std::vector<Vec2> out(static_cast<size_t>(m.rows()));
  for (Eigen::Index i = 0; i < m.rows(); ++i) out[static_cast<size_t>(i)] = m.row(i).transpose();
  return out;
}

py::dict summary_to_dict(const BASummary& s) {
  py::dict d;
  d["initial_cost"] = s.initial_cost;
  d["final_cost"] = s.final_cost;
  d["iterations"] = s.iterations;
  d["successful_steps"] = s.successful_steps;
  d["total_seconds"] = s.total_seconds;
  d["termination"] = s.termination;
  d["linear_solver"] = s.linear_solver;
  d["initial_rms"] = s.initial_rms();
  d["final_rms"] = s.final_rms();
  return d;
}

}  // namespace

PYBIND11_MODULE(_sfm, m) {
  m.doc() = "sfm-from-scratch-cpp bindings";

  m.def("so3_exp", &so3_exp, py::arg("omega"));
  m.def("so3_log", &so3_log, py::arg("R"));

  m.def(
      "essential_5point",
      [](const RowPoints& x1, const RowPoints& x2) {
        return essential_5point(to_points(x1), to_points(x2));
      },
      py::arg("x1"), py::arg("x2"), "Minimal 5-point solver on normalized coordinates (5x2 each).");

  m.def(
      "essential_ransac",
      [](const RowPoints& x1, const RowPoints& x2, double threshold, uint64_t seed) {
        RansacOptions o;
        o.threshold = threshold;
        o.seed = seed;
        RansacReport rep;
        const auto E = estimate_essential_ransac(to_points(x1), to_points(x2), o, &rep);
        std::vector<bool> mask(rep.inlier_mask.begin(), rep.inlier_mask.end());
        py::object e = E ? py::cast(*E) : py::object(py::none());
        return py::make_tuple(e, mask, rep.iterations);
      },
      py::arg("x1"), py::arg("x2"), py::arg("threshold"), py::arg("seed") = 42,
      "Returns (E or None, inlier mask, iterations). Threshold in normalized units.");

  m.def(
      "recover_pose",
      [](const Mat3& E, const RowPoints& x1, const RowPoints& x2) {
        const RelativePose p = recover_pose(E, to_points(x1), to_points(x2));
        return py::make_tuple(p.R, p.t, p.num_in_front);
      },
      py::arg("E"), py::arg("x1"), py::arg("x2"));

  m.def(
      "triangulate",
      [](const std::vector<Mat34>& P, const RowPoints& x) {
        std::vector<SE3> poses;
        for (const auto& p : P) poses.emplace_back(p.leftCols<3>(), p.col(3));
        return triangulate_dlt(poses, to_points(x));
      },
      py::arg("poses"), py::arg("x"), "DLT from world->camera 3x4 poses and normalized points.");

  m.def(
      "bundle_adjust_bal",
      [](const std::string& path, double huber, int max_iterations, const std::string& out) {
        BAProblem p = load_bal(path);
        BAOptions o;
        o.huber_delta = huber;
        o.max_iterations = max_iterations;
        const BASummary s = bundle_adjust(&p, o);
        if (!out.empty()) save_bal(p, out);
        return summary_to_dict(s);
      },
      py::arg("path"), py::arg("huber_delta") = -1.0, py::arg("max_iterations") = 50,
      py::arg("output") = "", "Solve a BAL problem; returns the solver summary.");

  m.def(
      "map_features",
      [](const std::string& features, const std::string& out_dir, bool refine_intrinsics,
         int threads, bool verbose) {
        const FeatureDatabase db = read_features(features);
        IncrementalOptions o;
        o.refine_intrinsics = refine_intrinsics;
        o.num_threads = threads;
        o.verbose = verbose;
        IncrementalStats st;
        const Reconstruction rec = incremental_sfm(db, o, &st);
        write_colmap_text(rec, out_dir);
        py::dict d;
        d["num_images"] = st.num_images;
        d["num_registered"] = st.num_registered;
        d["num_points"] = st.num_points;
        d["mean_reproj_error"] = st.mean_reproj_error;
        d["seconds"] = st.seconds_total;
        return d;
      },
      py::arg("features"), py::arg("output"), py::arg("refine_intrinsics") = false,
      py::arg("threads") = 4, py::arg("verbose") = false,
      "Run the incremental mapper on a feature file and write a COLMAP text model.");
}
