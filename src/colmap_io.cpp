#include "sfm/colmap_io.hpp"

#include <Eigen/Geometry>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace sfm {

namespace fs = std::filesystem;

namespace {

std::vector<double> camera_params(const CameraModel& c) {
  const Intrinsics& K = c.K;
  if (c.model == "SIMPLE_PINHOLE") return {K.f, K.cx, K.cy};
  if (c.model == "PINHOLE") return {K.f, c.fy > 0 ? c.fy : K.f, K.cx, K.cy};
  if (c.model == "SIMPLE_RADIAL") return {K.f, K.cx, K.cy, K.k1};
  if (c.model == "RADIAL") return {K.f, K.cx, K.cy, K.k1, K.k2};
  throw std::runtime_error("unsupported camera model " + c.model);
}

bool next_data_line(std::istream& in, std::string* line) {
  while (std::getline(in, *line)) {
    if (!line->empty() && line->back() == '\r') line->pop_back();
    if (line->empty() || (*line)[0] == '#') continue;
    return true;
  }
  return false;
}

}  // namespace

void write_colmap_text(const Reconstruction& rec, const std::string& dir) {
  fs::create_directories(dir);
  std::ofstream cams(fs::path(dir) / "cameras.txt");
  cams << std::setprecision(17);
  cams << "# Camera list with one line of data per camera:\n"
          "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
       << "# Number of cameras: " << rec.cameras.size() << "\n";
  for (const auto& [id, c] : rec.cameras) {
    cams << id << " " << c.model << " " << c.width << " " << c.height;
    for (double v : camera_params(c)) cams << " " << v;
    cams << "\n";
  }

  std::ofstream ims(fs::path(dir) / "images.txt");
  ims << std::setprecision(17);
  ims << "# Image list with two lines of data per image:\n"
         "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
         "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
      << "# Number of images: " << rec.num_registered() << "\n";
  for (const auto& [id, im] : rec.images) {
    if (!im.registered) continue;
    const Eigen::Quaterniond q(im.pose.R);
    ims << id << " " << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << " "
        << im.pose.t.x() << " " << im.pose.t.y() << " " << im.pose.t.z() << " " << im.camera_id
        << " " << im.name << "\n";
    for (size_t k = 0; k < im.keypoints.size(); ++k) {
      if (k) ims << " ";
      ims << im.keypoints[k].x() << " " << im.keypoints[k].y() << " "
          << (k < im.point3d.size() ? im.point3d[k] : -1);
    }
    ims << "\n";
  }

  std::ofstream pts(fs::path(dir) / "points3D.txt");
  pts << std::setprecision(17);
  pts << "# 3D point list with one line of data per point:\n"
         "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
      << "# Number of points: " << rec.points.size() << "\n";
  for (const auto& [id, p] : rec.points) {
    pts << id << " " << p.X.x() << " " << p.X.y() << " " << p.X.z() << " "
        << static_cast<int>(p.color[0]) << " " << static_cast<int>(p.color[1]) << " "
        << static_cast<int>(p.color[2]) << " " << p.error;
    for (const auto& el : p.track) pts << " " << el.image_id << " " << el.keypoint;
    pts << "\n";
  }
}

Reconstruction read_colmap_text(const std::string& dir) {
  Reconstruction rec;
  std::string line;
  {
    std::ifstream in(fs::path(dir) / "cameras.txt");
    if (!in) throw std::runtime_error("cannot open cameras.txt in " + dir);
    while (next_data_line(in, &line)) {
      std::istringstream ss(line);
      CameraModel c;
      ss >> c.id >> c.model >> c.width >> c.height;
      std::vector<double> v;
      double x;
      while (ss >> x) v.push_back(x);
      Intrinsics& K = c.K;
      if (c.model == "SIMPLE_PINHOLE" && v.size() >= 3) {
        K.f = v[0], K.cx = v[1], K.cy = v[2];
      } else if (c.model == "PINHOLE" && v.size() >= 4) {
        K.f = v[0], c.fy = v[1], K.cx = v[2], K.cy = v[3];
      } else if (c.model == "SIMPLE_RADIAL" && v.size() >= 4) {
        K.f = v[0], K.cx = v[1], K.cy = v[2], K.k1 = v[3];
      } else if (c.model == "RADIAL" && v.size() >= 5) {
        K.f = v[0], K.cx = v[1], K.cy = v[2], K.k1 = v[3], K.k2 = v[4];
      } else {
        throw std::runtime_error("unsupported camera line: " + line);
      }
      rec.cameras[c.id] = c;
    }
  }
  {
    std::ifstream in(fs::path(dir) / "images.txt");
    if (!in) throw std::runtime_error("cannot open images.txt in " + dir);
    while (next_data_line(in, &line)) {
      std::istringstream ss(line);
      Image im;
      double qw, qx, qy, qz, tx, ty, tz;
      ss >> im.id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> im.camera_id;
      std::getline(ss >> std::ws, im.name);
      im.pose = SE3(Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix(),
                    Vec3(tx, ty, tz));
      im.registered = true;
      std::string pts;
      if (!std::getline(in, pts)) pts.clear();
      std::istringstream ps(pts);
      double x, y;
      long long pid;
      while (ps >> x >> y >> pid) {
        im.keypoints.emplace_back(x, y);
        im.point3d.push_back(static_cast<int>(pid));
      }
      rec.images[im.id] = std::move(im);
    }
  }
  {
    std::ifstream in(fs::path(dir) / "points3D.txt");
    if (in) {
      while (next_data_line(in, &line)) {
        std::istringstream ss(line);
        int id, r, g, b;
        Point3D p;
        ss >> id >> p.X.x() >> p.X.y() >> p.X.z() >> r >> g >> b >> p.error;
        p.color = {static_cast<unsigned char>(r), static_cast<unsigned char>(g),
                   static_cast<unsigned char>(b)};
        TrackElement el;
        while (ss >> el.image_id >> el.keypoint) p.track.push_back(el);
        rec.points[id] = std::move(p);
        rec.next_point_id = std::max(rec.next_point_id, id + 1);
      }
    }
  }
  return rec;
}

Reconstruction bal_to_reconstruction(const BAProblem& p) {
  const Mat3 D = Vec3(1, 1, -1).asDiagonal();
  Reconstruction rec;
  std::vector<double> max_abs(p.poses.size(), 1.0);
  for (const auto& o : p.observations)
    max_abs[o.camera] = std::max(max_abs[o.camera], o.uv.cwiseAbs().maxCoeff());
  for (size_t c = 0; c < p.poses.size(); ++c) {
    CameraModel cam;
    cam.id = static_cast<int>(c) + 1;
    cam.model = "RADIAL";
    cam.width = cam.height = static_cast<int>(2 * max_abs[c] + 2);
    cam.K = p.intrinsics[c];
    cam.K.bal_convention = false;
    rec.cameras[cam.id] = cam;
    Image im;
    im.id = cam.id;
    im.camera_id = cam.id;
    im.name = "bal_" + std::to_string(c);
    im.pose = SE3(D * p.poses[c].R * D, D * p.poses[c].t);
    im.registered = true;
    rec.images[im.id] = im;
  }
  for (size_t i = 0; i < p.points.size(); ++i) {
    Point3D pt;
    pt.X = D * p.points[i];
    rec.points[static_cast<int>(i) + 1] = pt;
  }
  rec.next_point_id = static_cast<int>(p.points.size()) + 1;
  for (const auto& o : p.observations) {
    Image& im = rec.images.at(o.camera + 1);
    const int k = static_cast<int>(im.keypoints.size());
    im.keypoints.push_back(o.uv);
    im.point3d.push_back(o.point + 1);
    rec.points.at(o.point + 1).track.push_back({im.id, k});
  }
  return rec;
}

BAProblem reconstruction_to_problem(const Reconstruction& rec, std::vector<int>* image_ids,
                                    std::vector<int>* point_ids) {
  BAProblem p;
  std::unordered_map<int, int> img_index, pt_index;
  image_ids->clear();
  point_ids->clear();
  for (const auto& [id, im] : rec.images) {
    if (!im.registered) continue;
    img_index[id] = static_cast<int>(p.poses.size());
    image_ids->push_back(id);
    p.poses.push_back(im.pose);
    p.intrinsics.push_back(rec.cameras.at(im.camera_id).K);
  }
  for (const auto& [pid, pt] : rec.points) {
    const int j = static_cast<int>(p.points.size());
    bool any = false;
    for (const auto& el : pt.track) {
      auto it = img_index.find(el.image_id);
      if (it == img_index.end()) continue;
      p.observations.push_back({it->second, j, rec.images.at(el.image_id).keypoints[el.keypoint]});
      any = true;
    }
    if (!any) continue;
    pt_index[pid] = j;
    point_ids->push_back(pid);
    p.points.push_back(pt.X);
  }
  return p;
}

}  // namespace sfm
