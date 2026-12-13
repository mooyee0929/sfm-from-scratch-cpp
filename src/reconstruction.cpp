#include "sfm/reconstruction.hpp"

#include <cmath>

namespace sfm {

int Reconstruction::add_point(const Point3D& p) {
  const int id = next_point_id++;
  points[id] = p;
  for (const auto& el : p.track) images.at(el.image_id).point3d[el.keypoint] = id;
  return id;
}

void Reconstruction::delete_point(int id) {
  auto it = points.find(id);
  if (it == points.end()) return;
  for (const auto& el : it->second.track) {
    auto im = images.find(el.image_id);
    if (im != images.end() && im->second.point3d[el.keypoint] == id)
      im->second.point3d[el.keypoint] = -1;
  }
  points.erase(it);
}

void Reconstruction::delete_observation(int image_id, int keypoint) {
  Image& im = images.at(image_id);
  const int pid = im.point3d[keypoint];
  if (pid < 0) return;
  im.point3d[keypoint] = -1;
  auto& track = points.at(pid).track;
  for (size_t k = 0; k < track.size(); ++k) {
    if (track[k].image_id == image_id && track[k].keypoint == keypoint) {
      track.erase(track.begin() + static_cast<long>(k));
      break;
    }
  }
  if (track.size() < 2) delete_point(pid);
}

int Reconstruction::num_registered() const {
  int n = 0;
  for (const auto& [id, im] : images) n += im.registered;
  return n;
}

void Reconstruction::update_point_errors() {
  for (auto& [pid, p] : points) {
    double e = 0.0;
    int n = 0;
    for (const auto& el : p.track) {
      const Image& im = images.at(el.image_id);
      Vec2 uv;
      if (!cameras.at(im.camera_id).K.project(im.pose * p.X, &uv)) {
        e += 1e6;
      } else {
        e += (uv - im.keypoints[el.keypoint]).norm();
      }
      ++n;
    }
    p.error = n > 0 ? e / n : 0.0;
  }
}

double Reconstruction::mean_reprojection_error() const {
  double e = 0.0;
  int n = 0;
  for (const auto& [pid, p] : points) {
    for (const auto& el : p.track) {
      const Image& im = images.at(el.image_id);
      Vec2 uv;
      if (!cameras.at(im.camera_id).K.project(im.pose * p.X, &uv)) continue;
      e += (uv - im.keypoints[el.keypoint]).norm();
      ++n;
    }
  }
  return n > 0 ? e / n : 0.0;
}

double Reconstruction::mean_track_length() const {
  if (points.empty()) return 0.0;
  double n = 0.0;
  for (const auto& [pid, p] : points) n += static_cast<double>(p.track.size());
  return n / static_cast<double>(points.size());
}

size_t Reconstruction::num_observations() const {
  size_t n = 0;
  for (const auto& [pid, p] : points) n += p.track.size();
  return n;
}

}  // namespace sfm
