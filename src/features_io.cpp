#include "sfm/features_io.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace sfm {

namespace {

template <typename T>
T read_pod(std::istream& in) {
  T v;
  in.read(reinterpret_cast<char*>(&v), sizeof(T));
  if (!in) throw std::runtime_error("truncated feature file");
  return v;
}

template <typename T>
void write_pod(std::ostream& out, const T& v) {
  out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

}  // namespace

FeatureDatabase read_features(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  char magic[4];
  in.read(magic, 4);
  if (!in || std::memcmp(magic, "SFMF", 4) != 0) throw std::runtime_error("bad magic in " + path);
  if (read_pod<uint32_t>(in) != 1) throw std::runtime_error("unsupported feature file version");
  FeatureDatabase db;
  db.images.resize(read_pod<uint32_t>(in));
  for (auto& im : db.images) {
    const uint32_t len = read_pod<uint32_t>(in);
    im.name.resize(len);
    in.read(im.name.data(), len);
    im.width = static_cast<int>(read_pod<uint32_t>(in));
    im.height = static_cast<int>(read_pod<uint32_t>(in));
    im.focal_prior = read_pod<double>(in);
    im.cx = read_pod<double>(in);
    im.cy = read_pod<double>(in);
    im.camera_group = static_cast<int>(read_pod<uint32_t>(in));
    const uint32_t n = read_pod<uint32_t>(in);
    std::vector<float> xy(2 * n);
    in.read(reinterpret_cast<char*>(xy.data()), sizeof(float) * xy.size());
    im.keypoints.resize(n);
    for (uint32_t k = 0; k < n; ++k) im.keypoints[k] = Vec2(xy[2 * k], xy[2 * k + 1]);
    im.colors.resize(n);
    in.read(reinterpret_cast<char*>(im.colors.data()), 3 * n);
    if (!in) throw std::runtime_error("truncated feature file");
  }
  db.pairs.resize(read_pod<uint32_t>(in));
  for (auto& p : db.pairs) {
    p.i = static_cast<int>(read_pod<uint32_t>(in));
    p.j = static_cast<int>(read_pod<uint32_t>(in));
    const uint32_t n = read_pod<uint32_t>(in);
    std::vector<uint32_t> idx(2 * n);
    in.read(reinterpret_cast<char*>(idx.data()), sizeof(uint32_t) * idx.size());
    if (!in) throw std::runtime_error("truncated feature file");
    p.matches.resize(n);
    for (uint32_t k = 0; k < n; ++k)
      p.matches[k] = {static_cast<int>(idx[2 * k]), static_cast<int>(idx[2 * k + 1])};
  }
  return db;
}

void write_features(const FeatureDatabase& db, const std::string& path) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write("SFMF", 4);
  write_pod<uint32_t>(out, 1);
  write_pod<uint32_t>(out, static_cast<uint32_t>(db.images.size()));
  for (const auto& im : db.images) {
    write_pod<uint32_t>(out, static_cast<uint32_t>(im.name.size()));
    out.write(im.name.data(), im.name.size());
    write_pod<uint32_t>(out, im.width);
    write_pod<uint32_t>(out, im.height);
    write_pod<double>(out, im.focal_prior);
    write_pod<double>(out, im.cx);
    write_pod<double>(out, im.cy);
    write_pod<uint32_t>(out, im.camera_group);
    write_pod<uint32_t>(out, static_cast<uint32_t>(im.keypoints.size()));
    for (const auto& k : im.keypoints) {
      write_pod<float>(out, static_cast<float>(k.x()));
      write_pod<float>(out, static_cast<float>(k.y()));
    }
    for (size_t k = 0; k < im.keypoints.size(); ++k) {
      const auto c = k < im.colors.size() ? im.colors[k] : std::array<unsigned char, 3>{128, 128, 128};
      out.write(reinterpret_cast<const char*>(c.data()), 3);
    }
  }
  write_pod<uint32_t>(out, static_cast<uint32_t>(db.pairs.size()));
  for (const auto& p : db.pairs) {
    write_pod<uint32_t>(out, p.i);
    write_pod<uint32_t>(out, p.j);
    write_pod<uint32_t>(out, static_cast<uint32_t>(p.matches.size()));
    for (const auto& m : p.matches) {
      write_pod<uint32_t>(out, m[0]);
      write_pod<uint32_t>(out, m[1]);
    }
  }
}

}  // namespace sfm
