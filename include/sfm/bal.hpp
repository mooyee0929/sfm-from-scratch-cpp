// Loader / writer for the "Bundle Adjustment in the Large" text format.
// Camera model: P = R X + t, p = -P / P.z, uv = f (1 + k1 |p|^2 + k2 |p|^4) p.
#pragma once

#include <string>

#include "sfm/bundle_adjustment.hpp"

namespace sfm {

// Throws std::runtime_error on parse errors.
BAProblem load_bal(const std::string& path);
void save_bal(const BAProblem& problem, const std::string& path);

}  // namespace sfm
