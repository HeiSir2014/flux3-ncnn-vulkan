#pragma once

#include "mat.h"
#include <vector>

namespace flux3 {

/// Build FLUX.3 FlowMatchEulerDiscreteScheduler sigmas (length = steps + 1, last = 0.0).
/// Constant shift = 6.93 per FLUX.3 official recipe.
std::vector<float> build_flux3_sigmas(int steps, float shift = 6.93f);

/// Euler step in FP32: latents += (sigma_next - sigma_curr) * velocity.
void euler_step(ncnn::Mat& latents, const ncnn::Mat& velocity, float sigma_curr, float sigma_next);

} // namespace flux3
