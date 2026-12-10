#include "scheduler.h"

namespace flux3 {

std::vector<float> build_flux3_sigmas(int steps, float shift)
{
    std::vector<float> sigmas;
    sigmas.reserve(steps + 1);
    for (int i = 0; i < steps; ++i)
    {
        // np.linspace(1.0, 1.0 / steps, steps)
        const double raw = (steps == 1)
            ? 1.0
            : 1.0 + (1.0 / (double)steps - 1.0) * (double)i / (double)(steps - 1);
        const double shifted = (double)shift * raw / (1.0 + ((double)shift - 1.0) * raw);
        sigmas.push_back((float)shifted);
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

void euler_step(ncnn::Mat& latents, const ncnn::Mat& velocity, float sigma_curr, float sigma_next)
{
    const float dt = sigma_next - sigma_curr;
    const size_t total = latents.total();
    float* dst = latents;
    const float* vel = velocity;
    for (size_t i = 0; i < total; ++i)
        dst[i] += dt * vel[i];
}

} // namespace flux3
