#pragma once

#include "mat.h"
#include <cstdint>
#include <string>
#include <vector>

namespace flux3 {

struct StreamMod {
    ncnn::Mat shift;  // [3072, 1]
    ncnn::Mat scale1; // [3072, 1] (already 1.0 + scale)
    ncnn::Mat gate;   // [3072, 1]
};

struct StepModulations {
    StreamMod early_txt;
    StreamMod early_img;
    StreamMod early_cond;
    StreamMod single_txt;
    StreamMod single_img;
    StreamMod single_cond;
    ncnn::Mat out_scale1; // [3072, 1] (1.0 + scale)
    ncnn::Mat out_shift;  // [3072, 1]
};

class TimeModulator {
public:
    bool load(const std::string& path, std::string& err);
    void unload();
    bool is_loaded() const { return loaded_; }
    bool is_flow_map() const { return flow_map_; }

    /// Compute all modulation vectors for one denoising step.
    /// `timestep` and `target_timestep` are in [0, 1].
    void compute(float timestep, float target_timestep, bool has_cond, StepModulations& out) const;

    /// Batched computation for all `sigmas.size() - 1` steps in a single weight pass.
    void compute_all(const std::vector<float>& sigmas, bool has_cond, std::vector<StepModulations>& out_all) const;

private:
    bool loaded_ = false;
    bool flow_map_ = true;
    int dim_ = 3072;
    int time_ch_ = 256;

    // BF16 weights stored row-major [out, in]
    std::vector<uint16_t> t_lin1_;
    std::vector<uint16_t> t_lin2_;
    std::vector<uint16_t> tgt_lin1_;
    std::vector<uint16_t> tgt_lin2_;
    std::vector<uint16_t> early_img_;
    std::vector<uint16_t> early_cond_;
    std::vector<uint16_t> early_txt_;
    std::vector<uint16_t> single_img_;
    std::vector<uint16_t> single_cond_;
    std::vector<uint16_t> single_txt_;
    std::vector<uint16_t> norm_out_;
};

} // namespace flux3
