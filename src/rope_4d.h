#pragma once

#include "mat.h"
#include <vector>

namespace flux3 {

/// Compute Qwen3-VL 1D text RoPE (head_dim=128 -> 64 freqs, rope_theta=5000000.0).
/// `position_ids` has length `seq_len` (pad positions MUST be 1 per FLUX.3 spec).
/// Outputs `cos_mat` and `sin_mat` of ncnn::Mat shape [w=64, h=seq_len].
void compute_qwen3_text_rope(
    const std::vector<int>& position_ids,
    ncnn::Mat& cos_mat,
    ncnn::Mat& sin_mat
);

/// Compute 4-axis FLUX.3 RoPE for text tokens: pos = (0, 0, 0, i), i in 0..seq_len-1.
/// axes_dims = (32, 32, 32, 32), theta = 10000.0 -> [w=64, h=seq_len].
void compute_flux3_text_rope(int seq_len, ncnn::Mat& cos_mat, ncnn::Mat& sin_mat);

/// Compute 4-axis FLUX.3 RoPE for an image latent grid (lh x lw tokens):
/// pos = (0, y * 0.5, x * 0.5, l_coord), row-major (y * lw + x).
/// Target image uses l_coord = 0; reference image k (0..9) uses l_coord = -(1 + k).
void compute_flux3_image_rope(
    int lh,
    int lw,
    int l_coord,
    ncnn::Mat& cos_mat,
    ncnn::Mat& sin_mat,
    float image_rope_scale = 0.5f
);

/// Concatenate multiple 2D [w=64, h=S_i] RoPE mats along sequence axis (h).
ncnn::Mat concat_rope_seq(const std::vector<ncnn::Mat>& mats);

} // namespace flux3
