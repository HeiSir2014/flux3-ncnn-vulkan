#include "rope_4d.h"

#include <cmath>
#include <cstring>

namespace flux3 {

void compute_qwen3_text_rope(
    const std::vector<int>& position_ids,
    ncnn::Mat& cos_mat,
    ncnn::Mat& sin_mat
)
{
    const int seq_len = (int)position_ids.size();
    const int half_dim = 64; // head_dim=128 / 2
    const double theta = 5000000.0;

    double inv_freq[64];
    for (int k = 0; k < half_dim; ++k)
        inv_freq[k] = 1.0 / std::pow(theta, (2.0 * k) / 128.0);

    cos_mat.create(half_dim, seq_len);
    sin_mat.create(half_dim, seq_len);

    for (int i = 0; i < seq_len; ++i)
    {
        const double pos = (double)position_ids[i];
        float* c_row = cos_mat.row(i);
        float* s_row = sin_mat.row(i);
        for (int k = 0; k < half_dim; ++k)
        {
            const double angle = pos * inv_freq[k];
            c_row[k] = (float)std::cos(angle);
            s_row[k] = (float)std::sin(angle);
        }
    }
}

static void init_flux3_inv_freq(double inv_freq[16])
{
    const double theta = 10000.0;
    for (int k = 0; k < 16; ++k)
        inv_freq[k] = 1.0 / std::pow(theta, (2.0 * k) / 32.0);
}

void compute_flux3_text_rope(int seq_len, ncnn::Mat& cos_mat, ncnn::Mat& sin_mat)
{
    double inv_freq[16];
    init_flux3_inv_freq(inv_freq);

    cos_mat.create(64, seq_len);
    sin_mat.create(64, seq_len);

    for (int i = 0; i < seq_len; ++i)
    {
        float* c_row = cos_mat.row(i);
        float* s_row = sin_mat.row(i);
        // Axes 0, 1, 2 (t=0, h=0, w=0) -> cos=1, sin=0
        for (int k = 0; k < 48; ++k)
        {
            c_row[k] = 1.0f;
            s_row[k] = 0.0f;
        }
        // Axis 3 (l = i)
        const double l_pos = (double)i;
        for (int k = 0; k < 16; ++k)
        {
            const double angle = l_pos * inv_freq[k];
            c_row[48 + k] = (float)std::cos(angle);
            s_row[48 + k] = (float)std::sin(angle);
        }
    }
}

void compute_flux3_image_rope(
    int lh,
    int lw,
    int l_coord,
    ncnn::Mat& cos_mat,
    ncnn::Mat& sin_mat,
    float image_rope_scale
)
{
    double inv_freq[16];
    init_flux3_inv_freq(inv_freq);

    const int seq_len = lh * lw;
    cos_mat.create(64, seq_len);
    sin_mat.create(64, seq_len);

    float l_cos[16], l_sin[16];
    for (int k = 0; k < 16; ++k)
    {
        const double angle = (double)l_coord * inv_freq[k];
        l_cos[k] = (float)std::cos(angle);
        l_sin[k] = (float)std::sin(angle);
    }

    for (int y = 0; y < lh; ++y)
    {
        const double h_pos = (double)y * (double)image_rope_scale;
        float h_cos[16], h_sin[16];
        for (int k = 0; k < 16; ++k)
        {
            const double angle = h_pos * inv_freq[k];
            h_cos[k] = (float)std::cos(angle);
            h_sin[k] = (float)std::sin(angle);
        }
        for (int x = 0; x < lw; ++x)
        {
            const int idx = y * lw + x;
            float* c_row = cos_mat.row(idx);
            float* s_row = sin_mat.row(idx);
            // Axis 0: t = 0
            for (int k = 0; k < 16; ++k)
            {
                c_row[k] = 1.0f;
                s_row[k] = 0.0f;
            }
            // Axis 1: h
            std::memcpy(c_row + 16, h_cos, sizeof(h_cos));
            std::memcpy(s_row + 16, h_sin, sizeof(h_sin));
            // Axis 2: w
            const double w_pos = (double)x * (double)image_rope_scale;
            for (int k = 0; k < 16; ++k)
            {
                const double angle = w_pos * inv_freq[k];
                c_row[32 + k] = (float)std::cos(angle);
                s_row[32 + k] = (float)std::sin(angle);
            }
            // Axis 3: l
            std::memcpy(c_row + 48, l_cos, sizeof(l_cos));
            std::memcpy(s_row + 48, l_sin, sizeof(l_sin));
        }
    }
}

ncnn::Mat concat_rope_seq(const std::vector<ncnn::Mat>& mats)
{
    int total_h = 0;
    int w = 64;
    for (const auto& m : mats)
    {
        if (m.empty()) continue;
        w = m.w;
        total_h += m.h;
    }
    ncnn::Mat out(w, total_h);
    int row_offset = 0;
    for (const auto& m : mats)
    {
        if (m.empty()) continue;
        std::memcpy(out.row(row_offset), (const float*)m, (size_t)w * (size_t)m.h * sizeof(float));
        row_offset += m.h;
    }
    return out;
}

} // namespace flux3
