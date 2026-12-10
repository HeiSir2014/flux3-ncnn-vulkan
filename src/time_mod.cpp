#include "time_mod.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace flux3 {

static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float silu_f32(float x)
{
    return x / (1.0f + std::exp(-x));
}

/// Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
static void sinusoidal_timestep_embed(float t_scaled, int num_channels, std::vector<float>& out)
{
    const int half = num_channels / 2;
    out.resize(num_channels);
    const double max_period = 10000.0;
    const double log_max = std::log(max_period);
    for (int i = 0; i < half; ++i)
    {
        const double exponent = -log_max * (double)i / (double)half;
        const double angle = (double)t_scaled * std::exp(exponent);
        // flip_sin_to_cos = True -> [cos, sin]
        out[i] = (float)std::cos(angle);
        out[half + i] = (float)std::sin(angle);
    }
}

static void matvec_bf16(const std::vector<uint16_t>& w, int out_dim, int in_dim, const float* x, float* y)
{
    const unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = (out_dim >= 1024 && hw > 1) ? (int)std::min<unsigned>(hw, 8u) : 1;
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r)
        {
            const uint16_t* row = w.data() + (size_t)r * (size_t)in_dim;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int c = 0;
            for (; c + 3 < in_dim; c += 4)
            {
                acc0 += bf16_to_f32(row[c + 0]) * x[c + 0];
                acc1 += bf16_to_f32(row[c + 1]) * x[c + 1];
                acc2 += bf16_to_f32(row[c + 2]) * x[c + 2];
                acc3 += bf16_to_f32(row[c + 3]) * x[c + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; c < in_dim; ++c)
                acc += bf16_to_f32(row[c]) * x[c];
            y[r] = acc;
        }
    };
    if (nthreads <= 1)
    {
        worker(0, out_dim);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nthreads - 1);
    const int chunk = (out_dim + nthreads - 1) / nthreads;
    for (int t = 1; t < nthreads; ++t)
    {
        int r0 = t * chunk;
        int r1 = std::min(r0 + chunk, out_dim);
        if (r0 < r1)
            pool.emplace_back(worker, r0, r1);
    }
    worker(0, std::min(chunk, out_dim));
    for (auto& th : pool)
        th.join();
}

static void matmat_bf16(
    const std::vector<uint16_t>& w,
    int out_dim,
    int in_dim,
    int batch,
    const float* x_batch, // [batch, in_dim]
    float* y_batch        // [batch, out_dim]
)
{
    // Transpose x_batch -> x_t[in_dim, batch] so the inner batch loop is contiguous and vectorizes cleanly.
    std::vector<float> x_t((size_t)in_dim * (size_t)batch);
    for (int c = 0; c < in_dim; ++c)
    {
        float* dst = x_t.data() + (size_t)c * (size_t)batch;
        for (int b = 0; b < batch; ++b)
            dst[b] = x_batch[(size_t)b * (size_t)in_dim + c];
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = (out_dim >= 1024 && hw > 1) ? (int)std::min<unsigned>(hw, 8u) : 1;
    auto worker = [&](int r0, int r1) {
        if (batch <= 16)
        {
            for (int r = r0; r < r1; ++r)
            {
                const uint16_t* row = w.data() + (size_t)r * (size_t)in_dim;
                float acc[16] = {};
                for (int c = 0; c < in_dim; ++c)
                {
                    const float wv = bf16_to_f32(row[c]);
                    const float* xc = x_t.data() + (size_t)c * (size_t)batch;
                    for (int b = 0; b < batch; ++b)
                        acc[b] += wv * xc[b];
                }
                for (int b = 0; b < batch; ++b)
                    y_batch[(size_t)b * (size_t)out_dim + r] = acc[b];
            }
            return;
        }
        std::vector<float> acc(batch);
        for (int r = r0; r < r1; ++r)
        {
            const uint16_t* row = w.data() + (size_t)r * (size_t)in_dim;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int c = 0; c < in_dim; ++c)
            {
                const float wv = bf16_to_f32(row[c]);
                const float* xc = x_t.data() + (size_t)c * (size_t)batch;
                for (int b = 0; b < batch; ++b)
                    acc[b] += wv * xc[b];
            }
            for (int b = 0; b < batch; ++b)
                y_batch[(size_t)b * (size_t)out_dim + r] = acc[b];
        }
    };
    if (nthreads <= 1)
    {
        worker(0, out_dim);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nthreads - 1);
    const int chunk = (out_dim + nthreads - 1) / nthreads;
    for (int t = 1; t < nthreads; ++t)
    {
        int r0 = t * chunk;
        int r1 = std::min(r0 + chunk, out_dim);
        if (r0 < r1)
            pool.emplace_back(worker, r0, r1);
    }
    worker(0, std::min(chunk, out_dim));
    for (auto& th : pool)
        th.join();
}

static void split_stream_mod(const float* raw, int dim, StreamMod& m)
{
    m.shift.create(dim, 1);
    m.scale1.create(dim, 1);
    m.gate.create(dim, 1);
    float* sh = m.shift;
    float* sc = m.scale1;
    float* gt = m.gate;
    for (int i = 0; i < dim; ++i)
    {
        sh[i] = raw[i];
        sc[i] = 1.0f + raw[dim + i];
        gt[i] = raw[2 * dim + i];
    }
}

static void split_stream_mod(const std::vector<float>& raw, int dim, StreamMod& m)
{
    split_stream_mod(raw.data(), dim, m);
}

bool TimeModulator::load(const std::string& path, std::string& err)
{
    unload();
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp)
    {
        err = "failed to open " + path;
        return false;
    }

    char magic[4] = {};
    uint32_t header[4] = {};
    if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "F3TM", 4) != 0 ||
        std::fread(header, sizeof(uint32_t), 4, fp) != 4)
    {
        std::fclose(fp);
        err = "invalid F3TM header in " + path;
        return false;
    }

    dim_ = (int)header[1];
    time_ch_ = (int)header[2];
    flow_map_ = header[3] != 0;

    auto read_mat = [&](std::vector<uint16_t>& dst, size_t count) -> bool {
        dst.resize(count);
        return std::fread(dst.data(), sizeof(uint16_t), count, fp) == count;
    };

    const size_t d = (size_t)dim_;
    const size_t tc = (size_t)time_ch_;
    bool ok = read_mat(t_lin1_, d * tc) && read_mat(t_lin2_, d * d);
    if (ok && flow_map_)
        ok = read_mat(tgt_lin1_, d * tc) && read_mat(tgt_lin2_, d * d);
    if (ok)
    {
        ok = read_mat(early_img_, 3 * d * d) &&
             read_mat(early_cond_, 3 * d * d) &&
             read_mat(early_txt_, 3 * d * d) &&
             read_mat(single_img_, 3 * d * d) &&
             read_mat(single_cond_, 3 * d * d) &&
             read_mat(single_txt_, 3 * d * d) &&
             read_mat(norm_out_, 2 * d * d);
    }
    std::fclose(fp);
    if (!ok)
    {
        unload();
        err = "truncated F3TM file: " + path;
        return false;
    }
    loaded_ = true;
    return true;
}

void TimeModulator::unload()
{
    loaded_ = false;
    t_lin1_.clear(); t_lin1_.shrink_to_fit();
    t_lin2_.clear(); t_lin2_.shrink_to_fit();
    tgt_lin1_.clear(); tgt_lin1_.shrink_to_fit();
    tgt_lin2_.clear(); tgt_lin2_.shrink_to_fit();
    early_img_.clear(); early_img_.shrink_to_fit();
    early_cond_.clear(); early_cond_.shrink_to_fit();
    early_txt_.clear(); early_txt_.shrink_to_fit();
    single_img_.clear(); single_img_.shrink_to_fit();
    single_cond_.clear(); single_cond_.shrink_to_fit();
    single_txt_.clear(); single_txt_.shrink_to_fit();
    norm_out_.clear(); norm_out_.shrink_to_fit();
}

void TimeModulator::compute(float timestep, float target_timestep, bool has_cond, StepModulations& out) const
{
    std::vector<float> t_proj, h1(dim_), img_temb(dim_), zero_temb(dim_);

    // image_temb = timestep_embedder(time_proj(timestep * 1000))
    sinusoidal_timestep_embed(timestep * 1000.0f, time_ch_, t_proj);
    matvec_bf16(t_lin1_, dim_, time_ch_, t_proj.data(), h1.data());
    for (int i = 0; i < dim_; ++i) h1[i] = silu_f32(h1[i]);
    matvec_bf16(t_lin2_, dim_, dim_, h1.data(), img_temb.data());

    // zero_temb = timestep_embedder(time_proj(0))
    sinusoidal_timestep_embed(0.0f, time_ch_, t_proj);
    matvec_bf16(t_lin1_, dim_, time_ch_, t_proj.data(), h1.data());
    for (int i = 0; i < dim_; ++i) h1[i] = silu_f32(h1[i]);
    matvec_bf16(t_lin2_, dim_, dim_, h1.data(), zero_temb.data());

    if (flow_map_)
    {
        std::vector<float> tgt_temb(dim_);
        sinusoidal_timestep_embed(target_timestep * 1000.0f, time_ch_, t_proj);
        matvec_bf16(tgt_lin1_, dim_, time_ch_, t_proj.data(), h1.data());
        for (int i = 0; i < dim_; ++i) h1[i] = silu_f32(h1[i]);
        matvec_bf16(tgt_lin2_, dim_, dim_, h1.data(), tgt_temb.data());
        for (int i = 0; i < dim_; ++i)
        {
            img_temb[i] += tgt_temb[i];
            zero_temb[i] += tgt_temb[i];
        }
    }

    std::vector<float> img_act(dim_), zero_act(dim_);
    for (int i = 0; i < dim_; ++i)
    {
        img_act[i] = silu_f32(img_temb[i]);
        zero_act[i] = silu_f32(zero_temb[i]);
    }

    std::vector<float> mod_buf(3 * dim_);

    matvec_bf16(early_txt_, 3 * dim_, dim_, zero_act.data(), mod_buf.data());
    split_stream_mod(mod_buf, dim_, out.early_txt);

    matvec_bf16(single_txt_, 3 * dim_, dim_, zero_act.data(), mod_buf.data());
    split_stream_mod(mod_buf, dim_, out.single_txt);

    matvec_bf16(early_img_, 3 * dim_, dim_, img_act.data(), mod_buf.data());
    split_stream_mod(mod_buf, dim_, out.early_img);

    matvec_bf16(single_img_, 3 * dim_, dim_, img_act.data(), mod_buf.data());
    split_stream_mod(mod_buf, dim_, out.single_img);

    if (has_cond)
    {
        matvec_bf16(early_cond_, 3 * dim_, dim_, zero_act.data(), mod_buf.data());
        split_stream_mod(mod_buf, dim_, out.early_cond);

        matvec_bf16(single_cond_, 3 * dim_, dim_, zero_act.data(), mod_buf.data());
        split_stream_mod(mod_buf, dim_, out.single_cond);
    }

    // norm_out: Flux3AdaLayerNorm chunks (scale, shift) in that order!
    std::vector<float> out_buf(2 * dim_);
    matvec_bf16(norm_out_, 2 * dim_, dim_, img_act.data(), out_buf.data());
    out.out_scale1.create(dim_, 1);
    out.out_shift.create(dim_, 1);
    float* osc = out.out_scale1;
    float* osh = out.out_shift;
    for (int i = 0; i < dim_; ++i)
    {
        osc[i] = 1.0f + out_buf[i];
        osh[i] = out_buf[dim_ + i];
    }
}

void TimeModulator::compute_all(const std::vector<float>& sigmas, bool has_cond, std::vector<StepModulations>& out_all) const
{
    const int steps = (sigmas.size() > 1) ? (int)(sigmas.size() - 1) : 0;
    out_all.resize(steps);
    if (steps == 0)
        return;

    // 1. Batched timestep_embedder for all `steps` + 1 extra slot for zero_temb (t=0)
    const int B1 = steps + 1;
    std::vector<float> t_projs((size_t)B1 * time_ch_);
    std::vector<float> t_proj_tmp;
    for (int s = 0; s < steps; ++s)
    {
        sinusoidal_timestep_embed(sigmas[s] * 1000.0f, time_ch_, t_proj_tmp);
        std::memcpy(t_projs.data() + (size_t)s * time_ch_, t_proj_tmp.data(), (size_t)time_ch_ * sizeof(float));
    }
    sinusoidal_timestep_embed(0.0f, time_ch_, t_proj_tmp);
    std::memcpy(t_projs.data() + (size_t)steps * time_ch_, t_proj_tmp.data(), (size_t)time_ch_ * sizeof(float));

    std::vector<float> h1((size_t)B1 * dim_);
    std::vector<float> temb_all((size_t)B1 * dim_);
    matmat_bf16(t_lin1_, dim_, time_ch_, B1, t_projs.data(), h1.data());
    for (float& v : h1) v = silu_f32(v);
    matmat_bf16(t_lin2_, dim_, dim_, B1, h1.data(), temb_all.data());

    const float* zero_base = temb_all.data() + (size_t)steps * dim_;
    std::vector<float> img_act((size_t)steps * dim_);
    std::vector<float> zero_act((size_t)steps * dim_);

    if (flow_map_)
    {
        std::vector<float> tgt_projs((size_t)steps * time_ch_);
        for (int s = 0; s < steps; ++s)
        {
            sinusoidal_timestep_embed(sigmas[s + 1] * 1000.0f, time_ch_, t_proj_tmp);
            std::memcpy(tgt_projs.data() + (size_t)s * time_ch_, t_proj_tmp.data(), (size_t)time_ch_ * sizeof(float));
        }
        std::vector<float> tgt_h1((size_t)steps * dim_);
        std::vector<float> tgt_temb((size_t)steps * dim_);
        matmat_bf16(tgt_lin1_, dim_, time_ch_, steps, tgt_projs.data(), tgt_h1.data());
        for (float& v : tgt_h1) v = silu_f32(v);
        matmat_bf16(tgt_lin2_, dim_, dim_, steps, tgt_h1.data(), tgt_temb.data());

        for (int s = 0; s < steps; ++s)
        {
            const float* im = temb_all.data() + (size_t)s * dim_;
            const float* tg = tgt_temb.data() + (size_t)s * dim_;
            float* ia = img_act.data() + (size_t)s * dim_;
            float* za = zero_act.data() + (size_t)s * dim_;
            for (int i = 0; i < dim_; ++i)
            {
                ia[i] = silu_f32(im[i] + tg[i]);
                za[i] = silu_f32(zero_base[i] + tg[i]);
            }
        }
    }
    else
    {
        for (int s = 0; s < steps; ++s)
        {
            const float* im = temb_all.data() + (size_t)s * dim_;
            float* ia = img_act.data() + (size_t)s * dim_;
            float* za = zero_act.data() + (size_t)s * dim_;
            for (int i = 0; i < dim_; ++i)
            {
                ia[i] = silu_f32(im[i]);
                za[i] = silu_f32(zero_base[i]);
            }
        }
    }

    // 2. Single-pass batched projections for all modulation tables
    std::vector<float> mod_buf((size_t)steps * 3 * dim_);

    matmat_bf16(early_txt_, 3 * dim_, dim_, steps, zero_act.data(), mod_buf.data());
    for (int s = 0; s < steps; ++s)
        split_stream_mod(mod_buf.data() + (size_t)s * 3 * dim_, dim_, out_all[s].early_txt);

    matmat_bf16(single_txt_, 3 * dim_, dim_, steps, zero_act.data(), mod_buf.data());
    for (int s = 0; s < steps; ++s)
        split_stream_mod(mod_buf.data() + (size_t)s * 3 * dim_, dim_, out_all[s].single_txt);

    matmat_bf16(early_img_, 3 * dim_, dim_, steps, img_act.data(), mod_buf.data());
    for (int s = 0; s < steps; ++s)
        split_stream_mod(mod_buf.data() + (size_t)s * 3 * dim_, dim_, out_all[s].early_img);

    matmat_bf16(single_img_, 3 * dim_, dim_, steps, img_act.data(), mod_buf.data());
    for (int s = 0; s < steps; ++s)
        split_stream_mod(mod_buf.data() + (size_t)s * 3 * dim_, dim_, out_all[s].single_img);

    if (has_cond)
    {
        matmat_bf16(early_cond_, 3 * dim_, dim_, steps, zero_act.data(), mod_buf.data());
        for (int s = 0; s < steps; ++s)
            split_stream_mod(mod_buf.data() + (size_t)s * 3 * dim_, dim_, out_all[s].early_cond);

        matmat_bf16(single_cond_, 3 * dim_, dim_, steps, zero_act.data(), mod_buf.data());
        for (int s = 0; s < steps; ++s)
            split_stream_mod(mod_buf.data() + (size_t)s * 3 * dim_, dim_, out_all[s].single_cond);
    }

    std::vector<float> out_buf((size_t)steps * 2 * dim_);
    matmat_bf16(norm_out_, 2 * dim_, dim_, steps, img_act.data(), out_buf.data());
    for (int s = 0; s < steps; ++s)
    {
        const float* ob = out_buf.data() + (size_t)s * 2 * dim_;
        out_all[s].out_scale1.create(dim_, 1);
        out_all[s].out_shift.create(dim_, 1);
        float* osc = out_all[s].out_scale1;
        float* osh = out_all[s].out_shift;
        for (int i = 0; i < dim_; ++i)
        {
            osc[i] = 1.0f + ob[i];
            osh[i] = ob[dim_ + i];
        }
    }
}

} // namespace flux3
