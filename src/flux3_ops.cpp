#include "flux3_ops.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace flux3 {

#if NCNN_VULKAN

static int compile_flux3_spirv_cached(const char* src, const ncnn::Option& opt, std::vector<uint32_t>& spirv)
{
    uint32_t flags = 0;
    if (opt.use_fp16_packed) flags |= (1u << 0);
    if (opt.use_fp16_storage) flags |= (1u << 1);
    if (opt.use_fp16_arithmetic) flags |= (1u << 2);
    if (opt.use_bf16_packed) flags |= (1u << 3);
    if (opt.use_bf16_storage) flags |= (1u << 4);
    if (opt.use_cooperative_matrix) flags |= (1u << 5);

    std::string key;
    key.append(reinterpret_cast<const char*>(&flags), sizeof(flags));
    key.append(src);

    static std::mutex s_mu;
    static std::unordered_map<std::string, std::vector<uint32_t>> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto it = s_cache.find(key);
        if (it != s_cache.end())
        {
            spirv = it->second;
            return 0;
        }
    }
    int ret = ncnn::compile_spirv_module(src, opt, spirv);
    if (ret == 0 && !spirv.empty())
    {
        std::lock_guard<std::mutex> lk(s_mu);
        s_cache.emplace(std::move(key), spirv);
    }
    return ret;
}

static const char* k_flux3_adaln_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer mod_blob { sfp mod_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfp y_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S;
    int seq_txt;
    int seq_txt_img;
    float eps;
} p;

shared float s_buf[256];

void main()
{
    const int r = int(gl_WorkGroupID.x);
    const int tid = int(gl_LocalInvocationID.x);
    if (r >= p.S)
        return;

    const int row_base = r * p.D;

    float sum = 0.0;
    for (int c = tid; c < p.D; c += 256)
        sum += float(buffer_ld1(x_data, row_base + c));
    s_buf[tid] = sum;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s_buf[tid] += s_buf[tid + stride];
        barrier();
    }
    const float mean = s_buf[0] / float(p.D);
    barrier();

    float vsum = 0.0;
    for (int c = tid; c < p.D; c += 256)
    {
        float d = float(buffer_ld1(x_data, row_base + c)) - mean;
        vsum += d * d;
    }
    s_buf[tid] = vsum;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s_buf[tid] += s_buf[tid + stride];
        barrier();
    }
    const float inv_std = inversesqrt(s_buf[0] / float(p.D) + p.eps);

    const int mode = (r < p.seq_txt) ? 0 : ((r < p.seq_txt_img) ? 1 : 2);
    const int sh_base = (mode * 3 + 0) * p.D;
    const int sc_base = (mode * 3 + 1) * p.D;

    for (int c = tid; c < p.D; c += 256)
    {
        float x = float(buffer_ld1(x_data, row_base + c));
        float sh = float(buffer_ld1(mod_data, sh_base + c));
        float sc1 = float(buffer_ld1(mod_data, sc_base + c));
        float y = ((x - mean) * inv_std) * sc1 + sh;
        buffer_st1(y_data, row_base + c, afp(y));
    }
}
)GLSL";

static const char* k_flux3_adaln_pack4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 1) readonly buffer mod_blob { sfp mod_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfpvec4 y_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S4;
    int seq_txt;
    int seq_txt_img;
    float eps;
} p;

shared vec4 s_buf[256];

void main()
{
    const int r4 = int(gl_WorkGroupID.x);
    const int tid = int(gl_LocalInvocationID.x);
    if (r4 >= p.S4)
        return;

    const int row_base = r4 * p.D;

    if (p.D == 3072)
    {
        vec4 xv[12];
        vec4 sum = vec4(0.0);
        for (int i = 0; i < 12; ++i)
        {
            vec4 v = vec4(buffer_ld4(x_data, row_base + tid + i * 256));
            xv[i] = v;
            sum += v;
        }
        s_buf[tid] = sum;
        barrier();
        for (int stride = 128; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                s_buf[tid] += s_buf[tid + stride];
            barrier();
        }
        const vec4 mean = s_buf[0] * (1.0 / 3072.0);
        barrier();

        vec4 vsum = vec4(0.0);
        for (int i = 0; i < 12; ++i)
        {
            vec4 d = xv[i] - mean;
            xv[i] = d;
            vsum += d * d;
        }
        s_buf[tid] = vsum;
        barrier();
        for (int stride = 128; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                s_buf[tid] += s_buf[tid + stride];
            barrier();
        }
        const vec4 inv_std = inversesqrt(s_buf[0] * (1.0 / 3072.0) + vec4(p.eps));

        const int r0 = r4 * 4;
        const int m0 = (r0 + 0 < p.seq_txt) ? 0 : ((r0 + 0 < p.seq_txt_img) ? 1 : 2);
        const int m3 = (r0 + 3 < p.seq_txt) ? 0 : ((r0 + 3 < p.seq_txt_img) ? 1 : 2);

        if (m0 == m3)
        {
            const int sh_base = (m0 * 3 + 0) * 3072;
            const int sc_base = (m0 * 3 + 1) * 3072;
            for (int i = 0; i < 12; ++i)
            {
                const int c = tid + i * 256;
                float sh = float(buffer_ld1(mod_data, sh_base + c));
                float sc1 = float(buffer_ld1(mod_data, sc_base + c));
                buffer_st4(y_data, row_base + c, afpvec4((xv[i] * inv_std) * sc1 + sh));
            }
        }
        else
        {
            const int m1 = (r0 + 1 < p.seq_txt) ? 0 : ((r0 + 1 < p.seq_txt_img) ? 1 : 2);
            const int m2 = (r0 + 2 < p.seq_txt) ? 0 : ((r0 + 2 < p.seq_txt_img) ? 1 : 2);
            for (int i = 0; i < 12; ++i)
            {
                const int c = tid + i * 256;
                vec4 sh = vec4(
                    float(buffer_ld1(mod_data, (m0 * 3 + 0) * 3072 + c)),
                    float(buffer_ld1(mod_data, (m1 * 3 + 0) * 3072 + c)),
                    float(buffer_ld1(mod_data, (m2 * 3 + 0) * 3072 + c)),
                    float(buffer_ld1(mod_data, (m3 * 3 + 0) * 3072 + c))
                );
                vec4 sc1 = vec4(
                    float(buffer_ld1(mod_data, (m0 * 3 + 1) * 3072 + c)),
                    float(buffer_ld1(mod_data, (m1 * 3 + 1) * 3072 + c)),
                    float(buffer_ld1(mod_data, (m2 * 3 + 1) * 3072 + c)),
                    float(buffer_ld1(mod_data, (m3 * 3 + 1) * 3072 + c))
                );
                buffer_st4(y_data, row_base + c, afpvec4((xv[i] * inv_std) * sc1 + sh));
            }
        }
        return;
    }

    vec4 sum = vec4(0.0);
    for (int c = tid; c < p.D; c += 256)
        sum += vec4(buffer_ld4(x_data, row_base + c));
    s_buf[tid] = sum;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s_buf[tid] += s_buf[tid + stride];
        barrier();
    }
    const vec4 mean = s_buf[0] / float(p.D);
    barrier();

    vec4 vsum = vec4(0.0);
    for (int c = tid; c < p.D; c += 256)
    {
        vec4 d = vec4(buffer_ld4(x_data, row_base + c)) - mean;
        vsum += d * d;
    }
    s_buf[tid] = vsum;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s_buf[tid] += s_buf[tid + stride];
        barrier();
    }
    const vec4 inv_std = inversesqrt(s_buf[0] / float(p.D) + vec4(p.eps));

    const int r0 = r4 * 4;
    const int m0 = (r0 + 0 < p.seq_txt) ? 0 : ((r0 + 0 < p.seq_txt_img) ? 1 : 2);
    const int m3 = (r0 + 3 < p.seq_txt) ? 0 : ((r0 + 3 < p.seq_txt_img) ? 1 : 2);

    if (m0 == m3)
    {
        const int sh_base = (m0 * 3 + 0) * p.D;
        const int sc_base = (m0 * 3 + 1) * p.D;
        for (int c = tid; c < p.D; c += 256)
        {
            vec4 x = vec4(buffer_ld4(x_data, row_base + c));
            float sh = float(buffer_ld1(mod_data, sh_base + c));
            float sc1 = float(buffer_ld1(mod_data, sc_base + c));
            vec4 y = ((x - mean) * inv_std) * sc1 + sh;
            buffer_st4(y_data, row_base + c, afpvec4(y));
        }
    }
    else
    {
        const int m1 = (r0 + 1 < p.seq_txt) ? 0 : ((r0 + 1 < p.seq_txt_img) ? 1 : 2);
        const int m2 = (r0 + 2 < p.seq_txt) ? 0 : ((r0 + 2 < p.seq_txt_img) ? 1 : 2);
        for (int c = tid; c < p.D; c += 256)
        {
            vec4 x = vec4(buffer_ld4(x_data, row_base + c));
            vec4 sh = vec4(
                float(buffer_ld1(mod_data, (m0 * 3 + 0) * p.D + c)),
                float(buffer_ld1(mod_data, (m1 * 3 + 0) * p.D + c)),
                float(buffer_ld1(mod_data, (m2 * 3 + 0) * p.D + c)),
                float(buffer_ld1(mod_data, (m3 * 3 + 0) * p.D + c))
            );
            vec4 sc1 = vec4(
                float(buffer_ld1(mod_data, (m0 * 3 + 1) * p.D + c)),
                float(buffer_ld1(mod_data, (m1 * 3 + 1) * p.D + c)),
                float(buffer_ld1(mod_data, (m2 * 3 + 1) * p.D + c)),
                float(buffer_ld1(mod_data, (m3 * 3 + 1) * p.D + c))
            );
            vec4 y = ((x - mean) * inv_std) * sc1 + sh;
            buffer_st4(y_data, row_base + c, afpvec4(y));
        }
    }
}
)GLSL";

static const char* k_flux3_gate_add_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 1) readonly buffer attn_blob { sfp attn_data[]; };
layout (binding = 2) readonly buffer ff_blob { sfp ff_data[]; };
layout (binding = 3) readonly buffer mod_blob { sfp mod_data[]; };
layout (binding = 4) writeonly buffer y_blob { sfp y_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S;
    int seq_txt;
    int seq_txt_img;
} p;

void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r = int(gl_GlobalInvocationID.y);
    if (c >= p.D || r >= p.S)
        return;

    const int mode = (r < p.seq_txt) ? 0 : ((r < p.seq_txt_img) ? 1 : 2);
    const int idx = r * p.D + c;
    const float x = float(buffer_ld1(x_data, idx));
    const float a = float(buffer_ld1(attn_data, idx));
    const float f = float(buffer_ld1(ff_data, idx));
    const float g = float(buffer_ld1(mod_data, (mode * 3 + 2) * p.D + c));
    buffer_st1(y_data, idx, afp(x + g * (a + f)));
}
)GLSL";

static const char* k_flux3_gate_add_pack4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 1) readonly buffer attn_blob { sfpvec4 attn_data[]; };
layout (binding = 2) readonly buffer ff_blob { sfpvec4 ff_data[]; };
layout (binding = 3) readonly buffer mod_blob { sfp mod_data[]; };
layout (binding = 4) writeonly buffer y_blob { sfpvec4 y_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int S4;
    int seq_txt;
    int seq_txt_img;
} p;

void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r4 = int(gl_GlobalInvocationID.y);
    if (c >= p.D || r4 >= p.S4)
        return;

    const int idx = r4 * p.D + c;
    const vec4 x = vec4(buffer_ld4(x_data, idx));
    const vec4 a = vec4(buffer_ld4(attn_data, idx));
    const vec4 f = vec4(buffer_ld4(ff_data, idx));

    const int r0 = r4 * 4;
    const int m0 = (r0 + 0 < p.seq_txt) ? 0 : ((r0 + 0 < p.seq_txt_img) ? 1 : 2);
    const int m3 = (r0 + 3 < p.seq_txt) ? 0 : ((r0 + 3 < p.seq_txt_img) ? 1 : 2);
    if (m0 == m3)
    {
        const float g = float(buffer_ld1(mod_data, (m0 * 3 + 2) * p.D + c));
        buffer_st4(y_data, idx, afpvec4(x + g * (a + f)));
    }
    else
    {
        const int m1 = (r0 + 1 < p.seq_txt) ? 0 : ((r0 + 1 < p.seq_txt_img) ? 1 : 2);
        const int m2 = (r0 + 2 < p.seq_txt) ? 0 : ((r0 + 2 < p.seq_txt_img) ? 1 : 2);
        const vec4 g = vec4(
            float(buffer_ld1(mod_data, (m0 * 3 + 2) * p.D + c)),
            float(buffer_ld1(mod_data, (m1 * 3 + 2) * p.D + c)),
            float(buffer_ld1(mod_data, (m2 * 3 + 2) * p.D + c)),
            float(buffer_ld1(mod_data, (m3 * 3 + 2) * p.D + c))
        );
        buffer_st4(y_data, idx, afpvec4(x + g * (a + f)));
    }
}
)GLSL";

static const char* k_flux3_swiglu_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer gate_blob { sfp gate_data[]; };
layout (binding = 1) readonly buffer val_blob { sfp val_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfp y_data[]; };

layout (push_constant) uniform parameter
{
    int total;
} p;

void main()
{
    const int idx = int(gl_GlobalInvocationID.x);
    if (idx >= p.total)
        return;

    const float g = float(buffer_ld1(gate_data, idx));
    const float v = float(buffer_ld1(val_data, idx));
    const float act = g / (1.0 + exp(-g));
    buffer_st1(y_data, idx, afp(act * v));
}
)GLSL";

static const char* k_flux3_swiglu_pack4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer gate_blob { sfpvec4 gate_data[]; };
layout (binding = 1) readonly buffer val_blob { sfpvec4 val_data[]; };
layout (binding = 2) writeonly buffer y_blob { sfpvec4 y_data[]; };

layout (push_constant) uniform parameter
{
    int total;
} p;

void main()
{
    const int idx = int(gl_GlobalInvocationID.x);
    if (idx >= p.total)
        return;

    const vec4 g = vec4(buffer_ld4(gate_data, idx));
    const vec4 v = vec4(buffer_ld4(val_data, idx));
    const vec4 act = g / (vec4(1.0) + exp(-g));
    buffer_st4(y_data, idx, afpvec4(act * v));
}
)GLSL";

static const char* k_flux3_qkv_rope_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer qkv_blob { sfpvec4 qkv_data[]; };
layout (binding = 1) readonly buffer cos_blob { sfpvec4 cos_data[]; };
layout (binding = 2) readonly buffer sin_blob { sfpvec4 sin_data[]; };
layout (binding = 3) readonly buffer qg_blob { float qg_data[]; };
layout (binding = 4) readonly buffer kg_blob { float kg_data[]; };
layout (binding = 5) writeonly buffer q_out_blob { sfp q_out[]; };
layout (binding = 6) writeonly buffer k_out_blob { sfp k_out[]; };
layout (binding = 7) writeonly buffer v_out_blob { sfp v_out[]; };

layout (push_constant) uniform parameter
{
    int S4;
    int total_w;
    int q_cstep;
    int k_cstep;
    int v_cstep;
    float eps;
} p;

shared vec4 s_rms[64];

void main()
{
    const int head = int(gl_WorkGroupID.x);
    const int r4 = int(gl_WorkGroupID.y);
    const int k = int(gl_LocalInvocationID.x); // 0..63
    if (head >= 24 || r4 >= p.S4)
        return;

    const int d0 = k * 2;
    const int d1 = d0 + 1;
    const int row_base = r4 * p.total_w;
    const int h_off = head * 128;

    const vec4 cv = vec4(buffer_ld4(cos_data, r4 * 64 + k));
    const vec4 sv = vec4(buffer_ld4(sin_data, r4 * 64 + k));
    const int r0 = r4 * 4;

    // 1. Q: RMSNorm + q_gamma + interleaved RoPE -> [128, S, 24]
    vec4 q0 = vec4(buffer_ld4(qkv_data, row_base + h_off + d0));
    vec4 q1 = vec4(buffer_ld4(qkv_data, row_base + h_off + d1));
    s_rms[k] = q0 * q0 + q1 * q1;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (k < stride)
            s_rms[k] += s_rms[k + stride];
        barrier();
    }
    const vec4 q_inv = inversesqrt(s_rms[0] * (1.0 / 128.0) + vec4(p.eps));
    q0 = q0 * q_inv * qg_data[d0];
    q1 = q1 * q_inv * qg_data[d1];
    const vec4 qr0 = q0 * cv - q1 * sv;
    const vec4 qr1 = q0 * sv + q1 * cv;
    const int q_base = head * p.q_cstep + r0 * 128 + d0;
    buffer_st1(q_out, q_base + 0 * 128 + 0, afp(qr0.x));
    buffer_st1(q_out, q_base + 0 * 128 + 1, afp(qr1.x));
    buffer_st1(q_out, q_base + 1 * 128 + 0, afp(qr0.y));
    buffer_st1(q_out, q_base + 1 * 128 + 1, afp(qr1.y));
    buffer_st1(q_out, q_base + 2 * 128 + 0, afp(qr0.z));
    buffer_st1(q_out, q_base + 2 * 128 + 1, afp(qr1.z));
    buffer_st1(q_out, q_base + 3 * 128 + 0, afp(qr0.w));
    buffer_st1(q_out, q_base + 3 * 128 + 1, afp(qr1.w));
    barrier();

    // 2. K: RMSNorm + k_gamma + interleaved RoPE -> [128, S, 24]
    vec4 k0 = vec4(buffer_ld4(qkv_data, row_base + 3072 + h_off + d0));
    vec4 k1 = vec4(buffer_ld4(qkv_data, row_base + 3072 + h_off + d1));
    s_rms[k] = k0 * k0 + k1 * k1;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (k < stride)
            s_rms[k] += s_rms[k + stride];
        barrier();
    }
    const vec4 k_inv = inversesqrt(s_rms[0] * (1.0 / 128.0) + vec4(p.eps));
    k0 = k0 * k_inv * kg_data[d0];
    k1 = k1 * k_inv * kg_data[d1];
    const vec4 kr0 = k0 * cv - k1 * sv;
    const vec4 kr1 = k0 * sv + k1 * cv;
    const int k_base = head * p.k_cstep + r0 * 128 + d0;
    buffer_st1(k_out, k_base + 0 * 128 + 0, afp(kr0.x));
    buffer_st1(k_out, k_base + 0 * 128 + 1, afp(kr1.x));
    buffer_st1(k_out, k_base + 1 * 128 + 0, afp(kr0.y));
    buffer_st1(k_out, k_base + 1 * 128 + 1, afp(kr1.y));
    buffer_st1(k_out, k_base + 2 * 128 + 0, afp(kr0.z));
    buffer_st1(k_out, k_base + 2 * 128 + 1, afp(kr1.z));
    buffer_st1(k_out, k_base + 3 * 128 + 0, afp(kr0.w));
    buffer_st1(k_out, k_base + 3 * 128 + 1, afp(kr1.w));

    // 3. V: direct permute unpack -> [128, S, 24]
    const vec4 v0 = vec4(buffer_ld4(qkv_data, row_base + 6144 + h_off + d0));
    const vec4 v1 = vec4(buffer_ld4(qkv_data, row_base + 6144 + h_off + d1));
    const int v_base = head * p.v_cstep + r0 * 128 + d0;
    buffer_st1(v_out, v_base + 0 * 128 + 0, afp(v0.x));
    buffer_st1(v_out, v_base + 0 * 128 + 1, afp(v1.x));
    buffer_st1(v_out, v_base + 1 * 128 + 0, afp(v0.y));
    buffer_st1(v_out, v_base + 1 * 128 + 1, afp(v1.y));
    buffer_st1(v_out, v_base + 2 * 128 + 0, afp(v0.z));
    buffer_st1(v_out, v_base + 2 * 128 + 1, afp(v1.z));
    buffer_st1(v_out, v_base + 3 * 128 + 0, afp(v0.w));
    buffer_st1(v_out, v_base + 3 * 128 + 1, afp(v1.w));
}
)GLSL";

static const char* k_flux3_qkv_rope_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer qkv_blob { sfp qkv_data[]; };
layout (binding = 1) readonly buffer cos_blob { sfp cos_data[]; };
layout (binding = 2) readonly buffer sin_blob { sfp sin_data[]; };
layout (binding = 3) readonly buffer qg_blob { float qg_data[]; };
layout (binding = 4) readonly buffer kg_blob { float kg_data[]; };
layout (binding = 5) writeonly buffer q_out_blob { sfp q_out[]; };
layout (binding = 6) writeonly buffer k_out_blob { sfp k_out[]; };
layout (binding = 7) writeonly buffer v_out_blob { sfp v_out[]; };

layout (push_constant) uniform parameter
{
    int S;
    int total_w;
    int q_cstep;
    int k_cstep;
    int v_cstep;
    float eps;
} p;

shared float s_rms[64];

void main()
{
    const int head = int(gl_WorkGroupID.x);
    const int r = int(gl_WorkGroupID.y);
    const int k = int(gl_LocalInvocationID.x);
    if (head >= 24 || r >= p.S)
        return;

    const int d0 = k * 2;
    const int d1 = d0 + 1;
    const int row_base = r * p.total_w;
    const int h_off = head * 128;

    const float cv = float(buffer_ld1(cos_data, r * 64 + k));
    const float sv = float(buffer_ld1(sin_data, r * 64 + k));

    float q0 = float(buffer_ld1(qkv_data, row_base + h_off + d0));
    float q1 = float(buffer_ld1(qkv_data, row_base + h_off + d1));
    s_rms[k] = q0 * q0 + q1 * q1;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (k < stride)
            s_rms[k] += s_rms[k + stride];
        barrier();
    }
    const float q_inv = inversesqrt(s_rms[0] * (1.0 / 128.0) + p.eps);
    q0 = q0 * q_inv * qg_data[d0];
    q1 = q1 * q_inv * qg_data[d1];
    const int q_base = head * p.q_cstep + r * 128 + d0;
    buffer_st1(q_out, q_base + 0, afp(q0 * cv - q1 * sv));
    buffer_st1(q_out, q_base + 1, afp(q0 * sv + q1 * cv));
    barrier();

    float k0 = float(buffer_ld1(qkv_data, row_base + 3072 + h_off + d0));
    float k1 = float(buffer_ld1(qkv_data, row_base + 3072 + h_off + d1));
    s_rms[k] = k0 * k0 + k1 * k1;
    barrier();
    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (k < stride)
            s_rms[k] += s_rms[k + stride];
        barrier();
    }
    const float k_inv = inversesqrt(s_rms[0] * (1.0 / 128.0) + p.eps);
    k0 = k0 * k_inv * kg_data[d0];
    k1 = k1 * k_inv * kg_data[d1];
    const int k_base = head * p.k_cstep + r * 128 + d0;
    buffer_st1(k_out, k_base + 0, afp(k0 * cv - k1 * sv));
    buffer_st1(k_out, k_base + 1, afp(k0 * sv + k1 * cv));

    const float v0 = float(buffer_ld1(qkv_data, row_base + 6144 + h_off + d0));
    const float v1 = float(buffer_ld1(qkv_data, row_base + 6144 + h_off + d1));
    const int v_base = head * p.v_cstep + r * 128 + d0;
    buffer_st1(v_out, v_base + 0, afp(v0));
    buffer_st1(v_out, v_base + 1, afp(v1));
}
)GLSL";

static const char* k_flux3_qkv_swiglu_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer qkv_blob { sfpvec4 qkv_data[]; };
layout (binding = 1) writeonly buffer ff_blob { sfpvec4 ff_data[]; };

layout (push_constant) uniform parameter
{
    int S4;
    int total_w;
    int ff_dim;
} p;

void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r4 = int(gl_GlobalInvocationID.y);
    if (c >= p.ff_dim || r4 >= p.S4)
        return;
    const int row_base = r4 * p.total_w;
    const vec4 g = vec4(buffer_ld4(qkv_data, row_base + 9216 + c));
    const vec4 v = vec4(buffer_ld4(qkv_data, row_base + 9216 + p.ff_dim + c));
    const vec4 act = g / (vec4(1.0) + exp(-g));
    buffer_st4(ff_data, r4 * p.ff_dim + c, afpvec4(act * v));
}
)GLSL";

static const char* k_flux3_qkv_swiglu_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer qkv_blob { sfp qkv_data[]; };
layout (binding = 1) writeonly buffer ff_blob { sfp ff_data[]; };

layout (push_constant) uniform parameter
{
    int S;
    int total_w;
    int ff_dim;
} p;

void main()
{
    const int c = int(gl_GlobalInvocationID.x);
    const int r = int(gl_GlobalInvocationID.y);
    if (c >= p.ff_dim || r >= p.S)
        return;
    const int row_base = r * p.total_w;
    const float g = float(buffer_ld1(qkv_data, row_base + 9216 + c));
    const float v = float(buffer_ld1(qkv_data, row_base + 9216 + p.ff_dim + c));
    const float act = g / (1.0 + exp(-g));
    buffer_st1(ff_data, r * p.ff_dim + c, afp(act * v));
}
)GLSL";

static const char* k_flux3_attn_unpack_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer sdpa_blob { sfp sdpa_data[]; };
layout (binding = 1) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int S4;
    int in_cstep;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int r4 = int(gl_GlobalInvocationID.y);
    if (col >= 3072 || r4 >= p.S4)
        return;
    const int head = col >> 7;
    const int d = col & 127;
    const int base = head * p.in_cstep + (r4 * 4) * 128 + d;
    const vec4 v = vec4(
        float(buffer_ld1(sdpa_data, base + 0 * 128)),
        float(buffer_ld1(sdpa_data, base + 1 * 128)),
        float(buffer_ld1(sdpa_data, base + 2 * 128)),
        float(buffer_ld1(sdpa_data, base + 3 * 128))
    );
    buffer_st4(out_data, r4 * 3072 + col, afpvec4(v));
}
)GLSL";

static const char* k_flux3_attn_unpack_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer sdpa_blob { sfp sdpa_data[]; };
layout (binding = 1) writeonly buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int S;
    int in_cstep;
} p;

void main()
{
    const int col = int(gl_GlobalInvocationID.x);
    const int r = int(gl_GlobalInvocationID.y);
    if (col >= 3072 || r >= p.S)
        return;
    const int head = col >> 7;
    const int d = col & 127;
    const float v = float(buffer_ld1(sdpa_data, head * p.in_cstep + r * 128 + d));
    buffer_st1(out_data, r * 3072 + col, afp(v));
}
)GLSL";

static const char* k_flux3_copy_u4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer src_blob { uvec4 src_data[]; };
layout (binding = 1) writeonly buffer dst_blob { uvec4 dst_data[]; };

layout (push_constant) uniform parameter
{
    int src_off;
    int dst_off;
    int count;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.count)
        return;
    dst_data[p.dst_off + i] = src_data[p.src_off + i];
}
)GLSL";

static const char* k_flux3_euler_p1_shader = R"GLSL(
#version 450

layout (binding = 0) buffer lat_f32_blob { float lat_f32[]; };
layout (binding = 1) readonly buffer vel_blob { sfp vel_data[]; };
layout (binding = 2) writeonly buffer lat_in_blob { sfp lat_in[]; };

layout (push_constant) uniform parameter
{
    int total;
    float dt;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.total)
        return;
    float x = lat_f32[i] + p.dt * float(buffer_ld1(vel_data, i));
    lat_f32[i] = x;
    buffer_st1(lat_in, i, afp(x));
}
)GLSL";

static const char* k_flux3_euler_p4_shader = R"GLSL(
#version 450

layout (binding = 0) buffer lat_f32_blob { vec4 lat_f32[]; };
layout (binding = 1) readonly buffer vel_blob { sfpvec4 vel_data[]; };
layout (binding = 2) writeonly buffer lat_in_blob { sfpvec4 lat_in[]; };

layout (push_constant) uniform parameter
{
    int total;
    float dt;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.total)
        return;
    vec4 x = lat_f32[i] + p.dt * vec4(buffer_ld4(vel_data, i));
    lat_f32[i] = x;
    buffer_st4(lat_in, i, afpvec4(x));
}
)GLSL";

static const char* k_flux3_taylor_upd_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer out_blob { sfp out_data[]; };
layout (binding = 1) readonly buffer in_blob { sfp in_data[]; };
layout (binding = 2) readonly buffer prev_blob { sfp prev_data[]; };
layout (binding = 3) writeonly buffer cur_blob { sfp cur_data[]; };
layout (binding = 4) writeonly buffer deriv_blob { sfp deriv_data[]; };

layout (push_constant) uniform parameter
{
    int total;
    float inv_dt;
    int has_prev;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.total)
        return;
    float d = float(buffer_ld1(out_data, i)) - float(buffer_ld1(in_data, i));
    buffer_st1(cur_data, i, afp(d));
    if (p.has_prev != 0)
    {
        float pd = float(buffer_ld1(prev_data, i));
        buffer_st1(deriv_data, i, afp((d - pd) * p.inv_dt));
    }
    else
    {
        buffer_st1(deriv_data, i, afp(0.0));
    }
}
)GLSL";

static const char* k_flux3_taylor_upd_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer out_blob { sfpvec4 out_data[]; };
layout (binding = 1) readonly buffer in_blob { sfpvec4 in_data[]; };
layout (binding = 2) readonly buffer prev_blob { sfpvec4 prev_data[]; };
layout (binding = 3) writeonly buffer cur_blob { sfpvec4 cur_data[]; };
layout (binding = 4) writeonly buffer deriv_blob { sfpvec4 deriv_data[]; };

layout (push_constant) uniform parameter
{
    int total;
    float inv_dt;
    int has_prev;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.total)
        return;
    vec4 d = vec4(buffer_ld4(out_data, i)) - vec4(buffer_ld4(in_data, i));
    buffer_st4(cur_data, i, afpvec4(d));
    if (p.has_prev != 0)
    {
        vec4 pd = vec4(buffer_ld4(prev_data, i));
        buffer_st4(deriv_data, i, afpvec4((d - pd) * p.inv_dt));
    }
    else
    {
        buffer_st4(deriv_data, i, afpvec4(0.0));
    }
}
)GLSL";

static const char* k_flux3_taylor_pred_p1_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer in_blob { sfp in_data[]; };
layout (binding = 1) readonly buffer cur_blob { sfp cur_data[]; };
layout (binding = 2) readonly buffer deriv_blob { sfp deriv_data[]; };
layout (binding = 3) writeonly buffer out_blob { sfp out_data[]; };

layout (push_constant) uniform parameter
{
    int total;
    float dt;
    int has_deriv;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.total)
        return;
    float y = float(buffer_ld1(in_data, i)) + float(buffer_ld1(cur_data, i));
    if (p.has_deriv != 0)
        y += p.dt * float(buffer_ld1(deriv_data, i));
    buffer_st1(out_data, i, afp(y));
}
)GLSL";

static const char* k_flux3_taylor_pred_p4_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer in_blob { sfpvec4 in_data[]; };
layout (binding = 1) readonly buffer cur_blob { sfpvec4 cur_data[]; };
layout (binding = 2) readonly buffer deriv_blob { sfpvec4 deriv_data[]; };
layout (binding = 3) writeonly buffer out_blob { sfpvec4 out_data[]; };

layout (push_constant) uniform parameter
{
    int total;
    float dt;
    int has_deriv;
} p;

void main()
{
    const int i = int(gl_GlobalInvocationID.x);
    if (i >= p.total)
        return;
    vec4 y = vec4(buffer_ld4(in_data, i)) + vec4(buffer_ld4(cur_data, i));
    if (p.has_deriv != 0)
        y += p.dt * vec4(buffer_ld4(deriv_data, i));
    buffer_st4(out_data, i, afpvec4(y));
}
)GLSL";

#endif // NCNN_VULKAN

class Flux3AdaLN : public ncnn::Layer {
public:
    explicit Flux3AdaLN(const Flux3SegContext* seg_ctx) : seg_ctx_(seg_ctx)
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        eps_ = pd.get(0, 1e-6f);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& mod = bottom_blobs[1];
        const int D = x.w;
        const int S = x.h;
        ncnn::Mat& y = top_blobs[0];
        y.create(D, S, 4u, opt.blob_allocator);
        if (y.empty()) return -100;

        const int seq_txt = seg_ctx_ ? seg_ctx_->seq_txt : S;
        const int seq_txt_img = seg_ctx_ ? seg_ctx_->seq_txt_img : S;

        for (int r = 0; r < S; ++r)
        {
            const float* xr = x.row(r);
            float* yr = y.row(r);
            double sum = 0.0;
            for (int c = 0; c < D; ++c) sum += xr[c];
            const float mean = (float)(sum / D);
            double vsum = 0.0;
            for (int c = 0; c < D; ++c) { float d = xr[c] - mean; vsum += d * d; }
            const float inv_std = 1.0f / std::sqrt((float)(vsum / D) + eps_);

            const int mode = (r < seq_txt) ? 0 : ((r < seq_txt_img) ? 1 : 2);
            const float* sh = mod.row(mode * 3 + 0);
            const float* sc1 = mod.row(mode * 3 + 1);
            for (int c = 0; c < D; ++c)
                yr[c] = ((xr[c] - mean) * inv_std) * sc1[c] + sh[c];
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        std::vector<uint32_t> spirv;
        if (compile_flux3_spirv_cached(k_flux3_adaln_shader, opt, spirv) != 0 || spirv.empty())
            return -1;
        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (pipeline_->create(spirv.data(), spirv.size() * 4, specs) != 0)
            return -1;

        std::vector<uint32_t> spirv4;
        if (compile_flux3_spirv_cached(k_flux3_adaln_pack4_shader, opt, spirv4) != 0 || spirv4.empty())
            return -1;
        pipeline_pack4_ = new ncnn::Pipeline(vkdev);
        pipeline_pack4_->set_local_size_xyz(256, 1, 1);
        if (pipeline_pack4_->create(spirv4.data(), spirv4.size() * 4, specs) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        delete pipeline_pack4_;
        pipeline_pack4_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& mod = bottom_blobs[1];
        const int D = x.w;
        const int H = x.h;
        ncnn::VkMat& y = top_blobs[0];
        y.create(D, H, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (y.empty()) return -100;

        const ncnn::Pipeline* pipe = (x.elempack == 4) ? pipeline_pack4_ : pipeline_;
        std::vector<ncnn::VkMat> bindings = { x, mod, y };
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[0].i = D;
        constants[1].i = H;
        constants[2].i = seg_ctx_ ? seg_ctx_->seq_txt : (H * x.elempack);
        constants[3].i = seg_ctx_ ? seg_ctx_->seq_txt_img : (H * x.elempack);
        constants[4].f = eps_;

        ncnn::VkMat dispatcher;
        dispatcher.w = H * 256;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    const Flux3SegContext* seg_ctx_ = nullptr;
    float eps_ = 1e-6f;
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_ = nullptr;
    ncnn::Pipeline* pipeline_pack4_ = nullptr;
#endif
};

class Flux3GateAdd : public ncnn::Layer {
public:
    explicit Flux3GateAdd(const Flux3SegContext* seg_ctx) : seg_ctx_(seg_ctx)
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& a = bottom_blobs[1];
        const ncnn::Mat& f = bottom_blobs[2];
        const ncnn::Mat& mod = bottom_blobs[3];
        const int D = x.w;
        const int S = x.h;
        ncnn::Mat& y = top_blobs[0];
        y.create(D, S, 4u, opt.blob_allocator);
        if (y.empty()) return -100;

        const int seq_txt = seg_ctx_ ? seg_ctx_->seq_txt : S;
        const int seq_txt_img = seg_ctx_ ? seg_ctx_->seq_txt_img : S;

        for (int r = 0; r < S; ++r)
        {
            const int mode = (r < seq_txt) ? 0 : ((r < seq_txt_img) ? 1 : 2);
            const float* xr = x.row(r);
            const float* ar = a.row(r);
            const float* fr = f.row(r);
            const float* gr = mod.row(mode * 3 + 2);
            float* yr = y.row(r);
            for (int c = 0; c < D; ++c)
                yr[c] = xr[c] + gr[c] * (ar[c] + fr[c]);
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        std::vector<uint32_t> spirv;
        if (compile_flux3_spirv_cached(k_flux3_gate_add_shader, opt, spirv) != 0 || spirv.empty())
            return -1;
        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (pipeline_->create(spirv.data(), spirv.size() * 4, specs) != 0)
            return -1;

        std::vector<uint32_t> spirv4;
        if (compile_flux3_spirv_cached(k_flux3_gate_add_pack4_shader, opt, spirv4) != 0 || spirv4.empty())
            return -1;
        pipeline_pack4_ = new ncnn::Pipeline(vkdev);
        pipeline_pack4_->set_local_size_xyz(256, 1, 1);
        if (pipeline_pack4_->create(spirv4.data(), spirv4.size() * 4, specs) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        delete pipeline_pack4_;
        pipeline_pack4_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& a = bottom_blobs[1];
        const ncnn::VkMat& f = bottom_blobs[2];
        const ncnn::VkMat& mod = bottom_blobs[3];
        const int D = x.w;
        const int H = x.h;
        ncnn::VkMat& y = top_blobs[0];
        y.create(D, H, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (y.empty()) return -100;

        const ncnn::Pipeline* pipe = (x.elempack == 4) ? pipeline_pack4_ : pipeline_;
        std::vector<ncnn::VkMat> bindings = { x, a, f, mod, y };
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = D;
        constants[1].i = H;
        constants[2].i = seg_ctx_ ? seg_ctx_->seq_txt : (H * x.elempack);
        constants[3].i = seg_ctx_ ? seg_ctx_->seq_txt_img : (H * x.elempack);

        ncnn::VkMat dispatcher;
        dispatcher.w = D;
        dispatcher.h = H;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    const Flux3SegContext* seg_ctx_ = nullptr;
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_ = nullptr;
    ncnn::Pipeline* pipeline_pack4_ = nullptr;
#endif
};

class Flux3SwiGLU : public ncnn::Layer {
public:
    Flux3SwiGLU()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& g = bottom_blobs[0];
        const ncnn::Mat& v = bottom_blobs[1];
        ncnn::Mat& y = top_blobs[0];
        y.create(g.w, g.h, 4u, opt.blob_allocator);
        if (y.empty()) return -100;

        const size_t n = g.total();
        const float* gp = g;
        const float* vp = v;
        float* yp = y;
        for (size_t i = 0; i < n; ++i)
            yp[i] = (gp[i] / (1.0f + std::exp(-gp[i]))) * vp[i];
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        std::vector<uint32_t> spirv;
        if (compile_flux3_spirv_cached(k_flux3_swiglu_shader, opt, spirv) != 0 || spirv.empty())
            return -1;
        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (pipeline_->create(spirv.data(), spirv.size() * 4, specs) != 0)
            return -1;

        std::vector<uint32_t> spirv4;
        if (compile_flux3_spirv_cached(k_flux3_swiglu_pack4_shader, opt, spirv4) != 0 || spirv4.empty())
            return -1;
        pipeline_pack4_ = new ncnn::Pipeline(vkdev);
        pipeline_pack4_->set_local_size_xyz(256, 1, 1);
        if (pipeline_pack4_->create(spirv4.data(), spirv4.size() * 4, specs) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        delete pipeline_pack4_;
        pipeline_pack4_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& g = bottom_blobs[0];
        const ncnn::VkMat& v = bottom_blobs[1];
        ncnn::VkMat& y = top_blobs[0];
        y.create(g.w, g.h, g.elemsize, g.elempack, opt.blob_vkallocator);
        if (y.empty()) return -100;

        const ncnn::Pipeline* pipe = (g.elempack == 4) ? pipeline_pack4_ : pipeline_;
        const int total = g.w * g.h;
        std::vector<ncnn::VkMat> bindings = { g, v, y };
        std::vector<ncnn::vk_constant_type> constants(1);
        constants[0].i = total;

        ncnn::VkMat dispatcher;
        dispatcher.w = total;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_ = nullptr;
    ncnn::Pipeline* pipeline_pack4_ = nullptr;
#endif
};

class Flux3QkvRopeSwiGLU : public ncnn::Layer {
public:
    Flux3QkvRopeSwiGLU()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        eps_ = pd.get(0, 1e-6f);
        ff_dim_ = pd.get(1, 9216);
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        q_gamma_ = mb.load(128, 1);
        k_gamma_ = mb.load(128, 1);
        if (q_gamma_.empty() || k_gamma_.empty())
            return -100;
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& qkv = bottom_blobs[0];
        const ncnn::Mat& cos_m = bottom_blobs[1];
        const ncnn::Mat& sin_m = bottom_blobs[2];
        const int S = qkv.h;

        ncnn::Mat& q_out = top_blobs[0];
        ncnn::Mat& k_out = top_blobs[1];
        ncnn::Mat& v_out = top_blobs[2];
        ncnn::Mat& ff_out = top_blobs[3];
        q_out.create(128, S, 24, 4u, opt.blob_allocator);
        k_out.create(128, S, 24, 4u, opt.blob_allocator);
        v_out.create(128, S, 24, 4u, opt.blob_allocator);
        ff_out.create(ff_dim_, S, 4u, opt.blob_allocator);
        if (q_out.empty() || k_out.empty() || v_out.empty() || ff_out.empty())
            return -100;

        const float* qg = q_gamma_;
        const float* kg = k_gamma_;

        for (int r = 0; r < S; ++r)
        {
            const float* row = qkv.row(r);
            const float* cr = cos_m.row(r);
            const float* sr = sin_m.row(r);

            for (int h = 0; h < 24; ++h)
            {
                const float* qr = row + h * 128;
                double qsq = 0.0;
                for (int d = 0; d < 128; ++d) qsq += (double)qr[d] * qr[d];
                const float qinv = 1.0f / std::sqrt((float)(qsq / 128.0) + eps_);
                float* qdst = q_out.channel(h).row(r);
                for (int k = 0; k < 64; ++k)
                {
                    const float x0 = qr[k * 2] * qinv * qg[k * 2];
                    const float x1 = qr[k * 2 + 1] * qinv * qg[k * 2 + 1];
                    qdst[k * 2] = x0 * cr[k] - x1 * sr[k];
                    qdst[k * 2 + 1] = x0 * sr[k] + x1 * cr[k];
                }

                const float* kr = row + 3072 + h * 128;
                double ksq = 0.0;
                for (int d = 0; d < 128; ++d) ksq += (double)kr[d] * kr[d];
                const float kinv = 1.0f / std::sqrt((float)(ksq / 128.0) + eps_);
                float* kdst = k_out.channel(h).row(r);
                for (int k = 0; k < 64; ++k)
                {
                    const float x0 = kr[k * 2] * kinv * kg[k * 2];
                    const float x1 = kr[k * 2 + 1] * kinv * kg[k * 2 + 1];
                    kdst[k * 2] = x0 * cr[k] - x1 * sr[k];
                    kdst[k * 2 + 1] = x0 * sr[k] + x1 * cr[k];
                }

                std::memcpy(v_out.channel(h).row(r), row + 6144 + h * 128, 128 * sizeof(float));
            }

            const float* gr = row + 9216;
            const float* vr = row + 9216 + ff_dim_;
            float* fdst = ff_out.row(r);
            for (int c = 0; c < ff_dim_; ++c)
                fdst[c] = (gr[c] / (1.0f + std::exp(-gr[c]))) * vr[c];
        }
        return 0;
    }

#if NCNN_VULKAN
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        ncnn::Option opt_f32 = opt;
        opt_f32.use_bf16_packed = false;
        opt_f32.use_bf16_storage = false;
        opt_f32.use_fp16_packed = false;
        opt_f32.use_fp16_storage = false;
        cmd.record_upload(q_gamma_, q_gamma_vk_, opt_f32);
        cmd.record_upload(k_gamma_, k_gamma_vk_, opt_f32);
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        auto build = [&](const char* src, int lx, ncnn::Pipeline*& out_p) -> bool {
            std::vector<uint32_t> spirv;
            if (compile_flux3_spirv_cached(src, opt, spirv) != 0 || spirv.empty())
                return false;
            ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
            p->set_local_size_xyz(lx, 1, 1);
            if (p->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
            {
                delete p;
                return false;
            }
            out_p = p;
            return true;
        };
        if (!build(k_flux3_qkv_rope_p4_shader, 64, pipe_qkv_p4_) ||
            !build(k_flux3_qkv_rope_p1_shader, 64, pipe_qkv_p1_) ||
            !build(k_flux3_qkv_swiglu_p4_shader, 256, pipe_swiglu_p4_) ||
            !build(k_flux3_qkv_swiglu_p1_shader, 256, pipe_swiglu_p1_))
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_qkv_p4_; pipe_qkv_p4_ = nullptr;
        delete pipe_qkv_p1_; pipe_qkv_p1_ = nullptr;
        delete pipe_swiglu_p4_; pipe_swiglu_p4_ = nullptr;
        delete pipe_swiglu_p1_; pipe_swiglu_p1_ = nullptr;
        q_gamma_vk_.release();
        k_gamma_vk_.release();
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& qkv = bottom_blobs[0];
        const ncnn::VkMat& cos_m = bottom_blobs[1];
        const ncnn::VkMat& sin_m = bottom_blobs[2];
        const int ep = qkv.elempack;
        const int H = qkv.h;
        const int S = H * ep;
        const size_t es1 = qkv.elemsize / (size_t)ep;

        ncnn::VkMat& q_out = top_blobs[0];
        ncnn::VkMat& k_out = top_blobs[1];
        ncnn::VkMat& v_out = top_blobs[2];
        ncnn::VkMat& ff_out = top_blobs[3];
        q_out.create(128, S, 24, es1, 1, opt.blob_vkallocator);
        k_out.create(128, S, 24, es1, 1, opt.blob_vkallocator);
        v_out.create(128, S, 24, es1, 1, opt.blob_vkallocator);
        ff_out.create(ff_dim_, H, qkv.elemsize, ep, opt.blob_vkallocator);
        if (q_out.empty() || k_out.empty() || v_out.empty() || ff_out.empty())
            return -100;

        {
            const ncnn::Pipeline* pipe = (ep == 4) ? pipe_qkv_p4_ : pipe_qkv_p1_;
            std::vector<ncnn::VkMat> bindings = { qkv, cos_m, sin_m, q_gamma_vk_, k_gamma_vk_, q_out, k_out, v_out };
            std::vector<ncnn::vk_constant_type> constants(6);
            constants[0].i = H;
            constants[1].i = qkv.w;
            constants[2].i = (int)q_out.cstep;
            constants[3].i = (int)k_out.cstep;
            constants[4].i = (int)v_out.cstep;
            constants[5].f = eps_;

            ncnn::VkMat dispatcher;
            dispatcher.w = 24 * 64;
            dispatcher.h = H;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        }
        {
            const ncnn::Pipeline* pipe = (ep == 4) ? pipe_swiglu_p4_ : pipe_swiglu_p1_;
            std::vector<ncnn::VkMat> bindings = { qkv, ff_out };
            std::vector<ncnn::vk_constant_type> constants(3);
            constants[0].i = H;
            constants[1].i = qkv.w;
            constants[2].i = ff_dim_;

            ncnn::VkMat dispatcher;
            dispatcher.w = ff_dim_;
            dispatcher.h = H;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        }
        return 0;
    }
#endif

private:
    float eps_ = 1e-6f;
    int ff_dim_ = 9216;
    ncnn::Mat q_gamma_;
    ncnn::Mat k_gamma_;
#if NCNN_VULKAN
    ncnn::VkMat q_gamma_vk_;
    ncnn::VkMat k_gamma_vk_;
    ncnn::Pipeline* pipe_qkv_p4_ = nullptr;
    ncnn::Pipeline* pipe_qkv_p1_ = nullptr;
    ncnn::Pipeline* pipe_swiglu_p4_ = nullptr;
    ncnn::Pipeline* pipe_swiglu_p1_ = nullptr;
#endif
};

class Flux3AttnUnpack : public ncnn::Layer {
public:
    Flux3AttnUnpack()
    {
        one_blob_only = true;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override
    {
        const int S = bottom_blob.h;
        top_blob.create(3072, S, 4u, opt.blob_allocator);
        if (top_blob.empty()) return -100;
        for (int r = 0; r < S; ++r)
        {
            float* dst = top_blob.row(r);
            for (int h = 0; h < 24; ++h)
                std::memcpy(dst + h * 128, bottom_blob.channel(h).row(r), 128 * sizeof(float));
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute || !vkdev) return 0;
        auto build = [&](const char* src, ncnn::Pipeline*& out_p) -> bool {
            std::vector<uint32_t> spirv;
            if (compile_flux3_spirv_cached(src, opt, spirv) != 0 || spirv.empty())
                return false;
            ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
            p->set_local_size_xyz(256, 1, 1);
            if (p->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
            {
                delete p;
                return false;
            }
            out_p = p;
            return true;
        };
        if (!build(k_flux3_attn_unpack_p4_shader, pipe_p4_) ||
            !build(k_flux3_attn_unpack_p1_shader, pipe_p1_))
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe_p4_; pipe_p4_ = nullptr;
        delete pipe_p1_; pipe_p1_ = nullptr;
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const int S = bottom_blob.h;
        const bool use_p4 = opt.use_packing_layout && (S % 4 == 0);
        const int out_ep = use_p4 ? 4 : 1;
        const int out_h = use_p4 ? (S / 4) : S;
        top_blob.create(3072, out_h, bottom_blob.elemsize * (size_t)out_ep, out_ep, opt.blob_vkallocator);
        if (top_blob.empty()) return -100;

        const ncnn::Pipeline* pipe = use_p4 ? pipe_p4_ : pipe_p1_;
        std::vector<ncnn::VkMat> bindings = { bottom_blob, top_blob };
        std::vector<ncnn::vk_constant_type> constants(2);
        constants[0].i = out_h;
        constants[1].i = (int)bottom_blob.cstep;

        ncnn::VkMat dispatcher;
        dispatcher.w = 3072;
        dispatcher.h = out_h;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipe_p4_ = nullptr;
    ncnn::Pipeline* pipe_p1_ = nullptr;
#endif
};

void register_flux3_ops(ncnn::Net& net, const Flux3SegContext* seg_ctx)
{
    net.register_custom_layer(
        "Flux3AdaLN",
        [](void* userdata) -> ncnn::Layer* {
            return new Flux3AdaLN(static_cast<const Flux3SegContext*>(userdata));
        },
        nullptr,
        const_cast<Flux3SegContext*>(seg_ctx)
    );
    net.register_custom_layer(
        "Flux3GateAdd",
        [](void* userdata) -> ncnn::Layer* {
            return new Flux3GateAdd(static_cast<const Flux3SegContext*>(userdata));
        },
        nullptr,
        const_cast<Flux3SegContext*>(seg_ctx)
    );
    net.register_custom_layer(
        "Flux3SwiGLU",
        [](void*) -> ncnn::Layer* {
            return new Flux3SwiGLU();
        }
    );
    net.register_custom_layer(
        "Flux3QkvRopeSwiGLU",
        [](void*) -> ncnn::Layer* {
            return new Flux3QkvRopeSwiGLU();
        }
    );
    net.register_custom_layer(
        "Flux3AttnUnpack",
        [](void*) -> ncnn::Layer* {
            return new Flux3AttnUnpack();
        }
    );
}

#if NCNN_VULKAN

bool Flux3GpuOps::init(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    destroy();
    if (!vkdev || !opt.use_vulkan_compute)
        return false;

    auto build = [&](const char* src, ncnn::Pipeline*& out_pipe) -> bool {
        std::vector<uint32_t> spirv;
        if (compile_flux3_spirv_cached(src, opt, spirv) != 0 || spirv.empty())
            return false;
        ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
        p->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (p->create(spirv.data(), spirv.size() * 4, specs) != 0)
        {
            delete p;
            return false;
        }
        out_pipe = p;
        return true;
    };

    if (!build(k_flux3_copy_u4_shader, pipe_copy_u4_) ||
        !build(k_flux3_euler_p1_shader, pipe_euler_p1_) ||
        !build(k_flux3_euler_p4_shader, pipe_euler_p4_) ||
        !build(k_flux3_taylor_upd_p1_shader, pipe_taylor_upd_p1_) ||
        !build(k_flux3_taylor_upd_p4_shader, pipe_taylor_upd_p4_) ||
        !build(k_flux3_taylor_pred_p1_shader, pipe_taylor_pred_p1_) ||
        !build(k_flux3_taylor_pred_p4_shader, pipe_taylor_pred_p4_))
    {
        destroy();
        return false;
    }
    return true;
}

void Flux3GpuOps::destroy()
{
    delete pipe_copy_u4_;
    pipe_copy_u4_ = nullptr;
    delete pipe_euler_p1_;
    pipe_euler_p1_ = nullptr;
    delete pipe_euler_p4_;
    pipe_euler_p4_ = nullptr;
    delete pipe_taylor_upd_p1_;
    pipe_taylor_upd_p1_ = nullptr;
    delete pipe_taylor_upd_p4_;
    pipe_taylor_upd_p4_ = nullptr;
    delete pipe_taylor_pred_p1_;
    pipe_taylor_pred_p1_ = nullptr;
    delete pipe_taylor_pred_p4_;
    pipe_taylor_pred_p4_ = nullptr;
}

void Flux3GpuOps::record_copy_rows(
    const ncnn::VkMat& src,
    int src_h_off,
    ncnn::VkMat& dst,
    int dst_h_off,
    int num_h,
    ncnn::VkCompute& cmd
) const
{
    const int u4_per_h = (int)((size_t)src.w * src.elemsize / 16);
    const int count = num_h * u4_per_h;
    std::vector<ncnn::VkMat> bindings = { src, dst };
    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = src_h_off * u4_per_h;
    constants[1].i = dst_h_off * u4_per_h;
    constants[2].i = count;

    ncnn::VkMat dispatcher;
    dispatcher.w = count;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe_copy_u4_, bindings, constants, dispatcher);
}

void Flux3GpuOps::record_euler_step(
    ncnn::VkMat& latents_f32,
    const ncnn::VkMat& velocity,
    ncnn::VkMat& latents_in,
    float dt,
    ncnn::VkCompute& cmd
) const
{
    const int total = velocity.w * velocity.h;
    const ncnn::Pipeline* pipe = (velocity.elempack == 4) ? pipe_euler_p4_ : pipe_euler_p1_;
    std::vector<ncnn::VkMat> bindings = { latents_f32, velocity, latents_in };
    std::vector<ncnn::vk_constant_type> constants(2);
    constants[0].i = total;
    constants[1].f = dt;

    ncnn::VkMat dispatcher;
    dispatcher.w = total;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
}

void Flux3GpuOps::record_taylor_update(
    const ncnn::VkMat& out_joint,
    const ncnn::VkMat& h_joint,
    const ncnn::VkMat& prev_delta,
    ncnn::VkMat& cur_delta,
    ncnn::VkMat& deriv,
    float inv_dt_damped,
    int has_prev,
    ncnn::VkCompute& cmd
) const
{
    const int total = out_joint.w * out_joint.h;
    const ncnn::Pipeline* pipe = (out_joint.elempack == 4) ? pipe_taylor_upd_p4_ : pipe_taylor_upd_p1_;
    const ncnn::VkMat& prev_bind = prev_delta.empty() ? out_joint : prev_delta;
    std::vector<ncnn::VkMat> bindings = { out_joint, h_joint, prev_bind, cur_delta, deriv };
    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = total;
    constants[1].f = inv_dt_damped;
    constants[2].i = has_prev;

    ncnn::VkMat dispatcher;
    dispatcher.w = total;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
}

void Flux3GpuOps::record_taylor_predict(
    const ncnn::VkMat& h_joint,
    const ncnn::VkMat& cur_delta,
    const ncnn::VkMat& deriv,
    ncnn::VkMat& out_joint,
    float dt,
    int has_deriv,
    ncnn::VkCompute& cmd
) const
{
    const int total = h_joint.w * h_joint.h;
    const ncnn::Pipeline* pipe = (h_joint.elempack == 4) ? pipe_taylor_pred_p4_ : pipe_taylor_pred_p1_;
    std::vector<ncnn::VkMat> bindings = { h_joint, cur_delta, deriv, out_joint };
    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = total;
    constants[1].f = dt;
    constants[2].i = has_deriv;

    ncnn::VkMat dispatcher;
    dispatcher.w = total;
    dispatcher.h = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
}

#endif // NCNN_VULKAN

} // namespace flux3
