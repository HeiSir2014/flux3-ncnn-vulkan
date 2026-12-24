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

static const char* k_flux3_sage_stats_kv_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer k_in_blob { sfp k_in[]; };
layout (binding = 1) readonly buffer v_in_blob { sfp v_in[]; };
layout (binding = 2) writeonly buffer k_mean_blob { float k_mean[]; };
layout (binding = 3) writeonly buffer v_sc_blob { float v_sc[]; };

layout (push_constant) uniform parameter
{
    int S;
    int k_cstep;
    int v_cstep;
} p;

shared float sh_k[8][32];
shared float sh_v[8][32];

void main()
{
    const int head = int(gl_WorkGroupID.x);
    const int d_grp = int(gl_WorkGroupID.y); // 0..3 (32 channels per WG -> 96 WGs x 256 threads = 24,576 threads!)
    const int lx = int(gl_LocalInvocationID.x); // 0..31 (coalesced across 32 channels)
    const int ly = int(gl_LocalInvocationID.y); // 0..7 (8-way parallel reduction over S)
    const int d = d_grp * 32 + lx;
    if (head >= 24 || d >= 128)
        return;

    const int kb = head * p.k_cstep + d;
    const int vb = head * p.v_cstep + d;
    float ksum = 0.0;
    float vamax = 0.0;
    for (int r = ly; r < p.S; r += 8)
    {
        ksum += float(buffer_ld1(k_in, kb + r * 128));
        vamax = max(vamax, abs(float(buffer_ld1(v_in, vb + r * 128))));
    }
    sh_k[ly][lx] = ksum;
    sh_v[ly][lx] = vamax;
    barrier();

    if (ly == 0)
    {
        float tk = sh_k[0][lx] + sh_k[1][lx] + sh_k[2][lx] + sh_k[3][lx]
                 + sh_k[4][lx] + sh_k[5][lx] + sh_k[6][lx] + sh_k[7][lx];
        float tv = max(max(max(sh_v[0][lx], sh_v[1][lx]), max(sh_v[2][lx], sh_v[3][lx])),
                       max(max(sh_v[4][lx], sh_v[5][lx]), max(sh_v[6][lx], sh_v[7][lx])));
        const int out_idx = head * 128 + d;
        k_mean[out_idx] = tk / max(float(p.S), 1.0);
        v_sc[out_idx] = max(tv / 127.0, 1e-8);
    }
}
)GLSL";

static const char* k_flux3_sage_quant_qk_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

layout (binding = 0) readonly buffer q_in_blob { sfp q_in[]; };
layout (binding = 1) readonly buffer k_in_blob { sfp k_in[]; };
layout (binding = 2) readonly buffer v_in_blob { sfp v_in[]; };
layout (binding = 3) readonly buffer k_mean_blob { float k_mean[]; };
layout (binding = 4) readonly buffer v_sc_blob { float v_sc[]; };
layout (binding = 5) writeonly buffer q_i8_blob { uint q_i8[]; };
layout (binding = 6) writeonly buffer q_sc_blob { float q_sc[]; };
layout (binding = 7) writeonly buffer k_i8_blob { uint k_i8[]; };
layout (binding = 8) writeonly buffer k_sc_blob { float k_sc[]; };
layout (binding = 9) writeonly buffer v_i8_blob { uint v_i8[]; };

layout (push_constant) uniform parameter
{
    int S;
    int q_cstep;
    int k_cstep;
    int v_cstep;
    float attn_scale_log2e;
} p;

void main()
{
    const int r = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    const int t = int(gl_LocalInvocationID.x); // 0..31 (each thread handles 4 dims)
    if (r >= p.S || head >= 24)
        return;

    const int d0 = t * 4;
    const int out_tok = head * p.S + r;
    const int stat_base = head * 128 + d0;

    // 1. Quantize Q token (128 dims -> 32 uints of int8 + scale * attn_scale * LOG2E for hardware exp2)
    {
        const int qb = head * p.q_cstep + r * 128 + d0;
        const float v0 = float(buffer_ld1(q_in, qb + 0));
        const float v1 = float(buffer_ld1(q_in, qb + 1));
        const float v2 = float(buffer_ld1(q_in, qb + 2));
        const float v3 = float(buffer_ld1(q_in, qb + 3));
        const float amax = subgroupMax(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
        const float sc = max(amax / 127.0, 1e-8);
        const float inv = 1.0 / sc;
        const int q0 = clamp(int(round(v0 * inv)), -127, 127);
        const int q1 = clamp(int(round(v1 * inv)), -127, 127);
        const int q2 = clamp(int(round(v2 * inv)), -127, 127);
        const int q3 = clamp(int(round(v3 * inv)), -127, 127);
        q_i8[out_tok * 32 + t] = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8)
                               | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
        if (t == 0)
            q_sc[out_tok] = sc * p.attn_scale_log2e;
    }

    // 2. Smooth-K + Quantize K token (subtract per-head channel mean -> zero softmax bias, +8 dB PSNR!)
    {
        const int kb = head * p.k_cstep + r * 128 + d0;
        const float v0 = float(buffer_ld1(k_in, kb + 0)) - k_mean[stat_base + 0];
        const float v1 = float(buffer_ld1(k_in, kb + 1)) - k_mean[stat_base + 1];
        const float v2 = float(buffer_ld1(k_in, kb + 2)) - k_mean[stat_base + 2];
        const float v3 = float(buffer_ld1(k_in, kb + 3)) - k_mean[stat_base + 3];
        const float amax = subgroupMax(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
        const float sc = max(amax / 127.0, 1e-8);
        const float inv = 1.0 / sc;
        const int k0 = clamp(int(round(v0 * inv)), -127, 127);
        const int k1 = clamp(int(round(v1 * inv)), -127, 127);
        const int k2 = clamp(int(round(v2 * inv)), -127, 127);
        const int k3 = clamp(int(round(v3 * inv)), -127, 127);
        k_i8[out_tok * 32 + t] = (uint(k0) & 0xFFu) | ((uint(k1) & 0xFFu) << 8)
                               | ((uint(k2) & 0xFFu) << 16) | ((uint(k3) & 0xFFu) << 24);
        if (t == 0)
            k_sc[out_tok] = sc;
    }

    // 3. Per-channel INT8 Quantize V token (enables 2x faster INT8 16x16x32 P@V Tensor Core!)
    {
        const int vb = head * p.v_cstep + r * 128 + d0;
        const int vi0 = clamp(int(round(float(buffer_ld1(v_in, vb + 0)) / v_sc[stat_base + 0])), -127, 127);
        const int vi1 = clamp(int(round(float(buffer_ld1(v_in, vb + 1)) / v_sc[stat_base + 1])), -127, 127);
        const int vi2 = clamp(int(round(float(buffer_ld1(v_in, vb + 2)) / v_sc[stat_base + 2])), -127, 127);
        const int vi3 = clamp(int(round(float(buffer_ld1(v_in, vb + 3)) / v_sc[stat_base + 3])), -127, 127);
        v_i8[out_tok * 32 + t] = (uint(vi0) & 0xFFu) | ((uint(vi1) & 0xFFu) << 8)
                               | ((uint(vi2) & 0xFFu) << 16) | ((uint(vi3) & 0xFFu) << 24);
    }
}
)GLSL";

static const char* k_flux3_sage_fa_shader = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_bfloat16 : require

layout (binding = 0) readonly buffer q_i8_blob { uvec4 q_i8_v4[]; };
layout (binding = 1) readonly buffer q_sc_blob { float q_sc[]; };
layout (binding = 2) readonly buffer k_i8_blob { uvec4 k_i8_v4[]; };
layout (binding = 3) readonly buffer k_sc_blob { float k_sc[]; };
layout (binding = 4) readonly buffer v_i8_blob { uvec4 v_i8_v4[]; };
layout (binding = 5) readonly buffer v_sc_blob { float v_sc[]; };
layout (binding = 6) writeonly buffer o_blob { bfloat16_t o_data[]; };

layout (push_constant) uniform parameter
{
    int S;
    int o_cstep;
} p;

// Total SMEM = 8192 (KV 64x128 int8) + 4096 (S_i) + 4096 (O_f) + 4096 (P 64-col int8) + 512 = 20.5 KB <= 24 KB -> 2 workgroups/SM!
shared uint KV_smem[64 * 32];
shared int S_i_smem[4 * 256];
shared float O_f_smem[4 * 256];
shared uint P_smem[4 * 16 * 16];
shared float Ks_smem[64];
shared float alpha_smem[4 * 16];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int q_block = int(gl_WorkGroupID.x) * 64;
    const int head = int(gl_WorkGroupID.y);
    if (q_block >= p.S || head >= 24)
        return;

    const int q_sg_base = q_block + sg_id * 16;
    const int head_tok_base = head * p.S;

    // Load all 64x128 INT8 Q into KV_smem in ONE shot -> each warp loads its 16x128 into 4 CoopMat registers
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q0;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q1;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q2;
    coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> q3;

    for (int i = 0; i < 4; ++i)
    {
        const int idx = tid + i * 128; // 0..511 -> 64 rows x 8 uvec4s
        const int r = idx >> 3;
        const int vc = idx & 7;
        const int gr = q_block + r;
        const uvec4 v = (gr < p.S) ? q_i8_v4[(head_tok_base + gr) * 8 + vc] : uvec4(0u);
        const int dst = r * 32 + vc * 4;
        KV_smem[dst + 0] = v.x;
        KV_smem[dst + 1] = v.y;
        KV_smem[dst + 2] = v.z;
        KV_smem[dst + 3] = v.w;
    }
    barrier();
    {
        const int local_r = sg_id * 16;
        coopMatLoad(q0, KV_smem, local_r * 32 + 0,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q1, KV_smem, local_r * 32 + 8,  32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q2, KV_smem, local_r * 32 + 16, 32, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(q3, KV_smem, local_r * 32 + 24, 32, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();

    // 8 FP32 16x16 accumulators for O (16 Q rows x 128 head_dim)
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o0 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o1 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o2 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o3 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o4 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o5 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o6 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> o7 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    // Online softmax state: 2 threads per Q row (my_row = lane >> 1, my_half = lane & 1)
    const int my_row = lane >> 1;
    const int my_half = lane & 1;
    const int my_gr = q_sg_base + my_row;
    const float my_qsc = (my_gr < p.S) ? q_sc[head_tok_base + my_gr] : 0.0;
    float m_i = -1e30;
    float l_i = 0.0;

    const int sg_s_base = sg_id * 256;
    const int sg_p_base = sg_id * 256; // 16 rows x 16 uints (64 int8s/row)
    const int sg_a_base = sg_id * 16;

    for (int kv_base = 0; kv_base < p.S; kv_base += 64)
    {
        // Load 64x128 K_i8 + 64 K_scale into KV_smem
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128; // 0..511 -> 64 rows x 8 uvec4s
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 kv = (gr < p.S) ? k_i8_v4[(head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = kv.x;
            KV_smem[dst + 1] = kv.y;
            KV_smem[dst + 2] = kv.z;
            KV_smem[dst + 3] = kv.w;
        }
        if (tid < 64)
        {
            const int gr = kv_base + tid;
            Ks_smem[tid] = (gr < p.S) ? k_sc[head_tok_base + gr] : 0.0;
        }
        barrier();

        // 1 & 2. INT8 Q @ K^T across 64 KV columns (2x 32-col halves -> sc[0..31] per thread)
        float sc[32];
        for (int kh = 0; kh < 2; ++kh)
        {
            const int k_row0 = kh * 32;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> kb0, kb1;

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 0,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q0, kb0, s0);
            s1 = coopMatMulAdd(q0, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 8,  32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q1, kb0, s0);
            s1 = coopMatMulAdd(q1, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 16, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q2, kb0, s0);
            s1 = coopMatMulAdd(q2, kb1, s1);

            coopMatLoad(kb0, KV_smem, (k_row0 + 0)  * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(kb1, KV_smem, (k_row0 + 16) * 32 + 24, 32, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(q3, kb0, s0);
            s1 = coopMatMulAdd(q3, kb1, s1);

            const int sc_off = kh * 16;
            coopMatStore(s0, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 0)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + c;
                    sc[sc_off + c] = (gc < p.S) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + c]) : -1e30;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatStore(s1, S_i_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            if (my_half == 1)
            {
                for (int c = 0; c < 16; ++c)
                {
                    const int gc = kv_base + k_row0 + 16 + c;
                    sc[sc_off + c] = (gc < p.S) ? (float(S_i_smem[sg_s_base + my_row * 16 + c]) * my_qsc * Ks_smem[k_row0 + 16 + c]) : -1e30;
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }

        // 3. Online Softmax across ALL 64 K columns with exp2 + INT8 pack P into P_smem[4*16*16]
        float rmax = sc[0];
        for (int c = 1; c < 32; ++c) rmax = max(rmax, sc[c]);
        rmax = max(rmax, subgroupShuffleXor(rmax, 1));
        const float m_new = max(m_i, rmax);
        const float alpha = exp2(m_i - m_new);
        float rsum = 0.0;
        const int p_row0 = sg_p_base + my_row * 16 + my_half * 4;
        for (int kh = 0; kh < 2; ++kh)
        {
            const int sc_off = kh * 16;
            const int p_u_base = p_row0 + kh * 8;
            for (int g = 0; g < 4; ++g)
            {
                const float p0 = exp2(sc[sc_off + g * 4 + 0] - m_new);
                const float p1 = exp2(sc[sc_off + g * 4 + 1] - m_new);
                const float p2 = exp2(sc[sc_off + g * 4 + 2] - m_new);
                const float p3 = exp2(sc[sc_off + g * 4 + 3] - m_new);
                rsum += (p0 + p1) + (p2 + p3);
                const uint q0 = uint(clamp(int(round(p0 * 127.0)), 0, 127));
                const uint q1 = uint(clamp(int(round(p1 * 127.0)), 0, 127));
                const uint q2 = uint(clamp(int(round(p2 * 127.0)), 0, 127));
                const uint q3 = uint(clamp(int(round(p3 * 127.0)), 0, 127));
                P_smem[p_u_base + g] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        rsum += subgroupShuffleXor(rsum, 1);
        l_i = l_i * alpha + rsum;
        m_i = m_new;
        if (my_half == 0)
            alpha_smem[sg_a_base + my_row] = alpha;
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

        // 4. Rescale o0..o7 (runs half as often with kv_tile=64!)
        if (subgroupAny(alpha < 0.999999))
        {
            #define RESCALE_O(O_MAT) \
                coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                for (int e = 0; e < 8; ++e) { \
                    const int li = lane + e * 32; \
                    O_f_smem[sg_s_base + li] *= alpha_smem[sg_a_base + (li >> 4)]; \
                } \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
                coopMatLoad(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            RESCALE_O(o0) RESCALE_O(o1) RESCALE_O(o2) RESCALE_O(o3)
            RESCALE_O(o4) RESCALE_O(o5) RESCALE_O(o6) RESCALE_O(o7)
            #undef RESCALE_O
        }

        // Reuse KV_smem for 64x128 V_i8 (all warps finished reading K above)
        barrier();
        for (int i = 0; i < 4; ++i)
        {
            const int idx = tid + i * 128; // 0..511 -> 64 rows x 8 uvec4s
            const int r = idx >> 3;
            const int vc = idx & 7;
            const int gr = kv_base + r;
            const uvec4 vv = (gr < p.S) ? v_i8_v4[(head_tok_base + gr) * 8 + vc] : uvec4(0u);
            const int dst = r * 32 + vc * 4;
            KV_smem[dst + 0] = vv.x;
            KV_smem[dst + 1] = vv.y;
            KV_smem[dst + 2] = vv.z;
            KV_smem[dst + 3] = vv.w;
        }
        barrier();

        // 5. FULL INT8 16x16x32 P @ V across ALL 64 KV rows (INT32 accumulate 2x32 rows -> 1 I2F per 64 rows!)
        {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> pm0, pm1;
            coopMatLoad(pm0, P_smem, sg_p_base + 0, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(pm1, P_smem, sg_p_base + 8, 16, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> vm;
            coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
            #define PV_TILE(O_MAT, VOFF) \
                coopMatLoad(vm, KV_smem, (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm0, vm, coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0)); \
                coopMatLoad(vm, KV_smem, 32 * 32 + (VOFF), 32, gl_CooperativeMatrixLayoutRowMajor); \
                acc = coopMatMulAdd(pm1, vm, acc); \
                for (int e = 0; e < O_MAT.length(); ++e) O_MAT[e] += float(acc[e]);
            PV_TILE(o0, 0)  PV_TILE(o1, 4)  PV_TILE(o2, 8)  PV_TILE(o3, 12)
            PV_TILE(o4, 16) PV_TILE(o5, 20) PV_TILE(o6, 24) PV_TILE(o7, 28)
            #undef PV_TILE
        }
        barrier();
    }

    // Epilogue: normalize by v_sc[head, d] / (127 * l_i) and store to o_data[head * o_cstep + gr * 128 + d]
    if (my_half == 0)
        alpha_smem[sg_a_base + my_row] = (l_i > 0.0) ? (1.0 / (127.0 * l_i)) : 0.0;
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    const int o_head_base = head * p.o_cstep;
    const int vsc_head_base = head * 128;
    #define STORE_O(O_MAT, DOFF) \
        coopMatStore(O_MAT, O_f_smem, sg_s_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; ++e) { \
            const int li = lane + e * 32; \
            const int r = li >> 4; \
            const int c = li & 15; \
            const int gr = q_sg_base + r; \
            if (gr < p.S) { \
                o_data[o_head_base + gr * 128 + (DOFF) + c] = bfloat16_t(O_f_smem[sg_s_base + li] * alpha_smem[sg_a_base + r] * v_sc[vsc_head_base + (DOFF) + c]); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    STORE_O(o0, 0) STORE_O(o1, 16) STORE_O(o2, 32) STORE_O(o3, 48)
    STORE_O(o4, 64) STORE_O(o5, 80) STORE_O(o6, 96) STORE_O(o7, 112)
    #undef STORE_O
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

class Flux3SageAttention : public ncnn::Layer {
public:
    Flux3SageAttention()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = false;
    }

    ~Flux3SageAttention() override
    {
        delete fallback_sdpa_;
        fallback_sdpa_ = nullptr;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
#if NCNN_VULKAN
        fallback_sdpa_ = ncnn::create_layer_vulkan("SDPA");
        if (!fallback_sdpa_)
#endif
            fallback_sdpa_ = ncnn::create_layer("SDPA");
        if (!fallback_sdpa_)
            return -1;
        return fallback_sdpa_->load_param(pd);
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        return fallback_sdpa_->forward(bottom_blobs, top_blobs, opt);
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (fallback_sdpa_)
        {
            fallback_sdpa_->vkdev = vkdev;
            if (fallback_sdpa_->create_pipeline(opt) != 0)
                return -1;
        }
        use_sage_ = false;
        // Exact BF16/FP32 SDPA_vulkan is default for maximum portrait realism & gaze/text fidelity
        // (~+3.5s on RTX 3060 vs 7-bit linear INT8 P@V). Opt into INT8 P@V via FLUX3_ENABLE_SAGE_INT8=1.
        const char* enable_sage = std::getenv("FLUX3_ENABLE_SAGE_INT8");
        if (!enable_sage || enable_sage[0] != '1')
            return 0;
        if (!opt.use_vulkan_compute || !vkdev || !opt.use_bf16_storage || !opt.use_cooperative_matrix)
            return 0;

        const bool has_int8_cm = vkdev->info.support_VK_KHR_cooperative_matrix()
            && vkdev->info.support_int8_cooperative_matrix()
            && vkdev->info.support_int8_storage()
            && vkdev->info.support_int8_arithmetic()
            && vkdev->info.subgroup_size() == 32
            && (vkdev->info.support_subgroup_ops() & (VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT))
               == (VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT)
            && vkdev->info.max_shared_memory_size() >= 20480;

        if (!has_int8_cm)
            return 0;

        std::vector<uint32_t> sp_st, sp_q, sp_fa;
        if (compile_flux3_spirv_cached(k_flux3_sage_stats_kv_shader, opt, sp_st) != 0 || sp_st.empty() ||
            compile_flux3_spirv_cached(k_flux3_sage_quant_qk_shader, opt, sp_q) != 0 || sp_q.empty() ||
            compile_flux3_spirv_cached(k_flux3_sage_fa_shader, opt, sp_fa) != 0 || sp_fa.empty())
            return 0; // silently fall back to standard SDPA if driver rejects shader

        pipe_stats_ = new ncnn::Pipeline(vkdev);
        pipe_stats_->set_local_size_xyz(32, 8, 1);
        if (pipe_stats_->create(sp_st.data(), sp_st.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
        {
            delete pipe_stats_; pipe_stats_ = nullptr;
            return 0;
        }

        pipe_quant_ = new ncnn::Pipeline(vkdev);
        pipe_quant_->set_local_size_xyz(32, 1, 1);
        if (pipe_quant_->create(sp_q.data(), sp_q.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
        {
            delete pipe_stats_; pipe_stats_ = nullptr;
            delete pipe_quant_; pipe_quant_ = nullptr;
            return 0;
        }

        pipe_fa_ = new ncnn::Pipeline(vkdev);
        pipe_fa_->set_local_size_xyz(128, 1, 1);
        if (pipe_fa_->create(sp_fa.data(), sp_fa.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
        {
            delete pipe_stats_; pipe_stats_ = nullptr;
            delete pipe_quant_; pipe_quant_ = nullptr;
            delete pipe_fa_; pipe_fa_ = nullptr;
            return 0;
        }

        use_sage_ = true;
        static std::once_flag s_log;
        std::call_once(s_log, []() {
            std::fprintf(stderr, "[Flux3SageAttention] FULL INT8 16x16x32 Q@K^T + Smooth-K + INT8 P@V FlashAttention ACTIVE\n");
        });
        return 0;
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        if (fallback_sdpa_)
            fallback_sdpa_->destroy_pipeline(opt);
        delete pipe_stats_; pipe_stats_ = nullptr;
        delete pipe_quant_; pipe_quant_ = nullptr;
        delete pipe_fa_; pipe_fa_ = nullptr;
        use_sage_ = false;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& Q = bottom_blobs[0];
        const ncnn::VkMat& K = bottom_blobs[1];
        const ncnn::VkMat& V = bottom_blobs[2];
        if (!use_sage_ || Q.w != 128 || Q.c != 24 || Q.elemsize != 2u || Q.h != K.h)
            return fallback_sdpa_->forward(bottom_blobs, top_blobs, cmd, opt);

        const int S = Q.h;
        ncnn::VkMat& O = top_blobs[0];
        O.create(128, S, 24, 2u, 1, opt.blob_vkallocator);
        if (O.empty()) return -100;

        ncnn::VkMat k_mean, v_sc, q_i8, q_sc, k_i8, k_sc, v_i8;
        k_mean.create(24 * 128, 4u, 1, opt.workspace_vkallocator);
        v_sc.create(24 * 128, 4u, 1, opt.workspace_vkallocator);
        q_i8.create(24 * S * 32, 4u, 1, opt.workspace_vkallocator);
        q_sc.create(24 * S, 4u, 1, opt.workspace_vkallocator);
        k_i8.create(24 * S * 32, 4u, 1, opt.workspace_vkallocator);
        k_sc.create(24 * S, 4u, 1, opt.workspace_vkallocator);
        v_i8.create(24 * S * 32, 4u, 1, opt.workspace_vkallocator);
        if (k_mean.empty() || v_sc.empty() || q_i8.empty() || q_sc.empty() || k_i8.empty() || k_sc.empty() || v_i8.empty())
            return -100;

        {
            std::vector<ncnn::VkMat> bindings = { K, V, k_mean, v_sc };
            std::vector<ncnn::vk_constant_type> constants(3);
            constants[0].i = S;
            constants[1].i = (int)K.cstep;
            constants[2].i = (int)V.cstep;
            ncnn::VkMat dispatcher;
            dispatcher.w = 24 * 32;
            dispatcher.h = 4 * 8;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe_stats_, bindings, constants, dispatcher);
        }
        {
            std::vector<ncnn::VkMat> bindings = { Q, K, V, k_mean, v_sc, q_i8, q_sc, k_i8, k_sc, v_i8 };
            std::vector<ncnn::vk_constant_type> constants(5);
            constants[0].i = S;
            constants[1].i = (int)Q.cstep;
            constants[2].i = (int)K.cstep;
            constants[3].i = (int)V.cstep;
            constants[4].f = 0.127517427f; // (1 / sqrt(128)) * log2(e)
            ncnn::VkMat dispatcher;
            dispatcher.w = S * 32;
            dispatcher.h = 24;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe_quant_, bindings, constants, dispatcher);
        }
        {
            std::vector<ncnn::VkMat> bindings = { q_i8, q_sc, k_i8, k_sc, v_i8, v_sc, O };
            std::vector<ncnn::vk_constant_type> constants(2);
            constants[0].i = S;
            constants[1].i = (int)O.cstep;
            ncnn::VkMat dispatcher;
            dispatcher.w = ((S + 63) / 64) * 128;
            dispatcher.h = 24;
            dispatcher.c = 1;
            cmd.record_pipeline(pipe_fa_, bindings, constants, dispatcher);
        }
        return 0;
    }
#endif

private:
    ncnn::Layer* fallback_sdpa_ = nullptr;
#if NCNN_VULKAN
    bool use_sage_ = false;
    ncnn::Pipeline* pipe_stats_ = nullptr;
    ncnn::Pipeline* pipe_quant_ = nullptr;
    ncnn::Pipeline* pipe_fa_ = nullptr;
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
    net.register_custom_layer(
        "Flux3SageAttention",
        [](void*) -> ncnn::Layer* {
            return new Flux3SageAttention();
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
