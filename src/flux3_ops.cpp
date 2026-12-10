#include "flux3_ops.h"

#include <cmath>
#include <cstdio>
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
