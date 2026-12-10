#include "flux3_ops.h"

#include <cmath>
#include <cstdio>
#include <vector>

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace flux3 {

#if NCNN_VULKAN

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

#endif // NCNN_VULKAN

class Flux3AdaLN : public ncnn::Layer {
public:
    explicit Flux3AdaLN(const Flux3SegContext* seg_ctx) : seg_ctx_(seg_ctx)
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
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
        if (ncnn::compile_spirv_module(k_flux3_adaln_shader, opt, spirv) != 0 || spirv.empty())
            return -1;
        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (pipeline_->create(spirv.data(), spirv.size() * 4, specs) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& mod = bottom_blobs[1];
        const int D = x.w;
        const int S = x.h;
        ncnn::VkMat& y = top_blobs[0];
        y.create(D, S, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (y.empty()) return -100;

        std::vector<ncnn::VkMat> bindings = { x, mod, y };
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[0].i = D;
        constants[1].i = S;
        constants[2].i = seg_ctx_ ? seg_ctx_->seq_txt : S;
        constants[3].i = seg_ctx_ ? seg_ctx_->seq_txt_img : S;
        constants[4].f = eps_;

        ncnn::VkMat dispatcher;
        dispatcher.w = S * 256;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    const Flux3SegContext* seg_ctx_ = nullptr;
    float eps_ = 1e-6f;
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_ = nullptr;
#endif
};

class Flux3GateAdd : public ncnn::Layer {
public:
    explicit Flux3GateAdd(const Flux3SegContext* seg_ctx) : seg_ctx_(seg_ctx)
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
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
        if (ncnn::compile_spirv_module(k_flux3_gate_add_shader, opt, spirv) != 0 || spirv.empty())
            return -1;
        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (pipeline_->create(spirv.data(), spirv.size() * 4, specs) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = bottom_blobs[0];
        const ncnn::VkMat& a = bottom_blobs[1];
        const ncnn::VkMat& f = bottom_blobs[2];
        const ncnn::VkMat& mod = bottom_blobs[3];
        const int D = x.w;
        const int S = x.h;
        ncnn::VkMat& y = top_blobs[0];
        y.create(D, S, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (y.empty()) return -100;

        std::vector<ncnn::VkMat> bindings = { x, a, f, mod, y };
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = D;
        constants[1].i = S;
        constants[2].i = seg_ctx_ ? seg_ctx_->seq_txt : S;
        constants[3].i = seg_ctx_ ? seg_ctx_->seq_txt_img : S;

        ncnn::VkMat dispatcher;
        dispatcher.w = D;
        dispatcher.h = S;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    const Flux3SegContext* seg_ctx_ = nullptr;
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_ = nullptr;
#endif
};

class Flux3SwiGLU : public ncnn::Layer {
public:
    Flux3SwiGLU()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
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
        if (ncnn::compile_spirv_module(k_flux3_swiglu_shader, opt, spirv) != 0 || spirv.empty())
            return -1;
        pipeline_ = new ncnn::Pipeline(vkdev);
        pipeline_->set_local_size_xyz(256, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs;
        if (pipeline_->create(spirv.data(), spirv.size() * 4, specs) != 0)
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline_;
        pipeline_ = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& g = bottom_blobs[0];
        const ncnn::VkMat& v = bottom_blobs[1];
        ncnn::VkMat& y = top_blobs[0];
        y.create(g.w, g.h, g.elemsize, g.elempack, opt.blob_vkallocator);
        if (y.empty()) return -100;

        const int total = g.w * g.h;
        std::vector<ncnn::VkMat> bindings = { g, v, y };
        std::vector<ncnn::vk_constant_type> constants(1);
        constants[0].i = total;

        ncnn::VkMat dispatcher;
        dispatcher.w = total;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
#if NCNN_VULKAN
    ncnn::Pipeline* pipeline_ = nullptr;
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

} // namespace flux3
