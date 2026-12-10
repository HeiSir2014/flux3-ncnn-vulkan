#pragma once

#include "layer.h"
#include "net.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#endif

namespace flux3 {

/// Per-dispatch token sequence boundaries for multi-mode modulation indexing:
/// - row < seq_txt            -> mode 0 (txt, or sole mode in early_* subgraphs)
/// - seq_txt <= row < seq_txt_img -> mode 1 (image)
/// - row >= seq_txt_img       -> mode 2 (image_cond)
struct Flux3SegContext {
    int seq_txt = 0;
    int seq_txt_img = 0;
};

/// Register custom fused Vulkan/CPU layers (`Flux3AdaLN`, `Flux3GateAdd`, `Flux3SwiGLU`) on `net`.
/// `seg_ctx` must outlive `net` execution.
void register_flux3_ops(ncnn::Net& net, const Flux3SegContext* seg_ctx);

#if NCNN_VULKAN
/// Zero-PCIe GPU helper pipelines for the DiT denoising loop:
/// - copy_rows: uvec4 bulk copy for GPU-resident concat([txt, img, cond]) and img slice
/// - euler_step: FP32-state Euler update (`latents_f32 += dt * velocity`) that also writes
///   the native-storage (`bf16` or `fp32`) `latents_in` for the next step's `early_img`.
class Flux3GpuOps {
public:
    Flux3GpuOps() = default;
    ~Flux3GpuOps() { destroy(); }

    bool init(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt);
    void destroy();
    bool is_ready() const { return pipe_copy_u4_ != nullptr; }

    /// Copy `num_h` packed-rows from `src` starting at row `src_h_off` to `dst` at `dst_h_off`.
    /// Requires `(src.w * src.elemsize) % 16 == 0` (always true for D=3072).
    void record_copy_rows(
        const ncnn::VkMat& src,
        int src_h_off,
        ncnn::VkMat& dst,
        int dst_h_off,
        int num_h,
        ncnn::VkCompute& cmd
    ) const;

    /// Update `latents_f32 += dt * velocity` in FP32 and mirror into `latents_in` (native sfp storage).
    void record_euler_step(
        ncnn::VkMat& latents_f32,
        const ncnn::VkMat& velocity,
        ncnn::VkMat& latents_in,
        float dt,
        ncnn::VkCompute& cmd
    ) const;

    /// TaylorSeer anchor update:
    ///   cur_delta = out_joint - h_joint
    ///   if has_prev: deriv = damp * (cur_delta - prev_delta) * inv_dt
    void record_taylor_update(
        const ncnn::VkMat& out_joint,
        const ncnn::VkMat& h_joint,
        const ncnn::VkMat& prev_delta,
        ncnn::VkMat& cur_delta,
        ncnn::VkMat& deriv,
        float inv_dt_damped,
        int has_prev,
        ncnn::VkCompute& cmd
    ) const;

    /// TaylorSeer cached prediction:
    ///   out_joint = h_joint + cur_delta + (has_deriv ? dt * deriv : 0)
    void record_taylor_predict(
        const ncnn::VkMat& h_joint,
        const ncnn::VkMat& cur_delta,
        const ncnn::VkMat& deriv,
        ncnn::VkMat& out_joint,
        float dt,
        int has_deriv,
        ncnn::VkCompute& cmd
    ) const;

private:
    ncnn::Pipeline* pipe_copy_u4_ = nullptr;
    ncnn::Pipeline* pipe_euler_p1_ = nullptr;
    ncnn::Pipeline* pipe_euler_p4_ = nullptr;
    ncnn::Pipeline* pipe_taylor_upd_p1_ = nullptr;
    ncnn::Pipeline* pipe_taylor_upd_p4_ = nullptr;
    ncnn::Pipeline* pipe_taylor_pred_p1_ = nullptr;
    ncnn::Pipeline* pipe_taylor_pred_p4_ = nullptr;
};
#endif

} // namespace flux3
