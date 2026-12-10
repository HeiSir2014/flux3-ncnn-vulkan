#pragma once

#include "layer.h"
#include "net.h"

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

} // namespace flux3
