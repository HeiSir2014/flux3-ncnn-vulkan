#pragma once

#include "mat.h"
#include <vector>

namespace flux3 {

struct ReferenceCrop {
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;
    bool valid = false;
};

/// Preprocess reference images following official Flux3ImageProcessor:
/// - Single reference (count == 1): resize_mode="fill" (downscale so 16px-rounded canvas <= 4MP,
///   sides <= 4096, centered reflect-pad to canvas; records `out_crop`).
/// - Multiple references (count >= 2, up to 10): resize_mode="crop" (each downscaled <= 1MP,
///   center-cropped to 16px grid; `out_crop.valid = false`).
void preprocess_reference_images(
    const std::vector<ncnn::Mat>& raw_rgb_images,
    std::vector<ncnn::Mat>& processed_out,
    ReferenceCrop& out_crop
);

/// Crop decoded packed RGB u8 image back to `crop` box when valid.
ncnn::Mat crop_rgb_image(const ncnn::Mat& rgb_u8, const ReferenceCrop& crop);

} // namespace flux3
