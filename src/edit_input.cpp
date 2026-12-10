#include "edit_input.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace flux3 {

static ncnn::Mat resize_rgb_bilinear(const ncnn::Mat& src, int dst_w, int dst_h)
{
    if (src.w == dst_w && src.h == dst_h)
        return src.clone();

    ncnn::Mat dst(dst_w, dst_h, (size_t)3u, 3);
    const unsigned char* sp = (const unsigned char*)src.data;
    unsigned char* dp = (unsigned char*)dst.data;

    const float scale_x = (float)src.w / (float)dst_w;
    const float scale_y = (float)src.h / (float)dst_h;

    for (int y = 0; y < dst_h; ++y)
    {
        float fy = (y + 0.5f) * scale_y - 0.5f;
        int y0 = (int)std::floor(fy);
        int y1 = std::min(y0 + 1, src.h - 1);
        y0 = std::max(0, y0);
        float wy = fy - y0;
        if (wy < 0.0f) wy = 0.0f;
        if (wy > 1.0f) wy = 1.0f;

        for (int x = 0; x < dst_w; ++x)
        {
            float fx = (x + 0.5f) * scale_x - 0.5f;
            int x0 = (int)std::floor(fx);
            int x1 = std::min(x0 + 1, src.w - 1);
            x0 = std::max(0, x0);
            float wx = fx - x0;
            if (wx < 0.0f) wx = 0.0f;
            if (wx > 1.0f) wx = 1.0f;

            const unsigned char* p00 = sp + ((size_t)y0 * src.w + x0) * 3;
            const unsigned char* p01 = sp + ((size_t)y0 * src.w + x1) * 3;
            const unsigned char* p10 = sp + ((size_t)y1 * src.w + x0) * 3;
            const unsigned char* p11 = sp + ((size_t)y1 * src.w + x1) * 3;
            unsigned char* out = dp + ((size_t)y * dst_w + x) * 3;

            for (int c = 0; c < 3; ++c)
            {
                float v0 = p00[c] * (1.0f - wx) + p01[c] * wx;
                float v1 = p10[c] * (1.0f - wx) + p11[c] * wx;
                float v = v0 * (1.0f - wy) + v1 * wy + 0.5f;
                out[c] = (unsigned char)std::clamp(v, 0.0f, 255.0f);
            }
        }
    }
    return dst;
}

static int round_up_16(int side, int min_side = 64, int max_side = 4096)
{
    int r = ((side + 15) / 16) * 16;
    return std::min(max_side, std::max(min_side, r));
}

static int reflect_index(int i, int len, bool symmetric)
{
    if (len <= 1) return 0;
    while (i < 0 || i >= len)
    {
        if (i < 0)
            i = symmetric ? (-i - 1) : (-i);
        if (i >= len)
            i = symmetric ? (2 * len - 1 - i) : (2 * len - 2 - i);
    }
    return i;
}

static ncnn::Mat reflect_pad_rgb(const ncnn::Mat& src, int canvas_w, int canvas_h, ReferenceCrop& crop)
{
    const int left = (canvas_w - src.w) / 2;
    const int top = (canvas_h - src.h) / 2;
    crop.left = left;
    crop.top = top;
    crop.right = left + src.w;
    crop.bottom = top + src.h;
    crop.valid = true;

    if (src.w == canvas_w && src.h == canvas_h)
        return src.clone();

    const bool symmetric = std::min(src.w, src.h) <= 16;
    ncnn::Mat dst(canvas_w, canvas_h, (size_t)3u, 3);
    const unsigned char* sp = (const unsigned char*)src.data;
    unsigned char* dp = (unsigned char*)dst.data;

    for (int y = 0; y < canvas_h; ++y)
    {
        const int sy = reflect_index(y - top, src.h, symmetric);
        for (int x = 0; x < canvas_w; ++x)
        {
            const int sx = reflect_index(x - left, src.w, symmetric);
            std::memcpy(dp + ((size_t)y * canvas_w + x) * 3, sp + ((size_t)sy * src.w + sx) * 3, 3);
        }
    }
    return dst;
}

void preprocess_reference_images(
    const std::vector<ncnn::Mat>& raw_rgb_images,
    std::vector<ncnn::Mat>& processed_out,
    ReferenceCrop& out_crop
)
{
    processed_out.clear();
    out_crop = ReferenceCrop{};
    if (raw_rgb_images.empty())
        return;

    if (raw_rgb_images.size() == 1)
    {
        // Single reference: resize_mode="fill", canvas <= 4MP, max_side <= 4096
        const ncnn::Mat& img = raw_rgb_images[0];
        const double target_area = 4.0 * 1024.0 * 1024.0;
        const int max_side = 4096;
        double scale = std::min({
            1.0,
            std::sqrt(target_area / ((double)img.w * (double)img.h)),
            (double)max_side / (double)std::max(img.w, img.h)
        });
        int rw = img.w, rh = img.h, cw = 64, ch = 64;
        for (;;)
        {
            rw = std::max(1, (int)std::lround(img.w * scale));
            rh = std::max(1, (int)std::lround(img.h * scale));
            cw = round_up_16(rw, 64, max_side);
            ch = round_up_16(rh, 64, max_side);
            if ((double)cw * (double)ch <= target_area)
                break;
            scale *= 0.995;
        }
        ncnn::Mat resized = resize_rgb_bilinear(img, rw, rh);
        processed_out.push_back(reflect_pad_rgb(resized, cw, ch, out_crop));
        return;
    }

    // Multiple references (up to 10): resize_mode="crop", each <= 1MP, center-cropped to multiple of 16
    const size_t max_refs = std::min<size_t>(raw_rgb_images.size(), 10);
    const double target_area = 1024.0 * 1024.0;
    for (size_t i = 0; i < max_refs; ++i)
    {
        const ncnn::Mat& img = raw_rgb_images[i];
        ncnn::Mat cur = img;
        if ((double)img.w * (double)img.h > target_area)
        {
            const double scale = std::sqrt(target_area / ((double)img.w * (double)img.h));
            const int rw = std::max(16, (int)(img.w * scale));
            const int rh = std::max(16, (int)(img.h * scale));
            cur = resize_rgb_bilinear(img, rw, rh);
        }
        const int cw = std::max(16, (cur.w / 16) * 16);
        const int ch = std::max(16, (cur.h / 16) * 16);
        const int left = (cur.w - cw) / 2;
        const int top = (cur.h - ch) / 2;

        ncnn::Mat cropped(cw, ch, (size_t)3u, 3);
        const unsigned char* sp = (const unsigned char*)cur.data;
        unsigned char* dp = (unsigned char*)cropped.data;
        for (int y = 0; y < ch; ++y)
            std::memcpy(dp + (size_t)y * cw * 3, sp + ((size_t)(top + y) * cur.w + left) * 3, (size_t)cw * 3);
        processed_out.push_back(std::move(cropped));
    }
}

ncnn::Mat crop_rgb_image(const ncnn::Mat& rgb_u8, const ReferenceCrop& crop)
{
    if (!crop.valid)
        return rgb_u8;
    const int l = std::clamp(crop.left, 0, rgb_u8.w);
    const int t = std::clamp(crop.top, 0, rgb_u8.h);
    const int r = std::clamp(crop.right, l, rgb_u8.w);
    const int b = std::clamp(crop.bottom, t, rgb_u8.h);
    const int cw = r - l;
    const int ch = b - t;
    if (cw <= 0 || ch <= 0 || (cw == rgb_u8.w && ch == rgb_u8.h))
        return rgb_u8;

    ncnn::Mat out(cw, ch, (size_t)3u, 3);
    const unsigned char* sp = (const unsigned char*)rgb_u8.data;
    unsigned char* dp = (unsigned char*)out.data;
    for (int y = 0; y < ch; ++y)
        std::memcpy(dp + (size_t)y * cw * 3, sp + ((size_t)(t + y) * rgb_u8.w + l) * 3, (size_t)cw * 3);
    return out;
}

} // namespace flux3
