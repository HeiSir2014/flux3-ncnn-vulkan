#include "flux2_vae.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace flux3 {

static void configure_vae_net(ncnn::Net& net, int gpu_id, int num_threads)
{
    net.opt.num_threads = num_threads > 0 ? num_threads : 4;
#if NCNN_VULKAN
    if (gpu_id >= 0)
    {
        net.set_vulkan_device(gpu_id);
        net.opt.use_vulkan_compute = true;
    }
#endif
    // AutoencoderKLFlux2 requires full FP32 stability (force_upcast=true in config.json)
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = false;
    net.opt.use_bf16_storage = false;
    net.opt.use_winograd_convolution = false;
    net.opt.use_local_pool_allocator = false;
}

bool Flux2Vae::load_bn(const std::string& bn_path, std::string& err)
{
    FILE* fp = std::fopen(bn_path.c_str(), "rb");
    if (!fp)
    {
        err = "failed to open " + bn_path;
        return false;
    }
    float var[128] = {};
    bool ok = (std::fread(bn_mean_, sizeof(float), 128, fp) == 128) &&
              (std::fread(var, sizeof(float), 128, fp) == 128);
    std::fclose(fp);
    if (!ok)
    {
        err = "truncated vae_bn.bin: " + bn_path;
        return false;
    }
    const float eps = 1e-4f;
    for (int c = 0; c < 128; ++c)
        bn_std_[c] = std::sqrt(var[c] + eps);
    bn_loaded_ = true;
    return true;
}

bool Flux2Vae::load_encoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err)
{
    if (!bn_loaded_ && !load_bn(model_dir + "/vae/vae_bn.bin", err))
        return false;
    if (encoder_loaded_)
        return true;

    configure_vae_net(encoder_, gpu_id, num_threads);
    const std::string p = model_dir + "/vae/vae_encoder.ncnn.param";
    const std::string b = model_dir + "/vae/vae_encoder.ncnn.bin";
    if (encoder_.load_param(p.c_str()) != 0 || encoder_.load_model(b.c_str()) != 0)
    {
        err = "failed to load VAE encoder from " + p;
        encoder_.clear();
        return false;
    }
    encoder_loaded_ = true;
    return true;
}

bool Flux2Vae::load_decoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err)
{
    if (!bn_loaded_ && !load_bn(model_dir + "/vae/vae_bn.bin", err))
        return false;
    if (decoder_loaded_)
        return true;

    configure_vae_net(decoder_, gpu_id, num_threads);
    const std::string p = model_dir + "/vae/vae_decoder.ncnn.param";
    const std::string b = model_dir + "/vae/vae_decoder.ncnn.bin";
    if (decoder_.load_param(p.c_str()) != 0 || decoder_.load_model(b.c_str()) != 0)
    {
        err = "failed to load VAE decoder from " + p;
        decoder_.clear();
        return false;
    }
    decoder_loaded_ = true;
    return true;
}

void Flux2Vae::unload_encoder()
{
    encoder_.clear();
    encoder_loaded_ = false;
}

void Flux2Vae::unload_decoder()
{
    decoder_.clear();
    decoder_loaded_ = false;
}

void Flux2Vae::unload_all()
{
    unload_encoder();
    unload_decoder();
}

bool Flux2Vae::encode_to_tokens(
    const ncnn::Mat& rgb_u8,
    ncnn::Mat& tokens_out,
    int& lh,
    int& lw,
    std::string& err
)
{
    if (!encoder_loaded_ || !bn_loaded_)
    {
        err = "VAE encoder not loaded";
        return false;
    }
    const int w = rgb_u8.w;
    const int h = rgb_u8.h;
    if (w <= 0 || h <= 0 || (w % 16) != 0 || (h % 16) != 0)
    {
        err = "VAE encoder input dimensions must be positive multiples of 16";
        return false;
    }

    ncnn::Mat latent32;
#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> vae_blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> vae_staging_alloc;
    if (const ncnn::VulkanDevice* vkdev = encoder_.vulkan_device())
    {
        vae_blob_alloc.reset(new ncnn::VkBlobAllocator(vkdev));
        vae_staging_alloc.reset(new ncnn::VkStagingAllocator(vkdev));
    }
#endif
    const int tile_px = 512;
    const int overlap_px = 64;
    if (w <= tile_px && h <= tile_px)
    {
        ncnn::Mat in_mat = ncnn::Mat::from_pixels((const unsigned char*)rgb_u8.data, ncnn::Mat::PIXEL_RGB, w, h);
        const float mean_vals[3] = { 127.5f, 127.5f, 127.5f };
        const float norm_vals[3] = { 1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f };
        in_mat.substract_mean_normalize(mean_vals, norm_vals);

        ncnn::Extractor ex = encoder_.create_extractor();
#if NCNN_VULKAN
        if (vae_blob_alloc && vae_staging_alloc)
        {
            ex.set_blob_vkallocator(vae_blob_alloc.get());
            ex.set_workspace_vkallocator(vae_blob_alloc.get());
            ex.set_staging_vkallocator(vae_staging_alloc.get());
        }
#endif
        if (ex.input("in0", in_mat) != 0 || ex.extract("out0", latent32) != 0)
        {
            err = "VAE encoder inference failed";
            return false;
        }
    }
    else
    {
        // Tiled VAE encoding (512px tiles, 64px overlap) so 2K/4K pixel-space upscaling
        // stays strictly inside 12 GB VRAM alongside resident DiT weights.
        const int lat_w = w / 8;
        const int lat_h = h / 8;
        const int overlap_lat = overlap_px / 8;
        const int stride_px = tile_px - overlap_px;

        latent32.create(lat_w, lat_h, 32);
        latent32.fill(0.0f);
        ncnn::Mat weight_acc(lat_w, lat_h);
        weight_acc.fill(0.0f);

        const unsigned char* src_rgb = (const unsigned char*)rgb_u8.data;
        const float mean_vals[3] = { 127.5f, 127.5f, 127.5f };
        const float norm_vals[3] = { 1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f };

        for (int ty = 0; ty < h; ty += stride_px)
        {
            const int y0 = std::min(ty, std::max(0, h - tile_px));
            const int y1 = std::min(y0 + tile_px, h);
            const int th = y1 - y0;

            for (int tx = 0; tx < w; tx += stride_px)
            {
                const int x0 = std::min(tx, std::max(0, w - tile_px));
                const int x1 = std::min(x0 + tile_px, w);
                const int tw = x1 - x0;

                std::vector<unsigned char> tile_rgb((size_t)tw * th * 3);
                for (int r = 0; r < th; ++r)
                {
                    std::memcpy(
                        tile_rgb.data() + (size_t)r * tw * 3,
                        src_rgb + ((size_t)(y0 + r) * w + x0) * 3,
                        (size_t)tw * 3
                    );
                }

                ncnn::Mat in_mat = ncnn::Mat::from_pixels(tile_rgb.data(), ncnn::Mat::PIXEL_RGB, tw, th);
                in_mat.substract_mean_normalize(mean_vals, norm_vals);

                ncnn::Mat tile_lat;
                {
                    ncnn::Extractor ex = encoder_.create_extractor();
#if NCNN_VULKAN
                    if (vae_blob_alloc && vae_staging_alloc)
                    {
                        ex.set_blob_vkallocator(vae_blob_alloc.get());
                        ex.set_workspace_vkallocator(vae_blob_alloc.get());
                        ex.set_staging_vkallocator(vae_staging_alloc.get());
                    }
#endif
                    if (ex.input("in0", in_mat) != 0 || ex.extract("out0", tile_lat) != 0)
                    {
                        err = "VAE tiled encoder inference failed";
                        return false;
                    }
                }

                const int ly0 = y0 / 8;
                const int lx0 = x0 / 8;
                const int lth = th / 8;
                const int ltw = tw / 8;

                for (int r = 0; r < lth; ++r)
                {
                    float wy = 1.0f;
                    if (y0 > 0 && r < overlap_lat)
                        wy = std::min(wy, (float)(r + 1) / (float)(overlap_lat + 1));
                    if (y1 < h && r >= lth - overlap_lat)
                        wy = std::min(wy, (float)(lth - r) / (float)(overlap_lat + 1));

                    float* w_row = weight_acc.row(ly0 + r) + lx0;
                    for (int col = 0; col < ltw; ++col)
                    {
                        float wx = 1.0f;
                        if (x0 > 0 && col < overlap_lat)
                            wx = std::min(wx, (float)(col + 1) / (float)(overlap_lat + 1));
                        if (x1 < w && col >= ltw - overlap_lat)
                            wx = std::min(wx, (float)(ltw - col) / (float)(overlap_lat + 1));

                        const float wt = wy * wx;
                        w_row[col] += wt;
                        for (int c = 0; c < 32; ++c)
                            latent32.channel(c).row(ly0 + r)[lx0 + col] += tile_lat.channel(c).row(r)[col] * wt;
                    }
                }
                if (x1 == w) break;
            }
            if (y1 == h) break;
        }

        for (int r = 0; r < lat_h; ++r)
        {
            const float* w_row = weight_acc.row(r);
            for (int col = 0; col < lat_w; ++col)
            {
                const float inv_w = w_row[col] > 0.0f ? (1.0f / w_row[col]) : 1.0f;
                for (int c = 0; c < 32; ++c)
                    latent32.channel(c).row(r)[col] *= inv_w;
            }
        }
    }

    // latent32 shape: [w=W/8, h=H/8, c=32]
    lh = latent32.h / 2;
    lw = latent32.w / 2;
    const int seq = lh * lw;
    tokens_out.create(128, seq);

    // Patchify: (32, H/16, 2, W/16, 2) -> permute(0, 2, 4, 1, 3) -> (128, H/16, W/16) -> BN normalize -> [128, seq]
    for (int y = 0; y < lh; ++y)
    {
        for (int x = 0; x < lw; ++x)
        {
            float* tok = tokens_out.row(y * lw + x);
            for (int c = 0; c < 32; ++c)
            {
                const float* row0 = latent32.channel(c).row(y * 2);
                const float* row1 = latent32.channel(c).row(y * 2 + 1);
                const int base = c * 4;
                tok[base + 0] = (row0[x * 2 + 0] - bn_mean_[base + 0]) / bn_std_[base + 0];
                tok[base + 1] = (row0[x * 2 + 1] - bn_mean_[base + 1]) / bn_std_[base + 1];
                tok[base + 2] = (row1[x * 2 + 0] - bn_mean_[base + 2]) / bn_std_[base + 2];
                tok[base + 3] = (row1[x * 2 + 1] - bn_mean_[base + 3]) / bn_std_[base + 3];
            }
        }
    }
    return true;
}

bool Flux2Vae::run_decoder_raw(const ncnn::Mat& latent32, ncnn::Mat& rgb_f32, std::string& err)
{
#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> dec_blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> dec_staging_alloc;
    if (const ncnn::VulkanDevice* vkdev = decoder_.vulkan_device())
    {
        dec_blob_alloc.reset(new ncnn::VkBlobAllocator(vkdev));
        dec_staging_alloc.reset(new ncnn::VkStagingAllocator(vkdev));
    }
#endif
    ncnn::Extractor ex = decoder_.create_extractor();
#if NCNN_VULKAN
    if (dec_blob_alloc && dec_staging_alloc)
    {
        ex.set_blob_vkallocator(dec_blob_alloc.get());
        ex.set_workspace_vkallocator(dec_blob_alloc.get());
        ex.set_staging_vkallocator(dec_staging_alloc.get());
    }
#endif
    if (ex.input("in0", latent32) != 0 || ex.extract("out0", rgb_f32) != 0)
    {
        err = "VAE decoder inference failed";
        return false;
    }
    return true;
}

bool Flux2Vae::decode_from_tokens(
    const ncnn::Mat& tokens,
    int lh,
    int lw,
    ncnn::Mat& rgb_u8_out,
    bool tiled,
    std::string& err
)
{
    if (!decoder_loaded_ || !bn_loaded_)
    {
        err = "VAE decoder not loaded";
        return false;
    }

    const int lat_h = lh * 2;
    const int lat_w = lw * 2;
    ncnn::Mat latent32(lat_w, lat_h, 32);

    // BN denormalize + Unpatchify: [128, lh*lw] -> [lat_w, lat_h, 32]
    for (int y = 0; y < lh; ++y)
    {
        for (int x = 0; x < lw; ++x)
        {
            const float* tok = tokens.row(y * lw + x);
            for (int c = 0; c < 32; ++c)
            {
                float* row0 = latent32.channel(c).row(y * 2);
                float* row1 = latent32.channel(c).row(y * 2 + 1);
                const int base = c * 4;
                row0[x * 2 + 0] = tok[base + 0] * bn_std_[base + 0] + bn_mean_[base + 0];
                row0[x * 2 + 1] = tok[base + 1] * bn_std_[base + 1] + bn_mean_[base + 1];
                row1[x * 2 + 0] = tok[base + 2] * bn_std_[base + 2] + bn_mean_[base + 2];
                row1[x * 2 + 1] = tok[base + 3] * bn_std_[base + 3] + bn_mean_[base + 3];
            }
        }
    }

    const int out_w = lat_w * 8;
    const int out_h = lat_h * 8;
    ncnn::Mat rgb_f32;

    const int tile_lat = 64;   // 512px tile (fits cleanly in 12 GB VRAM alongside TE+DiT with zero WDDM spill)
    const int overlap_lat = 8; // 64px smooth blend overlap
    if (!tiled || (lat_w <= tile_lat && lat_h <= tile_lat))
    {
        if (!run_decoder_raw(latent32, rgb_f32, err))
            return false;
    }
    else
    {
        rgb_f32.create(out_w, out_h, 3);
        rgb_f32.fill(0.0f);
        ncnn::Mat weight_acc(out_w, out_h);
        weight_acc.fill(0.0f);

        const int stride_lat = tile_lat - overlap_lat;
        const int overlap_px = overlap_lat * 8;

        for (int ty = 0; ty < lat_h; ty += stride_lat)
        {
            const int y0 = std::min(ty, std::max(0, lat_h - tile_lat));
            const int y1 = std::min(y0 + tile_lat, lat_h);
            const int th = y1 - y0;

            for (int tx = 0; tx < lat_w; tx += stride_lat)
            {
                const int x0 = std::min(tx, std::max(0, lat_w - tile_lat));
                const int x1 = std::min(x0 + tile_lat, lat_w);
                const int tw = x1 - x0;

                ncnn::Mat tile_in(tw, th, 32);
                for (int c = 0; c < 32; ++c)
                {
                    for (int r = 0; r < th; ++r)
                    {
                        std::memcpy(
                            tile_in.channel(c).row(r),
                            latent32.channel(c).row(y0 + r) + x0,
                            (size_t)tw * sizeof(float)
                        );
                    }
                }

                ncnn::Mat tile_out;
                if (!run_decoder_raw(tile_in, tile_out, err))
                    return false;

                const int py0 = y0 * 8;
                const int px0 = x0 * 8;
                const int ph = th * 8;
                const int pw = tw * 8;

                for (int r = 0; r < ph; ++r)
                {
                    float wy = 1.0f;
                    if (y0 > 0 && r < overlap_px)
                        wy = std::min(wy, (float)(r + 1) / (float)(overlap_px + 1));
                    if (y1 < lat_h && r >= ph - overlap_px)
                        wy = std::min(wy, (float)(ph - r) / (float)(overlap_px + 1));

                    float* w_row = weight_acc.row(py0 + r) + px0;
                    for (int col = 0; col < pw; ++col)
                    {
                        float wx = 1.0f;
                        if (x0 > 0 && col < overlap_px)
                            wx = std::min(wx, (float)(col + 1) / (float)(overlap_px + 1));
                        if (x1 < lat_w && col >= pw - overlap_px)
                            wx = std::min(wx, (float)(pw - col) / (float)(overlap_px + 1));

                        const float w = wy * wx;
                        w_row[col] += w;
                        for (int c = 0; c < 3; ++c)
                            rgb_f32.channel(c).row(py0 + r)[px0 + col] += tile_out.channel(c).row(r)[col] * w;
                    }
                }
                if (x1 == lat_w) break;
            }
            if (y1 == lat_h) break;
        }

        for (int r = 0; r < out_h; ++r)
        {
            const float* w_row = weight_acc.row(r);
            for (int col = 0; col < out_w; ++col)
            {
                const float inv_w = w_row[col] > 0.0f ? (1.0f / w_row[col]) : 1.0f;
                for (int c = 0; c < 3; ++c)
                    rgb_f32.channel(c).row(r)[col] *= inv_w;
            }
        }
    }

    // Convert [-1, 1] planar RGB f32 -> packed RGB u8
    rgb_u8_out.create(out_w, out_h, (size_t)3u, 3);
    unsigned char* dst = (unsigned char*)rgb_u8_out.data;
    const float* r_ch = rgb_f32.channel(0);
    const float* g_ch = rgb_f32.channel(1);
    const float* b_ch = rgb_f32.channel(2);
    const int hw = out_w * out_h;
    for (int i = 0; i < hw; ++i)
    {
        auto to_u8 = [](float v) -> unsigned char {
            float scaled = (v + 1.0f) * 127.5f + 0.5f;
            if (scaled < 0.0f) scaled = 0.0f;
            if (scaled > 255.0f) scaled = 255.0f;
            return (unsigned char)scaled;
        };
        dst[i * 3 + 0] = to_u8(r_ch[i]);
        dst[i * 3 + 1] = to_u8(g_ch[i]);
        dst[i * 3 + 2] = to_u8(b_ch[i]);
    }
    return true;
}

} // namespace flux3
