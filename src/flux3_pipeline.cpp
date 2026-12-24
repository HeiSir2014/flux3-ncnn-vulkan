#include "flux3_pipeline.h"
#include "quant_gemm.h"
#include "rope_4d.h"
#include "scheduler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace flux3 {

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static ncnn::Mat concat_tokens_seq(const std::vector<ncnn::Mat>& mats)
{
    int total_h = 0;
    int w = 0;
    for (const auto& m : mats)
    {
        if (m.empty()) continue;
        w = m.w;
        total_h += m.h;
    }
    ncnn::Mat out(w, total_h);
    int row = 0;
    for (const auto& m : mats)
    {
        if (m.empty()) continue;
        std::memcpy(out.row(row), (const float*)m, (size_t)w * (size_t)m.h * sizeof(float));
        row += m.h;
    }
    return out;
}

static inline float catmull_rom(float p0, float p1, float p2, float p3, float t)
{
    const float t2 = t * t;
    const float t3 = t2 * t;
    return 0.5f * (
        (2.0f * p1) +
        (-p0 + p2) * t +
        (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
        (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3
    );
}

static ncnn::Mat upsample_rgb_bicubic(const ncnn::Mat& src_rgb, int dw, int dh)
{
    // Upsample in RGB pixel space (Decode -> Catmull-Rom RGB -> Tiled VAE Encode) so the
    // high-res DiT refiner starts from a 100% on-manifold VAE latent with zero 8px/16px weave grid.
    const int sw = src_rgb.w;
    const int sh = src_rgb.h;
    const unsigned char* src = (const unsigned char*)src_rgb.data;

    ncnn::Mat dst_rgb(dw, dh, (size_t)3u, 3);
    unsigned char* dst = (unsigned char*)dst_rgb.data;

    const float scale_y = (float)sh / (float)dh;
    const float scale_x = (float)sw / (float)dw;

    // Precompute horizontal taps & weights
    std::vector<int> xs_tab((size_t)dw * 4);
    std::vector<float> tx_tab(dw);
    for (int x = 0; x < dw; ++x)
    {
        const float fx = (x + 0.5f) * scale_x - 0.5f;
        const int ix = (int)std::floor(fx);
        tx_tab[x] = fx - ix;
        for (int k = 0; k < 4; ++k)
            xs_tab[(size_t)x * 4 + k] = std::max(0, std::min(sw - 1, ix - 1 + k));
    }

    for (int y = 0; y < dh; ++y)
    {
        const float fy = (y + 0.5f) * scale_y - 0.5f;
        const int iy = (int)std::floor(fy);
        const float ty = fy - iy;
        int ys[4];
        for (int k = 0; k < 4; ++k)
            ys[k] = std::max(0, std::min(sh - 1, iy - 1 + k));

        unsigned char* out_row = dst + (size_t)y * dw * 3;
        for (int x = 0; x < dw; ++x)
        {
            const int* xs = xs_tab.data() + (size_t)x * 4;
            const float tx = tx_tab[x];
            for (int c = 0; c < 3; ++c)
            {
                float col_v[4];
                for (int ky = 0; ky < 4; ++ky)
                {
                    const unsigned char* rowp = src + (size_t)ys[ky] * sw * 3;
                    col_v[ky] = catmull_rom(
                        (float)rowp[xs[0] * 3 + c],
                        (float)rowp[xs[1] * 3 + c],
                        (float)rowp[xs[2] * 3 + c],
                        (float)rowp[xs[3] * 3 + c],
                        tx
                    );
                }
                float v = catmull_rom(col_v[0], col_v[1], col_v[2], col_v[3], ty) + 0.5f;
                if (v < 0.0f) v = 0.0f;
                if (v > 255.0f) v = 255.0f;
                out_row[x * 3 + c] = (unsigned char)v;
            }
        }
    }
    return dst_rgb;
}

static std::vector<int> build_tile_starts(int total, int tile, int min_overlap)
{
    if (total <= tile)
        return { 0 };
    const int max_stride = std::max(4, tile - min_overlap);
    const int n_tiles = (total - tile + max_stride - 1) / max_stride + 1;
    std::vector<int> starts(n_tiles);
    for (int i = 0; i < n_tiles; ++i)
    {
        int pos = (int)std::round((double)i * (double)(total - tile) / (double)(n_tiles - 1));
        pos = std::max(0, std::min(total - tile, pos));
        starts[i] = pos;
    }
    return starts;
}

static ncnn::Mat build_single_mode_table(const StreamMod& m)
{
    const int dim = m.shift.w;
    ncnn::Mat tab(dim, 3);
    const size_t bytes = (size_t)dim * sizeof(float);
    std::memcpy(tab.row(0), (const float*)m.shift, bytes);
    std::memcpy(tab.row(1), (const float*)m.scale1, bytes);
    std::memcpy(tab.row(2), (const float*)m.gate, bytes);
    return tab;
}

static ncnn::Mat build_joint_mod_table(
    const StreamMod& txt_m,
    const StreamMod& img_m,
    const StreamMod* cond_m
)
{
    const int dim = txt_m.shift.w;
    ncnn::Mat tab(dim, 9);
    const size_t bytes = (size_t)dim * sizeof(float);
    std::memcpy(tab.row(0), (const float*)txt_m.shift, bytes);
    std::memcpy(tab.row(1), (const float*)txt_m.scale1, bytes);
    std::memcpy(tab.row(2), (const float*)txt_m.gate, bytes);
    std::memcpy(tab.row(3), (const float*)img_m.shift, bytes);
    std::memcpy(tab.row(4), (const float*)img_m.scale1, bytes);
    std::memcpy(tab.row(5), (const float*)img_m.gate, bytes);
    if (cond_m)
    {
        std::memcpy(tab.row(6), (const float*)cond_m->shift, bytes);
        std::memcpy(tab.row(7), (const float*)cond_m->scale1, bytes);
        std::memcpy(tab.row(8), (const float*)cond_m->gate, bytes);
    }
    else
    {
        std::memset(tab.row(6), 0, bytes * 3);
    }
    return tab;
}

static void debug_mat_stats(const char* name, const ncnn::Mat& m)
{
    if (!std::getenv("FLUX3_DEBUG")) return;
    float mn = 1e30f, mx = -1e30f;
    double sum = 0.0;
    size_t nans = 0;
    const size_t n = m.total();
    const float* p = m;
    for (size_t i = 0; i < n; ++i)
    {
        float v = p[i];
        if (!std::isfinite(v)) { ++nans; continue; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
    }
    std::fprintf(stderr, "  [DEBUG] %-16s dims=%d (%dx%dx%d) min=%.4f max=%.4f mean=%.4f nans=%zu\n",
        name, m.dims, m.w, m.h, m.c, mn, mx, n > nans ? sum / (double)(n - nans) : 0.0, nans);
}

Flux3Pipeline::~Flux3Pipeline()
{
    unload_all();
}

void Flux3Pipeline::configure_quant_net(ncnn::Net& net)
{
    qwenimage::register_quant_gemm_layer(net);
    register_flux3_ops(net, &seg_ctx_);
    net.opt.num_threads = cfg_.num_threads > 0 ? cfg_.num_threads : 4;
#if NCNN_VULKAN
    const bool has_gpu = (cfg_.gpu_id >= 0 && cfg_.gpu_id < ncnn::get_gpu_count());
    if (has_gpu)
    {
        net.set_vulkan_device(cfg_.gpu_id);
        net.opt.use_vulkan_compute = true;
    }
#endif
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
#if NCNN_VULKAN
    if (has_gpu && ncnn::get_gpu_info(cfg_.gpu_id).support_bf16_storage())
    {
        net.opt.use_bf16_packed = true;
        net.opt.use_bf16_storage = true;
        net.opt.use_cooperative_matrix = true;
    }
#endif
    net.opt.use_local_pool_allocator = false;
}

bool Flux3Pipeline::init(const EngineConfig& cfg, std::string& err)
{
    cfg_ = cfg;
#if NCNN_VULKAN
    if (cfg_.gpu_id >= 0 && cfg_.gpu_id >= ncnn::get_gpu_count())
        cfg_.gpu_id = -1;
#endif
    if (!load_tokenizer(err))
        return false;
    if (!vae_.load_bn(cfg_.model_dir + "/vae/vae_bn.bin", err))
        return false;
    if (!time_mod_.load(cfg_.model_dir + "/transformer/time_mod.bin", err))
        return false;
    return true;
}

bool Flux3Pipeline::load_tokenizer(std::string& err)
{
    if (tokenizer_)
        return true;

    const std::string vocab_path = cfg_.model_dir + "/tokenizer/vocab.txt";
    const std::string merges_path = cfg_.model_dir + "/tokenizer/merges.txt";
    SpecialTokensConfig spec;
    spec.bos_token = "<|endoftext|>";
    spec.eos_token = "<|im_end|>";
    spec.pad_token = "<|endoftext|>";

    auto tok = std::make_unique<BpeTokenizer>(
        BpeTokenizer::LoadFromFiles(vocab_path, merges_path, spec, false, true, true)
    );
    if (tok->vocab_size() == 0)
    {
        err = "failed to load Qwen3 BPE tokenizer from " + vocab_path;
        return false;
    }
    tok->SetAdditionalSpecialTokens({ "<|endoftext|>", "<|im_start|>", "<|im_end|>" }, true);
    tokenizer_ = std::move(tok);
    return true;
}

bool Flux3Pipeline::load_text_encoder(std::string& err)
{
    if (te_loaded_)
        return true;
    configure_quant_net(text_encoder_);
    const std::string p = cfg_.model_dir + "/text_encoder/text_encoder.ncnn.param";
    const std::string b = cfg_.model_dir + "/text_encoder/text_encoder.ncnn.bin";
    if (text_encoder_.load_param(p.c_str()) != 0 || text_encoder_.load_model(b.c_str()) != 0)
    {
        err = "failed to load text_encoder from " + p;
        text_encoder_.clear();
        return false;
    }
    te_loaded_ = true;
    return true;
}

bool Flux3Pipeline::load_dit(bool need_cond, std::string& err)
{
    auto load_one = [&](ncnn::Net& net, const char* stem) -> bool {
        configure_quant_net(net);
        const std::string p = cfg_.model_dir + "/transformer/" + stem + ".ncnn.param";
        const std::string b = cfg_.model_dir + "/transformer/" + stem + ".ncnn.bin";
        if (net.load_param(p.c_str()) != 0 || net.load_model(b.c_str()) != 0)
        {
            err = "failed to load DiT subgraph " + p;
            net.clear();
            return false;
        }
        return true;
    };

    if (!time_mod_.is_loaded() && !time_mod_.load(cfg_.model_dir + "/transformer/time_mod.bin", err))
        return false;

    if (!dit_base_loaded_)
    {
        if (!load_one(early_txt_, "early_txt") ||
            !load_one(early_img_, "early_img") ||
            !load_one(single_blocks_, "single_blocks") ||
            !load_one(out_head_, "out_head"))
        {
            unload_dit();
            return false;
        }
#if NCNN_VULKAN
        if (cfg_.gpu_id >= 0)
            gpu_ops_.init(early_img_.vulkan_device(), early_img_.opt);
#endif
        dit_base_loaded_ = true;
    }

    if (need_cond && !dit_cond_loaded_)
    {
        if (!load_one(early_cond_, "early_cond"))
            return false;
        dit_cond_loaded_ = true;
    }
    return true;
}

void Flux3Pipeline::unload_text_encoder()
{
    text_encoder_.clear();
    te_loaded_ = false;
}

void Flux3Pipeline::unload_dit()
{
#if NCNN_VULKAN
    gpu_ops_.destroy();
#endif
    early_txt_.clear();
    early_img_.clear();
    early_cond_.clear();
    single_blocks_.clear();
    out_head_.clear();
    dit_base_loaded_ = false;
    dit_cond_loaded_ = false;
}

static constexpr size_t kMaxCachedConditions = 4;

static void append_u32(std::vector<uint8_t>& buf, uint32_t v)
{
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    buf.insert(buf.end(), b, b + 4);
}

static void append_i32(std::vector<uint8_t>& buf, int32_t v)
{
    append_u32(buf, static_cast<uint32_t>(v));
}

static bool read_u32(const uint8_t* data, size_t size, size_t& off, uint32_t& out)
{
    if (off + 4 > size) return false;
    out = static_cast<uint32_t>(data[off])
        | (static_cast<uint32_t>(data[off + 1]) << 8)
        | (static_cast<uint32_t>(data[off + 2]) << 16)
        | (static_cast<uint32_t>(data[off + 3]) << 24);
    off += 4;
    return true;
}

static bool read_i32(const uint8_t* data, size_t size, size_t& off, int32_t& out)
{
    uint32_t u = 0;
    if (!read_u32(data, size, off, u)) return false;
    out = static_cast<int32_t>(u);
    return true;
}

static void append_mat_f32(std::vector<uint8_t>& buf, const ncnn::Mat& m)
{
    if (m.empty()) return;
    const size_t row_bytes = static_cast<size_t>(m.w) * sizeof(float);
    const size_t old_sz = buf.size();
    buf.resize(old_sz + row_bytes * static_cast<size_t>(m.h));
    uint8_t* dst = buf.data() + old_sz;
    for (int r = 0; r < m.h; ++r)
    {
        std::memcpy(dst + static_cast<size_t>(r) * row_bytes, m.row(r), row_bytes);
    }
}

static bool read_mat_f32(const uint8_t* data, size_t size, size_t& off, int w, int h, ncnn::Mat& out)
{
    if (w <= 0 || h <= 0) return false;
    const size_t total_floats = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (total_floats / static_cast<size_t>(w) != static_cast<size_t>(h)) return false;
    const size_t total_bytes = total_floats * sizeof(float);
    if (total_bytes / sizeof(float) != total_floats || off + total_bytes > size) return false;
    out.create(w, h);
    if (out.empty()) return false;
    const size_t row_bytes = static_cast<size_t>(w) * sizeof(float);
    for (int r = 0; r < h; ++r)
    {
        std::memcpy(out.row(r), data + off + static_cast<size_t>(r) * row_bytes, row_bytes);
    }
    off += total_bytes;
    return true;
}

static bool serialize_fxc1(const CachedCondition& cond, std::vector<uint8_t>& out_blob, std::string& err)
{
    if (cond.prompt_embeds.empty() || cond.prompt_embeds.dims != 2)
    {
        err = "cannot serialize empty prompt_embeds";
        return false;
    }
    if (cond.is_edit && (cond.cond_tokens.empty() || cond.cond_tokens.dims != 2 || cond.ref_dims.empty()))
    {
        err = "cannot serialize incomplete edit condition";
        return false;
    }

    const size_t prompt_bytes = static_cast<size_t>(cond.prompt_embeds.w) * static_cast<size_t>(cond.prompt_embeds.h) * sizeof(float);
    const size_t cond_bytes = cond.is_edit
        ? static_cast<size_t>(cond.cond_tokens.w) * static_cast<size_t>(cond.cond_tokens.h) * sizeof(float)
        : 0u;
    out_blob.clear();
    out_blob.reserve(64u + cond.ref_dims.size() * 8u + prompt_bytes + cond_bytes);

    out_blob.push_back('F');
    out_blob.push_back('X');
    out_blob.push_back('C');
    out_blob.push_back('1');
    append_u32(out_blob, 1u);
    const uint32_t flags = (cond.is_edit ? 1u : 0u) | (cond.ref_crop.valid ? 2u : 0u);
    append_u32(out_blob, flags);
    append_i32(out_blob, cond.prompt_embeds.w);
    append_i32(out_blob, cond.prompt_embeds.h);
    append_i32(out_blob, cond.is_edit ? cond.cond_tokens.w : 0);
    append_i32(out_blob, cond.is_edit ? cond.cond_tokens.h : 0);
    append_i32(out_blob, cond.default_out_w);
    append_i32(out_blob, cond.default_out_h);
    append_i32(out_blob, cond.ref_crop.left);
    append_i32(out_blob, cond.ref_crop.top);
    append_i32(out_blob, cond.ref_crop.right);
    append_i32(out_blob, cond.ref_crop.bottom);
    append_u32(out_blob, static_cast<uint32_t>(cond.ref_dims.size()));
    for (const auto& rd : cond.ref_dims)
    {
        append_i32(out_blob, rd.first);
        append_i32(out_blob, rd.second);
    }
    append_mat_f32(out_blob, cond.prompt_embeds);
    if (cond.is_edit)
        append_mat_f32(out_blob, cond.cond_tokens);
    return true;
}

static bool deserialize_fxc1(
    const uint8_t* data,
    size_t size,
    const std::string& key,
    CachedCondition& out_cond,
    std::string& err
)
{
    if (!data || size < 56u)
    {
        err = "FXC1 condition blob is too small";
        return false;
    }
    if (data[0] != 'F' || data[1] != 'X' || data[2] != 'C' || data[3] != '1')
    {
        err = "invalid FXC1 condition magic";
        return false;
    }
    size_t off = 4;
    uint32_t version = 0, flags = 0, num_refs = 0;
    int32_t pw = 0, ph = 0, cw = 0, ch = 0, def_w = 0, def_h = 0;
    int32_t cl = 0, ct = 0, cr = 0, cb = 0;
    if (!read_u32(data, size, off, version) ||
        !read_u32(data, size, off, flags) ||
        !read_i32(data, size, off, pw) ||
        !read_i32(data, size, off, ph) ||
        !read_i32(data, size, off, cw) ||
        !read_i32(data, size, off, ch) ||
        !read_i32(data, size, off, def_w) ||
        !read_i32(data, size, off, def_h) ||
        !read_i32(data, size, off, cl) ||
        !read_i32(data, size, off, ct) ||
        !read_i32(data, size, off, cr) ||
        !read_i32(data, size, off, cb) ||
        !read_u32(data, size, off, num_refs))
    {
        err = "truncated FXC1 header";
        return false;
    }
    if (version != 1u)
    {
        err = "unsupported FXC1 version";
        return false;
    }
    if (pw <= 0 || ph <= 0 || pw > 65536 || ph > 16384 || num_refs > 10u)
    {
        err = "invalid FXC1 dimensions";
        return false;
    }

    CachedCondition cond;
    cond.key = key;
    cond.is_edit = (flags & 1u) != 0;
    cond.default_out_w = def_w;
    cond.default_out_h = def_h;
    cond.ref_crop.left = cl;
    cond.ref_crop.top = ct;
    cond.ref_crop.right = cr;
    cond.ref_crop.bottom = cb;
    cond.ref_crop.valid = (flags & 2u) != 0;

    cond.ref_dims.reserve(num_refs);
    int64_t expected_cond_h = 0;
    for (uint32_t i = 0; i < num_refs; ++i)
    {
        int32_t rlh = 0, rlw = 0;
        if (!read_i32(data, size, off, rlh) || !read_i32(data, size, off, rlw) || rlh <= 0 || rlw <= 0)
        {
            err = "invalid FXC1 ref_dims";
            return false;
        }
        cond.ref_dims.emplace_back(rlh, rlw);
        expected_cond_h += static_cast<int64_t>(rlh) * static_cast<int64_t>(rlw);
    }

    if (!read_mat_f32(data, size, off, pw, ph, cond.prompt_embeds))
    {
        err = "truncated FXC1 prompt_embeds";
        return false;
    }

    if (cond.is_edit)
    {
        if (cw != 128 || ch <= 0 || num_refs == 0 || expected_cond_h != static_cast<int64_t>(ch))
        {
            err = "invalid FXC1 edit condition shape";
            return false;
        }
        if (!read_mat_f32(data, size, off, cw, ch, cond.cond_tokens))
        {
            err = "truncated FXC1 cond_tokens";
            return false;
        }
        std::vector<ncnn::Mat> ref_cos_list, ref_sin_list;
        ref_cos_list.reserve(num_refs);
        ref_sin_list.reserve(num_refs);
        for (size_t idx = 0; idx < cond.ref_dims.size(); ++idx)
        {
            ncnn::Mat rcos, rsin;
            compute_flux3_image_rope(
                cond.ref_dims[idx].first,
                cond.ref_dims[idx].second,
                -(1 + static_cast<int>(idx)),
                rcos,
                rsin,
                0.5f
            );
            ref_cos_list.push_back(std::move(rcos));
            ref_sin_list.push_back(std::move(rsin));
        }
        cond.cond_cos = concat_rope_seq(ref_cos_list);
        cond.cond_sin = concat_rope_seq(ref_sin_list);
    }

    out_cond = std::move(cond);
    return true;
}

void Flux3Pipeline::unload_all()
{
    unload_text_encoder();
    unload_dit();
    vae_.unload_all();
    time_mod_.unload();
    condition_cache_.clear();
}

const CachedCondition* Flux3Pipeline::find_cached_condition(const std::string& key, bool is_edit) const
{
    if (key.empty()) return nullptr;
    for (const auto& entry : condition_cache_)
    {
        if (entry.key == key && entry.is_edit == is_edit)
            return &entry;
    }
    return nullptr;
}

void Flux3Pipeline::store_cached_condition(CachedCondition cond)
{
    if (cond.key.empty()) return;
    for (auto it = condition_cache_.begin(); it != condition_cache_.end(); ++it)
    {
        if (it->key == cond.key && it->is_edit == cond.is_edit)
        {
            condition_cache_.erase(it);
            break;
        }
    }
    if (condition_cache_.size() >= kMaxCachedConditions)
        condition_cache_.erase(condition_cache_.begin());
    condition_cache_.push_back(std::move(cond));
}

bool Flux3Pipeline::has_condition(const std::string& condition_key, bool is_edit) const
{
    return find_cached_condition(condition_key, is_edit) != nullptr;
}

bool Flux3Pipeline::encode_condition(
    const GenerateParams& params,
    const std::string& condition_key,
    std::vector<uint8_t>& out_blob,
    bool& out_is_edit,
    bool& out_cache_hit,
    Timings& timings,
    std::string& err
)
{
    cancel_requested_.store(false, std::memory_order_relaxed);
    timings = Timings{};
    out_cache_hit = false;
    const auto t_total = Clock::now();

    const bool has_cond = !params.ref_images.empty();
    out_is_edit = has_cond;

    if (!condition_key.empty())
    {
        if (const CachedCondition* cached = find_cached_condition(condition_key, has_cond))
        {
            if (!serialize_fxc1(*cached, out_blob, err))
                return false;
            out_cache_hit = true;
            timings.total_ms = elapsed_ms(t_total);
            return true;
        }
    }

    uint32_t vram_budget_mib = 0;
#if NCNN_VULKAN
    if (cfg_.gpu_id >= 0 && cfg_.gpu_id < ncnn::get_gpu_count())
        vram_budget_mib = ncnn::get_gpu_device(cfg_.gpu_id)->get_heap_budget();
#endif
    const bool tight_vram = cfg_.low_vram || (vram_budget_mib > 0 && vram_budget_mib < 15000u);

    // If this node previously loaded DiT locally and VRAM is tight, free DiT before TE;
    // keep text_encoder_ hot-resident on dedicated encoder nodes (e.g. Apple Silicon Mac Mini).
    if (tight_vram && dit_base_loaded_)
        unload_dit();

    CachedCondition cond;
    cond.key = condition_key;
    cond.is_edit = has_cond;

    {
        const auto t0 = Clock::now();
        if (!encode_prompt(params.prompt, cond.prompt_embeds, err))
            return false;
        debug_mat_stats("prompt_embeds", cond.prompt_embeds);
        timings.text_encoder_ms = elapsed_ms(t0);
    }

    if (cancel_requested_.load(std::memory_order_relaxed))
    {
        err = "cancelled";
        return false;
    }

    if (has_cond)
    {
        const auto t0 = Clock::now();
        std::vector<ncnn::Mat> processed_refs;
        preprocess_reference_images(params.ref_images, processed_refs, cond.ref_crop);
        if (!processed_refs.empty())
        {
            cond.default_out_w = processed_refs[0].w;
            cond.default_out_h = processed_refs[0].h;
        }

        if (!vae_.load_encoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
            return false;

        std::vector<ncnn::Mat> ref_tok_list, ref_cos_list, ref_sin_list;
        for (size_t idx = 0; idx < processed_refs.size(); ++idx)
        {
            if (cancel_requested_.load(std::memory_order_relaxed))
            {
                err = "cancelled";
                return false;
            }
            ncnn::Mat rtok;
            int rlh = 0, rlw = 0;
            if (!vae_.encode_to_tokens(processed_refs[idx], rtok, rlh, rlw, err))
                return false;
            ncnn::Mat rcos, rsin;
            compute_flux3_image_rope(rlh, rlw, -(1 + static_cast<int>(idx)), rcos, rsin, 0.5f);
            cond.ref_dims.emplace_back(rlh, rlw);
            ref_tok_list.push_back(std::move(rtok));
            ref_cos_list.push_back(std::move(rcos));
            ref_sin_list.push_back(std::move(rsin));
        }

        cond.cond_tokens = concat_tokens_seq(ref_tok_list);
        cond.cond_cos = concat_rope_seq(ref_cos_list);
        cond.cond_sin = concat_rope_seq(ref_sin_list);

        if (cfg_.low_vram || !cfg_.keep_resident)
            vae_.unload_encoder();
        timings.vae_encoder_ms = elapsed_ms(t0);
    }

    if (!serialize_fxc1(cond, out_blob, err))
        return false;

    if (cfg_.keep_resident && !condition_key.empty())
        store_cached_condition(std::move(cond));

    if (!cfg_.keep_resident || cfg_.low_vram)
        unload_text_encoder();

    timings.total_ms = elapsed_ms(t_total);
    return true;
}

bool Flux3Pipeline::is_loaded() const
{
    return te_loaded_ || dit_base_loaded_ || vae_.encoder_loaded() || vae_.decoder_loaded();
}

bool Flux3Pipeline::encode_prompt(const std::string& prompt, ncnn::Mat& prompt_embeds, std::string& err)
{
    const auto t_load0 = Clock::now();
    if (!load_tokenizer(err) || !load_text_encoder(err))
        return false;
    const double te_load_ms = elapsed_ms(t_load0);
    const auto t_comp0 = Clock::now();

    // Exact FLUX.3 Qwen3-VL chat template (no system prompt)
    const std::string formatted = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<int> ids = tokenizer_->encode(formatted, false, false, false, false);
    if (ids.empty())
    {
        err = "tokenizer produced empty token sequence";
        return false;
    }

    const int max_seq = 8192;
    const int pad_multiple = 80;
    if ((int)ids.size() > max_seq)
        ids.resize(max_seq);

    const int real_len = (int)ids.size();
    const int padded_len = std::min(((real_len + pad_multiple - 1) / pad_multiple) * pad_multiple, max_seq);
    const int pad_id = tokenizer_->special_ids().pad_id >= 0 ? tokenizer_->special_ids().pad_id : 151643;
    ids.resize(padded_len, pad_id);

    // Input token IDs [padded_len] (int32 stored in ncnn::Mat)
    ncnn::Mat ids_mat(padded_len);
    int* ids_ptr = (int*)ids_mat.data;
    for (int i = 0; i < padded_len; ++i)
        ids_ptr[i] = ids[i];

    // Causal attention mask [padded_len, padded_len] (mask pad keys inside Qwen3-VL)
    ncnn::Mat mask_mat(padded_len, padded_len);
    for (int i = 0; i < padded_len; ++i)
    {
        float* row = mask_mat.row(i);
        for (int j = 0; j < padded_len; ++j)
            row[j] = (j <= i && j < real_len) ? 0.0f : -1e9f;
    }

    // Position IDs: pad positions MUST be 1 to match FLUX.3 training environment (transformers 4.57)
    std::vector<int> pos_ids(padded_len);
    for (int i = 0; i < padded_len; ++i)
        pos_ids[i] = (i < real_len) ? i : 1;

    ncnn::Mat cos_mat, sin_mat;
    compute_qwen3_text_rope(pos_ids, cos_mat, sin_mat);

#if NCNN_VULKAN
    std::unique_ptr<ncnn::VkBlobAllocator> te_blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> te_staging_alloc;
    if (const ncnn::VulkanDevice* vkdev = text_encoder_.vulkan_device())
    {
        te_blob_alloc.reset(new ncnn::VkBlobAllocator(vkdev));
        te_staging_alloc.reset(new ncnn::VkStagingAllocator(vkdev));
    }
#endif
    {
        ncnn::Extractor ex = text_encoder_.create_extractor();
#if NCNN_VULKAN
        if (te_blob_alloc && te_staging_alloc)
        {
            ex.set_blob_vkallocator(te_blob_alloc.get());
            ex.set_workspace_vkallocator(te_blob_alloc.get());
            ex.set_staging_vkallocator(te_staging_alloc.get());
        }
#endif
        if (ex.input("in0", ids_mat) != 0 ||
            ex.input("in1", mask_mat) != 0 ||
            ex.input("in2", cos_mat) != 0 ||
            ex.input("in3", sin_mat) != 0 ||
            ex.extract("out0", prompt_embeds) != 0)
        {
            err = "text_encoder inference failed";
            return false;
        }
    }
    if (std::getenv("FLUX3_PROFILE") != nullptr)
    {
        std::fprintf(stderr, "[PROFILE] te_load=%.0fms | te_compute=%.0fms (seq=%d)\n",
            te_load_ms, elapsed_ms(t_comp0), padded_len);
    }
    return true;
}

bool Flux3Pipeline::generate(
    const GenerateParams& params,
    ncnn::Mat& out_rgb,
    Timings& timings,
    std::string& err,
    const ProgressCallback& progress_cb
)
{
    cancel_requested_.store(false, std::memory_order_relaxed);
    timings = Timings{};
    const auto t_total = Clock::now();

    const bool has_precomputed_blob =
        (params.precomputed_condition_data != nullptr && params.precomputed_condition_size > 0);
    const bool has_precomputed_key = !params.precomputed_condition_key.empty();
    const bool use_precomputed = has_precomputed_blob || has_precomputed_key;

    bool has_cond = use_precomputed ? params.precomputed_condition_is_edit : !params.ref_images.empty();
    const int steps = params.steps > 0 ? params.steps : 16;

    // Query GPU heap budget (MiB) once so 12 GB GPUs (e.g. RTX 3060 under WDDM) never
    // pin Q8/Q8_SQ TE (3.8 GB) + DiT (5.5 GB) + untiled VAE (2.5 GB) simultaneously.
    uint32_t vram_budget_mib = 0;
#if NCNN_VULKAN
    if (cfg_.gpu_id >= 0 && cfg_.gpu_id < ncnn::get_gpu_count())
        vram_budget_mib = ncnn::get_gpu_device(cfg_.gpu_id)->get_heap_budget();
#endif
    const bool tight_vram = cfg_.low_vram || (vram_budget_mib > 0 && vram_budget_mib < 15000u);

    ncnn::Mat prompt_embeds;
    ReferenceCrop ref_crop;
    ncnn::Mat cond_tokens;
    ncnn::Mat cond_cos, cond_sin;
    int out_w = params.width;
    int out_h = params.height;
    const bool user_specified_size = (out_w > 0 && out_h > 0);

    if (use_precomputed)
    {
        // Decoupled denoise path: skip TE & VAE encoder completely so 5.5 GB Q8_SQ DiT stays
        // permanently hot-resident in 12 GB VRAM without TE <-> DiT eviction cycles!
        if (tight_vram && te_loaded_)
            unload_text_encoder();

        CachedCondition decoded;
        const CachedCondition* active_cond = nullptr;
        if (has_precomputed_blob)
        {
            if (!deserialize_fxc1(
                    params.precomputed_condition_data,
                    params.precomputed_condition_size,
                    params.precomputed_condition_key,
                    decoded,
                    err))
            {
                return false;
            }
            has_cond = decoded.is_edit;
            if (cfg_.keep_resident && !params.precomputed_condition_key.empty())
            {
                store_cached_condition(std::move(decoded));
                active_cond = find_cached_condition(params.precomputed_condition_key, has_cond);
            }
            else
            {
                active_cond = &decoded;
            }
        }
        else
        {
            active_cond = find_cached_condition(params.precomputed_condition_key, has_cond);
            if (!active_cond)
            {
                err = "precomputed condition key not found in local cache";
                return false;
            }
        }

        prompt_embeds = active_cond->prompt_embeds;
        has_cond = active_cond->is_edit;
        if (has_cond)
        {
            cond_tokens = active_cond->cond_tokens;
            cond_cos = active_cond->cond_cos;
            cond_sin = active_cond->cond_sin;
            ref_crop = active_cond->ref_crop;
            if (!user_specified_size && active_cond->default_out_w > 0 && active_cond->default_out_h > 0)
            {
                out_w = active_cond->default_out_w;
                out_h = active_cond->default_out_h;
            }
        }
    }
    else
    {
        // 1. Encode Prompt locally
        // On <= 12 GB GPUs, never hold resident DiT (5.5 GB) alongside Q8/Q8_SQ TE (3.8 GB) during prompt encoding.
        if (tight_vram && dit_base_loaded_)
            unload_dit();
        {
            const auto t0 = Clock::now();
            if (!encode_prompt(params.prompt, prompt_embeds, err))
                return false;
            debug_mat_stats("prompt_embeds", prompt_embeds);
            timings.text_encoder_ms = elapsed_ms(t0);
        }
        if (tight_vram)
            unload_text_encoder();

        if (cancel_requested_.load(std::memory_order_relaxed))
        {
            err = "cancelled";
            return false;
        }

        // 2. Encode Reference Images locally (if Edit mode)
        if (has_cond)
        {
            const auto t0 = Clock::now();
            std::vector<ncnn::Mat> processed_refs;
            preprocess_reference_images(params.ref_images, processed_refs, ref_crop);

            if (!user_specified_size && !processed_refs.empty())
            {
                out_w = processed_refs[0].w;
                out_h = processed_refs[0].h;
            }

            if (!vae_.load_encoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
                return false;

            std::vector<ncnn::Mat> ref_tok_list, ref_cos_list, ref_sin_list;
            for (size_t idx = 0; idx < processed_refs.size(); ++idx)
            {
                ncnn::Mat rtok;
                int rlh = 0, rlw = 0;
                if (!vae_.encode_to_tokens(processed_refs[idx], rtok, rlh, rlw, err))
                    return false;
                ncnn::Mat rcos, rsin;
                compute_flux3_image_rope(rlh, rlw, -(1 + (int)idx), rcos, rsin, 0.5f);
                ref_tok_list.push_back(std::move(rtok));
                ref_cos_list.push_back(std::move(rcos));
                ref_sin_list.push_back(std::move(rsin));
            }

            cond_tokens = concat_tokens_seq(ref_tok_list);
            cond_cos = concat_rope_seq(ref_cos_list);
            cond_sin = concat_rope_seq(ref_sin_list);

            if (tight_vram)
                vae_.unload_encoder();
            timings.vae_encoder_ms = elapsed_ms(t0);
        }
    }

    if (out_w <= 0) out_w = 1024;
    if (out_h <= 0) out_h = 1024;
    out_w = std::max(64, (out_w / 16) * 16);
    out_h = std::max(64, (out_h / 16) * 16);

    const int hr_lw = out_w / 16;
    const int hr_lh = out_h / 16;
    // Generate up to ~1.64 MP (1280x1280, covering 896x1184, 1024x1280, 1344x768) natively in one pass;
    // only engage the pixel-space HR pyramid for genuine 2K/4K targets to avoid unnecessary VAE round-trip softening.
    const bool use_progressive_hr = (!has_cond) && ((long long)out_w * out_h > 1280LL * 1280LL);

    int lw = hr_lw;
    int lh = hr_lh;
    if (use_progressive_hr)
    {
        const double scale = std::sqrt((1024.0 * 1024.0) / ((double)out_w * (double)out_h));
        int bw = std::max(64, ((int)(out_w * scale) / 32) * 32);
        int bh = std::max(64, ((int)(out_h * scale) / 32) * 32);
        lw = bw / 16;
        lh = bh / 16;
    }
    const int seq_img = lh * lw;
    const int seq_txt = prompt_embeds.h;
    const int seq_cond = has_cond ? cond_tokens.h : 0;

    // 3. Prepare 4-axis RoPE and initial Gaussian noise latents
    ncnn::Mat txt_cos, txt_sin, img_cos, img_sin;
    compute_flux3_text_rope(seq_txt, txt_cos, txt_sin);
    compute_flux3_image_rope(lh, lw, 0, img_cos, img_sin, 0.5f);

    ncnn::Mat joint_cos, joint_sin;
    if (has_cond)
    {
        joint_cos = concat_rope_seq({ txt_cos, img_cos, cond_cos });
        joint_sin = concat_rope_seq({ txt_sin, img_sin, cond_sin });
    }
    else
    {
        joint_cos = concat_rope_seq({ txt_cos, img_cos });
        joint_sin = concat_rope_seq({ txt_sin, img_sin });
    }

    ncnn::Mat latents(128, seq_img);
    {
        std::mt19937_64 rng(params.seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        float* ptr = latents;
        const size_t n = latents.total();
        for (size_t i = 0; i < n; ++i)
            ptr[i] = dist(rng);
    }

    // 4. DiT Flow-Map Denoising Loop
    {
        const auto t0 = Clock::now();
        if (!load_dit(has_cond, err))
            return false;
        // Ensure DiT weights are unloaded on early-return error/cancel paths when VRAM is tight
        // so failed jobs never leave multi-GB subgraphs pinned across engine switches.
        struct DitUnloadGuard {
            Flux3Pipeline* self;
            bool should_unload;
            ~DitUnloadGuard() {
                if (should_unload)
                    self->unload_dit();
            }
        } dit_guard{ this, cfg_.low_vram || !cfg_.keep_resident };
        const double dit_load_ms = elapsed_ms(t0);
        const bool do_prof = std::getenv("FLUX3_PROFILE") != nullptr;
        double p_tmod = 0, p_etxt = 0, p_eimg = 0, p_econd = 0, p_prep = 0, p_single = 0, p_head = 0;

        const std::vector<float> sigmas = build_flux3_sigmas(steps, 6.93f);
        std::vector<StepModulations> all_mods;
        {
            auto ts = Clock::now();
            time_mod_.compute_all(sigmas, has_cond, all_mods);
            if (do_prof) p_tmod += elapsed_ms(ts);
        }

#if NCNN_VULKAN
        const bool use_gpu_resident = (cfg_.gpu_id >= 0) && gpu_ops_.is_ready() && early_img_.vulkan_device() != nullptr;
#else
        const bool use_gpu_resident = false;
#endif

#if NCNN_VULKAN
        if (use_gpu_resident)
        {
            const ncnn::VulkanDevice* vkdev = early_img_.vulkan_device();
            // Separate persistent loop-state allocator from transient Extractor scratch allocator
            // so long-lived TaylorSeer/latent buffers never pin or fragment single_blocks_'s slab!
            ncnn::VkAllocator* persist_alloc = vkdev->acquire_blob_allocator();
            ncnn::VkAllocator* scratch_alloc = vkdev->acquire_blob_allocator();
            ncnn::VkAllocator* staging_alloc = vkdev->acquire_staging_allocator();
            struct AllocGuard {
                const ncnn::VulkanDevice* dev;
                ncnn::VkAllocator* persist;
                ncnn::VkAllocator* scratch;
                ncnn::VkAllocator* staging;
                ~AllocGuard() {
                    // Explicitly release Vulkan slabs before returning allocators to VulkanDevice's pool;
                    // reclaim_*_allocator alone keeps slabs resident forever inside the pinned DLL.
                    persist->clear();
                    scratch->clear();
                    staging->clear();
                    dev->reclaim_blob_allocator(persist);
                    dev->reclaim_blob_allocator(scratch);
                    dev->reclaim_staging_allocator(staging);
                }
            } alloc_guard{ vkdev, persist_alloc, scratch_alloc, staging_alloc };

            ncnn::Option opt_dit = early_img_.opt;
            opt_dit.blob_vkallocator = persist_alloc;
            opt_dit.workspace_vkallocator = persist_alloc;
            opt_dit.staging_vkallocator = staging_alloc;

            ncnn::Option opt_f32 = opt_dit;
            opt_f32.use_bf16_packed = false;
            opt_f32.use_bf16_storage = false;
            opt_f32.use_fp16_packed = false;
            opt_f32.use_fp16_storage = false;

            auto bind_allocs = [&](ncnn::Extractor& ex) {
                ex.set_blob_vkallocator(scratch_alloc);
                ex.set_workspace_vkallocator(scratch_alloc);
                ex.set_staging_vkallocator(staging_alloc);
            };

            // Upload all static inputs + initial latents ONCE before the denoising loop
            ncnn::VkMat prompt_vk, txt_cos_vk, txt_sin_vk;
            ncnn::VkMat img_cos_vk, img_sin_vk, joint_cos_vk, joint_sin_vk;
            ncnn::VkMat cond_vk, cond_cos_vk, cond_sin_vk;
            ncnn::VkMat latents_in_vk, latents_f32_vk;
            // TaylorSeer GPU-resident residual cache state
            const int cache_interval = std::max(1, params.cache_interval);
            ncnn::VkMat taylor_zero_vk, taylor_delta_vk, taylor_tmp_vk, taylor_deriv_vk;
            int last_anchor_step = -1000;
            float last_anchor_sigma = 0.0f;
            bool has_delta = false;
            bool has_deriv = false;
            int single_ran_count = 0;

            {
                auto ts = Clock::now();
                ncnn::VkCompute cmd(vkdev);
                cmd.record_upload(prompt_embeds, prompt_vk, opt_dit);
                cmd.record_upload(txt_cos, txt_cos_vk, opt_dit);
                cmd.record_upload(txt_sin, txt_sin_vk, opt_dit);
                cmd.record_upload(img_cos, img_cos_vk, opt_dit);
                cmd.record_upload(img_sin, img_sin_vk, opt_dit);
                cmd.record_upload(joint_cos, joint_cos_vk, opt_dit);
                cmd.record_upload(joint_sin, joint_sin_vk, opt_dit);
                if (has_cond)
                {
                    cmd.record_upload(cond_tokens, cond_vk, opt_dit);
                    cmd.record_upload(cond_cos, cond_cos_vk, opt_dit);
                    cmd.record_upload(cond_sin, cond_sin_vk, opt_dit);
                }
                const int lat_ep = (seq_img % 4 == 0) ? 4 : 1;
                ncnn::Mat lat_packed = latents;
                if (lat_ep == 4)
                    ncnn::convert_packing(latents, lat_packed, 4, opt_f32);
                cmd.record_upload(lat_packed, latents_in_vk, opt_dit);
                cmd.record_upload(lat_packed, latents_f32_vk, opt_f32);
                if (cache_interval > 1)
                {
                    ncnn::Mat zmat(128, seq_img);
                    zmat.fill(0.0f);
                    ncnn::Mat z_packed = zmat;
                    if (lat_ep == 4)
                        ncnn::convert_packing(zmat, z_packed, 4, opt_f32);
                    cmd.record_upload(z_packed, taylor_zero_vk, opt_dit);
                }
                if (cmd.submit_and_wait() != 0)
                {
                    err = "failed to upload initial DiT tensors to GPU";
                    return false;
                }
                if (do_prof) p_prep += elapsed_ms(ts);
            }

            for (int step = 0; step < steps; ++step)
            {
                if (cancel_requested_.load(std::memory_order_relaxed))
                {
                    err = "cancelled";
                    return false;
                }

                const float sigma_curr = sigmas[step];
                const float sigma_next = sigmas[step + 1];
                const StepModulations& mods = all_mods[step];

                const bool run_full = (cache_interval <= 1) ||
                                      (step <= 1) ||
                                      (step == steps - 1) ||
                                      !has_delta ||
                                      ((step - last_anchor_step) >= cache_interval);

                if (!run_full)
                {
                    auto ts = Clock::now();
                    ncnn::VkMat velocity_vk;
                    velocity_vk.create(taylor_zero_vk.w, taylor_zero_vk.h, taylor_zero_vk.elemsize, taylor_zero_vk.elempack, persist_alloc);
                    if (velocity_vk.empty())
                    {
                        err = "OOM allocating TaylorSeer velocity_vk";
                        return false;
                    }
                    ncnn::VkCompute cmd(vkdev);
                    const float dt_cache = sigma_curr - last_anchor_sigma;
                    gpu_ops_.record_taylor_predict(
                        taylor_zero_vk,
                        taylor_delta_vk,
                        taylor_deriv_vk,
                        velocity_vk,
                        dt_cache,
                        has_deriv ? 1 : 0,
                        cmd
                    );
                    const float dt = sigma_next - sigma_curr;
                    gpu_ops_.record_euler_step(latents_f32_vk, velocity_vk, latents_in_vk, dt, cmd);
                    if (cmd.submit_and_wait() != 0)
                    {
                        err = "TaylorSeer full-DiT predict/euler GPU submit failed";
                        return false;
                    }
                    if (do_prof)
                    {
                        const double sms = elapsed_ms(ts);
                        p_single += sms;
                        std::fprintf(stderr, "  [step %d] dit=CACHE %.0fms\n", step + 1, sms);
                    }
                    if (progress_cb)
                        progress_cb(step + 1, steps);
                    continue;
                }

                ++single_ran_count;

                // Stage 1: Early Per-Mode Blocks (all rows use mode 0 in 3-row mod_table)
                seg_ctx_.seq_txt = 1 << 30;
                seg_ctx_.seq_txt_img = 1 << 30;

                ncnn::VkMat h_txt_vk;
                {
                    auto ts = Clock::now();
                    ncnn::Mat etxt_mod = build_single_mode_table(mods.early_txt);
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::Extractor ex = early_txt_.create_extractor();
                    bind_allocs(ex);
                    if (ex.input("in0", prompt_vk) != 0 ||
                        ex.input("mod_table", etxt_mod) != 0 ||
                        ex.input("cos", txt_cos_vk) != 0 ||
                        ex.input("sin", txt_sin_vk) != 0 ||
                        ex.extract("out0", h_txt_vk, cmd) != 0 ||
                        cmd.submit_and_wait() != 0)
                    {
                        err = "early_txt GPU inference failed";
                        return false;
                    }
                    if (do_prof) p_etxt += elapsed_ms(ts);
                }

                ncnn::VkMat h_img_vk;
                {
                    auto ts = Clock::now();
                    ncnn::Mat eimg_mod = build_single_mode_table(mods.early_img);
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::Extractor ex = early_img_.create_extractor();
                    bind_allocs(ex);
                    if (ex.input("in0", latents_in_vk) != 0 ||
                        ex.input("mod_table", eimg_mod) != 0 ||
                        ex.input("cos", img_cos_vk) != 0 ||
                        ex.input("sin", img_sin_vk) != 0 ||
                        ex.extract("out0", h_img_vk, cmd) != 0 ||
                        cmd.submit_and_wait() != 0)
                    {
                        err = "early_img GPU inference failed";
                        return false;
                    }
                    if (do_prof) p_eimg += elapsed_ms(ts);
                }

                ncnn::VkMat h_cond_vk;
                if (has_cond)
                {
                    auto ts = Clock::now();
                    ncnn::Mat econd_mod = build_single_mode_table(mods.early_cond);
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::Extractor ex = early_cond_.create_extractor();
                    bind_allocs(ex);
                    if (ex.input("in0", cond_vk) != 0 ||
                        ex.input("mod_table", econd_mod) != 0 ||
                        ex.input("cos", cond_cos_vk) != 0 ||
                        ex.input("sin", cond_sin_vk) != 0 ||
                        ex.extract("out0", h_cond_vk, cmd) != 0 ||
                        cmd.submit_and_wait() != 0)
                    {
                        err = "early_cond GPU inference failed";
                        return false;
                    }
                    if (do_prof) p_econd += elapsed_ms(ts);
                }

                // Stage 2: Zero-PCIe GPU concat + 28 Joint Single-Stream Blocks
                // Normalize elempack when streams disagree (e.g. multi-ref seq_cond % 4 != 0 -> pack1
                // while txt/img are pack4), otherwise row counts and byte strides diverge and corrupt h_joint_vk.
                ncnn::VkMat h_joint_vk;
                {
                    auto ts = Clock::now();
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::Option opt_scratch = opt_dit;
                    opt_scratch.blob_vkallocator = scratch_alloc;
                    opt_scratch.workspace_vkallocator = scratch_alloc;

                    const bool same_ep = (h_txt_vk.elempack == h_img_vk.elempack) &&
                                         (!has_cond || h_cond_vk.elempack == h_txt_vk.elempack);
                    ncnn::VkMat h_txt_use = h_txt_vk;
                    ncnn::VkMat h_img_use = h_img_vk;
                    ncnn::VkMat h_cond_use = h_cond_vk;
                    if (!same_ep)
                    {
                        if (h_txt_use.elempack != 1)
                            vkdev->convert_packing(h_txt_vk, h_txt_use, 1, cmd, opt_scratch);
                        if (h_img_use.elempack != 1)
                            vkdev->convert_packing(h_img_vk, h_img_use, 1, cmd, opt_scratch);
                        if (has_cond && h_cond_use.elempack != 1)
                            vkdev->convert_packing(h_cond_vk, h_cond_use, 1, cmd, opt_scratch);
                    }

                    const int joint_h = h_txt_use.h + h_img_use.h + (has_cond ? h_cond_use.h : 0);
                    const int total_seq = seq_txt + seq_img + (has_cond ? seq_cond : 0);
                    const bool repack_joint_p4 = (!same_ep) && opt_dit.use_packing_layout && (total_seq % 4 == 0);
                    ncnn::VkMat h_joint_raw;
                    h_joint_raw.create(
                        h_txt_use.w,
                        joint_h,
                        h_txt_use.elemsize,
                        h_txt_use.elempack,
                        repack_joint_p4 ? scratch_alloc : persist_alloc
                    );
                    if (h_joint_raw.empty())
                    {
                        err = "OOM allocating h_joint_vk";
                        return false;
                    }
                    gpu_ops_.record_copy_rows(h_txt_use, 0, h_joint_raw, 0, h_txt_use.h, cmd);
                    gpu_ops_.record_copy_rows(h_img_use, 0, h_joint_raw, h_txt_use.h, h_img_use.h, cmd);
                    if (has_cond)
                        gpu_ops_.record_copy_rows(h_cond_use, 0, h_joint_raw, h_txt_use.h + h_img_use.h, h_cond_use.h, cmd);

                    if (repack_joint_p4)
                        vkdev->convert_packing(h_joint_raw, h_joint_vk, 4, cmd, opt_dit);
                    else
                        h_joint_vk = h_joint_raw;

                    if (cmd.submit_and_wait() != 0)
                    {
                        err = "GPU concat failed";
                        return false;
                    }
                    if (do_prof) p_prep += elapsed_ms(ts);
                }
                h_txt_vk.release();
                h_img_vk.release();
                h_cond_vk.release();
                if (tight_vram && has_cond && (seq_img + seq_cond) > 6000)
                    scratch_alloc->clear();

                seg_ctx_.seq_txt = seq_txt;
                seg_ctx_.seq_txt_img = seq_txt + seq_img;

                ncnn::VkMat out_joint_vk;
                {
                    auto ts = Clock::now();
                    ncnn::Mat joint_mod = build_joint_mod_table(
                        mods.single_txt,
                        mods.single_img,
                        has_cond ? &mods.single_cond : nullptr
                    );
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::Extractor ex = single_blocks_.create_extractor();
                    bind_allocs(ex);
                    if (ex.input("in0", h_joint_vk) != 0 ||
                        ex.input("mod_table", joint_mod) != 0 ||
                        ex.input("cos", joint_cos_vk) != 0 ||
                        ex.input("sin", joint_sin_vk) != 0 ||
                        ex.extract("out0", out_joint_vk, cmd) != 0 ||
                        cmd.submit_and_wait() != 0)
                    {
                        err = "single_blocks GPU inference failed";
                        return false;
                    }
                    if (do_prof)
                    {
                        const double sms = elapsed_ms(ts);
                        p_single += sms;
                        std::fprintf(stderr, "  [step %d] single=FULL %.0fms\n", step + 1, sms);
                    }
                }
                h_joint_vk.release();

                // Stage 3: Zero-PCIe GPU slice + out_head + TaylorSeer velocity update + FP32 Euler update
                {
                    auto ts = Clock::now();
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::Option opt_scratch = opt_dit;
                    opt_scratch.blob_vkallocator = scratch_alloc;
                    opt_scratch.workspace_vkallocator = scratch_alloc;

                    ncnn::VkMat out_joint_use = out_joint_vk;
                    int slice_txt_h = 0;
                    int slice_img_h = 0;
                    if (out_joint_use.elempack == 4 && (seq_txt % 4 == 0) && (seq_img % 4 == 0))
                    {
                        slice_txt_h = seq_txt / 4;
                        slice_img_h = seq_img / 4;
                    }
                    else
                    {
                        if (out_joint_use.elempack != 1)
                            vkdev->convert_packing(out_joint_vk, out_joint_use, 1, cmd, opt_scratch);
                        slice_txt_h = seq_txt;
                        slice_img_h = seq_img;
                    }

                    const int target_img_ep = latents_f32_vk.elempack;
                    const bool repack_slice = (out_joint_use.elempack != target_img_ep);
                    ncnn::VkMat img_slice_raw;
                    img_slice_raw.create(
                        out_joint_use.w,
                        slice_img_h,
                        out_joint_use.elemsize,
                        out_joint_use.elempack,
                        repack_slice ? scratch_alloc : persist_alloc
                    );
                    if (img_slice_raw.empty())
                    {
                        err = "OOM allocating img_slice_vk";
                        return false;
                    }
                    gpu_ops_.record_copy_rows(out_joint_use, slice_txt_h, img_slice_raw, 0, slice_img_h, cmd);

                    ncnn::VkMat img_slice_vk;
                    if (repack_slice)
                        vkdev->convert_packing(img_slice_raw, img_slice_vk, target_img_ep, cmd, opt_dit);
                    else
                        img_slice_vk = img_slice_raw;

                    ncnn::VkMat velocity_vk;
                    ncnn::Extractor ex = out_head_.create_extractor();
                    bind_allocs(ex);
                    if (ex.input("in0", img_slice_vk) != 0 ||
                        ex.input("out_scale1", mods.out_scale1) != 0 ||
                        ex.input("out_shift", mods.out_shift) != 0 ||
                        ex.extract("out0", velocity_vk, cmd) != 0)
                    {
                        err = "out_head GPU inference failed";
                        return false;
                    }
                    if (cache_interval > 1 && step < steps - 1)
                    {
                        if (taylor_tmp_vk.empty())
                            taylor_tmp_vk.create(velocity_vk.w, velocity_vk.h, velocity_vk.elemsize, velocity_vk.elempack, persist_alloc);
                        if (taylor_deriv_vk.empty())
                            taylor_deriv_vk.create(velocity_vk.w, velocity_vk.h, velocity_vk.elemsize, velocity_vk.elempack, persist_alloc);
                        const float d_sigma = sigma_curr - last_anchor_sigma;
                        const float inv_dt_damped = (has_delta && std::fabs(d_sigma) > 1e-6f) ? (0.75f / d_sigma) : 0.0f;
                        gpu_ops_.record_taylor_update(
                            velocity_vk,
                            taylor_zero_vk,
                            taylor_delta_vk,
                            taylor_tmp_vk,
                            taylor_deriv_vk,
                            inv_dt_damped,
                            has_delta ? 1 : 0,
                            cmd
                        );
                    }
                    const float dt = sigma_next - sigma_curr;
                    gpu_ops_.record_euler_step(latents_f32_vk, velocity_vk, latents_in_vk, dt, cmd);
                    if (cmd.submit_and_wait() != 0)
                    {
                        err = "out_head/euler GPU submit failed";
                        return false;
                    }
                    if (cache_interval > 1 && step < steps - 1)
                    {
                        std::swap(taylor_delta_vk, taylor_tmp_vk);
                        has_deriv = has_delta;
                        has_delta = true;
                        last_anchor_step = step;
                        last_anchor_sigma = sigma_curr;
                    }
                    if (do_prof) p_head += elapsed_ms(ts);
                }
                out_joint_vk.release();
                if (tight_vram && has_cond && (seq_img + seq_cond) > 6000)
                    scratch_alloc->clear();

                if (progress_cb)
                    progress_cb(step + 1, steps);
            }

            // Download final FP32 latents ONCE after all steps
            if (do_prof && cache_interval > 1)
            {
                std::fprintf(stderr, "[PROFILE] TaylorSeer cache_interval=%d: ran single_blocks %d/%d steps\n",
                    cache_interval, single_ran_count, steps);
            }
            {
                ncnn::Option opt_dl = opt_f32;
                opt_dl.use_packing_layout = false;
                ncnn::VkCompute cmd(vkdev);
                cmd.record_download(latents_f32_vk, latents, opt_dl);
                if (cmd.submit_and_wait() != 0)
                {
                    err = "failed to download final latents from GPU";
                    return false;
                }
            }
        }
        else
#endif
        for (int step = 0; step < steps; ++step)
        {
            if (cancel_requested_.load(std::memory_order_relaxed))
            {
                err = "cancelled";
                return false;
            }

            const float sigma_curr = sigmas[step];
            const float sigma_next = sigmas[step + 1];
            const StepModulations& mods = all_mods[step];
            auto ts = Clock::now();

            // Stage 1: Early Per-Mode Blocks (all rows use mode 0 in 3-row mod_table)
            seg_ctx_.seq_txt = 1 << 30;
            seg_ctx_.seq_txt_img = 1 << 30;

            ts = Clock::now();
            ncnn::Mat h_txt;
            {
                ncnn::Mat etxt_mod = build_single_mode_table(mods.early_txt);
                ncnn::Extractor ex = early_txt_.create_extractor();
                if (ex.input("in0", prompt_embeds) != 0 ||
                    ex.input("mod_table", etxt_mod) != 0 ||
                    ex.input("cos", txt_cos) != 0 ||
                    ex.input("sin", txt_sin) != 0 ||
                    ex.extract("out0", h_txt) != 0)
                {
                    err = "early_txt inference failed";
                    return false;
                }
            }
            if (do_prof) p_etxt += elapsed_ms(ts);

            ts = Clock::now();
            ncnn::Mat h_img;
            {
                ncnn::Mat eimg_mod = build_single_mode_table(mods.early_img);
                ncnn::Extractor ex = early_img_.create_extractor();
                if (ex.input("in0", latents) != 0 ||
                    ex.input("mod_table", eimg_mod) != 0 ||
                    ex.input("cos", img_cos) != 0 ||
                    ex.input("sin", img_sin) != 0 ||
                    ex.extract("out0", h_img) != 0)
                {
                    err = "early_img inference failed";
                    return false;
                }
            }
            if (do_prof) p_eimg += elapsed_ms(ts);

            ts = Clock::now();
            ncnn::Mat h_cond;
            if (has_cond)
            {
                ncnn::Mat econd_mod = build_single_mode_table(mods.early_cond);
                ncnn::Extractor ex = early_cond_.create_extractor();
                if (ex.input("in0", cond_tokens) != 0 ||
                    ex.input("mod_table", econd_mod) != 0 ||
                    ex.input("cos", cond_cos) != 0 ||
                    ex.input("sin", cond_sin) != 0 ||
                    ex.extract("out0", h_cond) != 0)
                {
                    err = "early_cond inference failed";
                    return false;
                }
            }
            if (do_prof) p_econd += elapsed_ms(ts);

            // Stage 2: 28 Joint Single-Stream Blocks over [txt | img | (cond)]
            // Zero broadcast PCIe traffic: pass only 108 KB [3072, 9] mod_table + push-constant boundaries!
            ts = Clock::now();
            ncnn::Mat h_joint = has_cond
                ? concat_tokens_seq({ h_txt, h_img, h_cond })
                : concat_tokens_seq({ h_txt, h_img });
            ncnn::Mat joint_mod = build_joint_mod_table(
                mods.single_txt,
                mods.single_img,
                has_cond ? &mods.single_cond : nullptr
            );
            seg_ctx_.seq_txt = seq_txt;
            seg_ctx_.seq_txt_img = seq_txt + seq_img;
            if (do_prof) p_prep += elapsed_ms(ts);

            ts = Clock::now();
            ncnn::Mat out_joint;
            {
                ncnn::Extractor ex = single_blocks_.create_extractor();
                if (ex.input("in0", h_joint) != 0 ||
                    ex.input("mod_table", joint_mod) != 0 ||
                    ex.input("cos", joint_cos) != 0 ||
                    ex.input("sin", joint_sin) != 0 ||
                    ex.extract("out0", out_joint) != 0)
                {
                    err = "single_blocks inference failed";
                    return false;
                }
            }
            if (do_prof) p_single += elapsed_ms(ts);

            // Stage 3: Output head on image slice [seq_txt .. seq_txt + seq_img)
            ts = Clock::now();
            ncnn::Mat img_slice = out_joint.row_range(seq_txt, seq_img);
            ncnn::Mat velocity;
            {
                ncnn::Extractor ex = out_head_.create_extractor();
                if (ex.input("in0", img_slice) != 0 ||
                    ex.input("out_scale1", mods.out_scale1) != 0 ||
                    ex.input("out_shift", mods.out_shift) != 0 ||
                    ex.extract("out0", velocity) != 0)
                {
                    err = "out_head inference failed";
                    return false;
                }
            }

            euler_step(latents, velocity, sigma_curr, sigma_next);
            if (do_prof) p_head += elapsed_ms(ts);

            if (step == 0 || step + 1 == steps)
            {
                debug_mat_stats("h_txt", h_txt);
                debug_mat_stats("h_img", h_img);
                debug_mat_stats("out_joint", out_joint);
                debug_mat_stats("velocity", velocity);
                debug_mat_stats("latents", latents);
            }

            if (progress_cb)
                progress_cb(step + 1, steps);
        }

        if (do_prof)
        {
            std::fprintf(stderr,
                "[PROFILE] dit_load=%.0fms | %d-step compute: time_mod=%.0fms early_txt=%.0fms early_img=%.0fms early_cond=%.0fms prep=%.0fms single=%.0fms head=%.0fms (sum=%.0fms)\n",
                dit_load_ms, steps, p_tmod, p_etxt, p_eimg, p_econd, p_prep, p_single, p_head,
                p_tmod + p_etxt + p_eimg + p_econd + p_prep + p_single + p_head);
        }

        // Stage 4b: Progressive Native 2K/4K Latent Pyramid Refinement
        // Each pyramid level upsamples at most 2x in continuous 32ch VAE latent space (1K -> 2K, or 1K -> 2K -> 4K)
        // and runs 2 Flow-Map refinement steps {0.28, 0.13, 0.0} so even 4K has zero painterly ringing!
        if (use_progressive_hr)
        {
            const auto t_hr = Clock::now();
            std::vector<std::pair<int, int>> pyramid;
            {
                int cur_h = lh, cur_w = lw;
                while (cur_h < hr_lh || cur_w < hr_lw)
                {
                    int next_h = (cur_h * 2 < hr_lh) ? ((cur_h * 2 + 3) / 4 * 4) : hr_lh;
                    int next_w = (cur_w * 2 < hr_lw) ? ((cur_w * 2 + 3) / 4 * 4) : hr_lw;
                    if (next_h == cur_h && next_w == cur_w) break;
                    pyramid.emplace_back(next_h, next_w);
                    cur_h = next_h;
                    cur_w = next_w;
                }
            }

            ncnn::Mat cur_lat = latents;
            int cur_lh = lh;
            int cur_lw = lw;
            // Gentler 4-step Flow-Map HR refinement (s0=0.28) preserves fine eye/iris sharpness from the base pass
            // while still synthesizing crisp 2K/4K skin pores and hair strands.
            const std::vector<float> ref_sigmas = { 0.28f, 0.19f, 0.10f, 0.04f, 0.0f };
            const int ref_steps = (int)ref_sigmas.size() - 1;
            std::vector<StepModulations> ref_mods;
            time_mod_.compute_all(ref_sigmas, false, ref_mods);

            for (size_t lvl = 0; lvl < pyramid.size(); ++lvl)
            {
                const int lvl_lh = pyramid[lvl].first;
                const int lvl_lw = pyramid[lvl].second;

                // Pixel-space latent upsampling (Decode -> Bicubic RGB -> Tiled VAE Encode)
                // produces a 100% on-manifold VAE latent with zero 8px/16px weave grid.
                ncnn::Mat cur_rgb;
                if (!vae_.load_decoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
                    return false;
                if (!vae_.decode_from_tokens(cur_lat, cur_lh, cur_lw, cur_rgb, true, err))
                    return false;
                vae_.unload_decoder();

                ncnn::Mat hr_rgb = upsample_rgb_bicubic(cur_rgb, lvl_lw * 16, lvl_lh * 16);
                cur_rgb.release();

                ncnn::Mat hr_lat;
                int enc_lh = 0, enc_lw = 0;
                if (!vae_.load_encoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
                    return false;
                if (!vae_.encode_to_tokens(hr_rgb, hr_lat, enc_lh, enc_lw, err))
                    return false;
                vae_.unload_encoder();
                hr_rgb.release();

                {
                    std::mt19937_64 rng(params.seed ^ (0x9e3779b97f4a7c15ULL + (uint64_t)lvl * 1337ULL));
                    std::normal_distribution<float> dist(0.0f, 1.0f);
                    const float s0 = ref_sigmas[0];
                    const float keep = 1.0f - s0;
                    float* p = hr_lat;
                    const size_t n = hr_lat.total();
                    for (size_t i = 0; i < n; ++i)
                        p[i] = keep * p[i] + s0 * dist(rng);
                }

                // Tile latent grid into 76x76 tokens (1216x1216px, divisible by 4 -> pack4) with smooth cosine overlap:
                // 2K (128x128) = 2x2 (4 tiles); 4K UHD (240x135) = 4x2 (8 tiles instead of 12 -> -33% 4K DiT time!).
                const int tile_h = std::min(lvl_lh, 76);
                const int tile_w = std::min(lvl_lw, 76);
                const int min_ov = 12;
                const std::vector<int> y_starts = build_tile_starts(lvl_lh, tile_h, min_ov);
                const std::vector<int> x_starts = build_tile_starts(lvl_lw, tile_w, min_ov);

                ncnn::Mat tile_img_cos, tile_img_sin;
                compute_flux3_image_rope(tile_h, tile_w, 0, tile_img_cos, tile_img_sin, 0.5f);
                ncnn::Mat tile_joint_cos = concat_rope_seq({ txt_cos, tile_img_cos });
                ncnn::Mat tile_joint_sin = concat_rope_seq({ txt_sin, tile_img_sin });
                const int tile_seq = tile_h * tile_w;

                const float kPi = 3.14159265358979323846f;
#if NCNN_VULKAN
                const bool hr_gpu = use_gpu_resident;
#else
                const bool hr_gpu = false;
#endif
                for (int rs = 0; rs < ref_steps; ++rs)
                {
                    if (cancel_requested_.load(std::memory_order_relaxed))
                    {
                        err = "cancelled";
                        return false;
                    }
                    const StepModulations& rmod = ref_mods[rs];
                    ncnn::Mat etxt_mod = build_single_mode_table(rmod.early_txt);
                    ncnn::Mat eimg_mod = build_single_mode_table(rmod.early_img);
                    ncnn::Mat joint_mod = build_joint_mod_table(rmod.single_txt, rmod.single_img, nullptr);

                    ncnn::Mat vel_acc(128, lvl_lh * lvl_lw);
                    vel_acc.fill(0.0f);
                    std::vector<float> w_acc((size_t)lvl_lh * lvl_lw, 0.0f);

#if NCNN_VULKAN
                if (hr_gpu)
                {
                    const ncnn::VulkanDevice* vkdev = early_img_.vulkan_device();
                    ncnn::VkAllocator* persist_alloc = vkdev->acquire_blob_allocator();
                    ncnn::VkAllocator* scratch_alloc = vkdev->acquire_blob_allocator();
                    ncnn::VkAllocator* staging_alloc = vkdev->acquire_staging_allocator();
                    struct HrAllocGuard {
                        const ncnn::VulkanDevice* dev;
                        ncnn::VkAllocator* persist;
                        ncnn::VkAllocator* scratch;
                        ncnn::VkAllocator* staging;
                        ~HrAllocGuard() {
                            persist->clear();
                            scratch->clear();
                            staging->clear();
                            dev->reclaim_blob_allocator(persist);
                            dev->reclaim_blob_allocator(scratch);
                            dev->reclaim_staging_allocator(staging);
                        }
                    } hr_guard{ vkdev, persist_alloc, scratch_alloc, staging_alloc };

                    ncnn::Option opt_dit = early_img_.opt;
                    opt_dit.blob_vkallocator = persist_alloc;
                    opt_dit.workspace_vkallocator = persist_alloc;
                    opt_dit.staging_vkallocator = staging_alloc;

                    ncnn::Option opt_dl = opt_dit;
                    opt_dl.use_packing_layout = false;

                    auto bind_hr = [&](ncnn::Extractor& ex) {
                        ex.set_blob_vkallocator(scratch_alloc);
                        ex.set_workspace_vkallocator(scratch_alloc);
                        ex.set_staging_vkallocator(staging_alloc);
                    };

                    // Upload tile RoPE + prompt ONCE and run early_txt ONCE for all tiles
                    ncnn::VkMat t_img_cos_vk, t_img_sin_vk, t_joint_cos_vk, t_joint_sin_vk;
                    ncnn::VkMat h_txt_ref_vk;
                    {
                        ncnn::VkCompute cmd(vkdev);
                        cmd.record_upload(tile_img_cos, t_img_cos_vk, opt_dit);
                        cmd.record_upload(tile_img_sin, t_img_sin_vk, opt_dit);
                        cmd.record_upload(tile_joint_cos, t_joint_cos_vk, opt_dit);
                        cmd.record_upload(tile_joint_sin, t_joint_sin_vk, opt_dit);
                        seg_ctx_.seq_txt = 1 << 30;
                        seg_ctx_.seq_txt_img = 1 << 30;
                        ncnn::Extractor ex = early_txt_.create_extractor();
                        ex.set_blob_vkallocator(persist_alloc);
                        ex.set_workspace_vkallocator(scratch_alloc);
                        ex.set_staging_vkallocator(staging_alloc);
                        if (ex.input("in0", prompt_embeds) != 0 ||
                            ex.input("mod_table", etxt_mod) != 0 ||
                            ex.input("cos", txt_cos) != 0 ||
                            ex.input("sin", txt_sin) != 0 ||
                            ex.extract("out0", h_txt_ref_vk, cmd) != 0 ||
                            cmd.submit_and_wait() != 0)
                        {
                            err = "HR refine early_txt GPU failed";
                            return false;
                        }
                    }

                    for (size_t yi = 0; yi < y_starts.size(); ++yi)
                    {
                        const int y0 = y_starts[yi];
                        const bool has_top = (yi > 0);
                        const bool has_bot = (yi + 1 < y_starts.size());
                        const int ov_top = has_top ? std::max(1, y_starts[yi - 1] + tile_h - y0) : 0;
                        const int ov_bot = has_bot ? std::max(1, y0 + tile_h - y_starts[yi + 1]) : 0;

                        for (size_t xi = 0; xi < x_starts.size(); ++xi)
                        {
                            const int x0 = x_starts[xi];
                            const bool has_left = (xi > 0);
                            const bool has_right = (xi + 1 < x_starts.size());
                            const int ov_left = has_left ? std::max(1, x_starts[xi - 1] + tile_w - x0) : 0;
                            const int ov_right = has_right ? std::max(1, x0 + tile_w - x_starts[xi + 1]) : 0;

                            ncnn::Mat tile_lat(128, tile_seq);
                            for (int r = 0; r < tile_h; ++r)
                                for (int c = 0; c < tile_w; ++c)
                                    std::memcpy(tile_lat.row(r * tile_w + c), hr_lat.row((y0 + r) * lvl_lw + (x0 + c)), 128 * sizeof(float));

                            ncnn::VkMat h_joint_vk;
                            {
                                seg_ctx_.seq_txt = 1 << 30;
                                seg_ctx_.seq_txt_img = 1 << 30;
                                ncnn::VkCompute cmd(vkdev);
                                ncnn::Option opt_scratch = opt_dit;
                                opt_scratch.blob_vkallocator = scratch_alloc;
                                opt_scratch.workspace_vkallocator = scratch_alloc;

                                ncnn::VkMat h_img_vk;
                                ncnn::Extractor ex = early_img_.create_extractor();
                                bind_hr(ex);
                                if (ex.input("in0", tile_lat) != 0 ||
                                    ex.input("mod_table", eimg_mod) != 0 ||
                                    ex.input("cos", t_img_cos_vk) != 0 ||
                                    ex.input("sin", t_img_sin_vk) != 0 ||
                                    ex.extract("out0", h_img_vk, cmd) != 0)
                                {
                                    err = "HR refine early_img GPU failed";
                                    return false;
                                }
                                const bool same_ep = (h_txt_ref_vk.elempack == h_img_vk.elempack);
                                ncnn::VkMat h_txt_use = h_txt_ref_vk;
                                ncnn::VkMat h_img_use = h_img_vk;
                                if (!same_ep)
                                {
                                    if (h_txt_use.elempack != 1)
                                        vkdev->convert_packing(h_txt_ref_vk, h_txt_use, 1, cmd, opt_scratch);
                                    if (h_img_use.elempack != 1)
                                        vkdev->convert_packing(h_img_vk, h_img_use, 1, cmd, opt_scratch);
                                }
                                const int total_tile_seq = seq_txt + tile_seq;
                                const bool repack_joint_p4 = (!same_ep) && opt_dit.use_packing_layout && (total_tile_seq % 4 == 0);
                                ncnn::VkMat h_joint_raw;
                                h_joint_raw.create(
                                    h_txt_use.w,
                                    h_txt_use.h + h_img_use.h,
                                    h_txt_use.elemsize,
                                    h_txt_use.elempack,
                                    repack_joint_p4 ? scratch_alloc : persist_alloc
                                );
                                if (h_joint_raw.empty())
                                {
                                    err = "OOM allocating HR h_joint_vk";
                                    return false;
                                }
                                gpu_ops_.record_copy_rows(h_txt_use, 0, h_joint_raw, 0, h_txt_use.h, cmd);
                                gpu_ops_.record_copy_rows(h_img_use, 0, h_joint_raw, h_txt_use.h, h_img_use.h, cmd);
                                if (repack_joint_p4)
                                    vkdev->convert_packing(h_joint_raw, h_joint_vk, 4, cmd, opt_dit);
                                else
                                    h_joint_vk = h_joint_raw;

                                if (cmd.submit_and_wait() != 0)
                                {
                                    err = "HR refine early_img+concat submit failed";
                                    return false;
                                }
                            }

                            ncnn::Mat vel_t;
                            {
                                seg_ctx_.seq_txt = seq_txt;
                                seg_ctx_.seq_txt_img = seq_txt + tile_seq;
                                ncnn::VkCompute cmd(vkdev);
                                ncnn::Option opt_scratch = opt_dit;
                                opt_scratch.blob_vkallocator = scratch_alloc;
                                opt_scratch.workspace_vkallocator = scratch_alloc;

                                ncnn::VkMat out_joint_vk;
                                ncnn::Extractor ex_s = single_blocks_.create_extractor();
                                bind_hr(ex_s);
                                if (ex_s.input("in0", h_joint_vk) != 0 ||
                                    ex_s.input("mod_table", joint_mod) != 0 ||
                                    ex_s.input("cos", t_joint_cos_vk) != 0 ||
                                    ex_s.input("sin", t_joint_sin_vk) != 0 ||
                                    ex_s.extract("out0", out_joint_vk, cmd) != 0)
                                {
                                    err = "HR refine single_blocks GPU failed";
                                    return false;
                                }
                                ncnn::VkMat out_joint_use = out_joint_vk;
                                int slice_txt_h = 0;
                                int slice_img_h = 0;
                                if (out_joint_use.elempack == 4 && (seq_txt % 4 == 0) && (tile_seq % 4 == 0))
                                {
                                    slice_txt_h = seq_txt / 4;
                                    slice_img_h = tile_seq / 4;
                                }
                                else
                                {
                                    if (out_joint_use.elempack != 1)
                                        vkdev->convert_packing(out_joint_vk, out_joint_use, 1, cmd, opt_scratch);
                                    slice_txt_h = seq_txt;
                                    slice_img_h = tile_seq;
                                }
                                ncnn::VkMat img_slice_vk;
                                img_slice_vk.create(out_joint_use.w, slice_img_h, out_joint_use.elemsize, out_joint_use.elempack, persist_alloc);
                                gpu_ops_.record_copy_rows(out_joint_use, slice_txt_h, img_slice_vk, 0, slice_img_h, cmd);

                                ncnn::VkMat vel_vk;
                                ncnn::Extractor ex_h = out_head_.create_extractor();
                                bind_hr(ex_h);
                                if (ex_h.input("in0", img_slice_vk) != 0 ||
                                    ex_h.input("out_scale1", rmod.out_scale1) != 0 ||
                                    ex_h.input("out_shift", rmod.out_shift) != 0 ||
                                    ex_h.extract("out0", vel_vk, cmd) != 0)
                                {
                                    err = "HR refine out_head GPU failed";
                                    return false;
                                }
                                cmd.record_download(vel_vk, vel_t, opt_dl);
                                if (cmd.submit_and_wait() != 0)
                                {
                                    err = "HR refine single+head GPU submit failed";
                                    return false;
                                }
                            }
                            h_joint_vk.release();

                            for (int r = 0; r < tile_h; ++r)
                            {
                                float wy = 1.0f;
                                if (has_top && r < ov_top)
                                    wy = std::min(wy, 0.5f - 0.5f * std::cos(kPi * (r + 0.5f) / (float)ov_top));
                                if (has_bot && r >= tile_h - ov_bot)
                                    wy = std::min(wy, 0.5f - 0.5f * std::cos(kPi * (tile_h - 1 - r + 0.5f) / (float)ov_bot));
                                for (int c = 0; c < tile_w; ++c)
                                {
                                    float wx = 1.0f;
                                    if (has_left && c < ov_left)
                                        wx = std::min(wx, 0.5f - 0.5f * std::cos(kPi * (c + 0.5f) / (float)ov_left));
                                    if (has_right && c >= tile_w - ov_right)
                                        wx = std::min(wx, 0.5f - 0.5f * std::cos(kPi * (tile_w - 1 - c + 0.5f) / (float)ov_right));
                                    const float w = std::max(1e-4f, wy * wx);
                                    const int gidx = (y0 + r) * lvl_lw + (x0 + c);
                                    w_acc[gidx] += w;
                                    float* dst_v = vel_acc.row(gidx);
                                    const float* src_v = vel_t.row(r * tile_w + c);
                                    for (int ch = 0; ch < 128; ++ch)
                                        dst_v[ch] += w * src_v[ch];
                                }
                            }
                        }
                    }
                }
                else
#endif
                {
                // Compute early_txt ONCE per refine step (shared by all tiles!)
                seg_ctx_.seq_txt = 1 << 30;
                seg_ctx_.seq_txt_img = 1 << 30;
                ncnn::Mat h_txt_ref;
                {
                    ncnn::Extractor ex = early_txt_.create_extractor();
                    if (ex.input("in0", prompt_embeds) != 0 ||
                        ex.input("mod_table", etxt_mod) != 0 ||
                        ex.input("cos", txt_cos) != 0 ||
                        ex.input("sin", txt_sin) != 0 ||
                        ex.extract("out0", h_txt_ref) != 0)
                    {
                        err = "HR refine early_txt failed";
                        return false;
                    }
                }

                for (size_t yi = 0; yi < y_starts.size(); ++yi)
                {
                    const int y0 = y_starts[yi];
                    const bool has_top = (yi > 0);
                    const bool has_bot = (yi + 1 < y_starts.size());
                    const int ov_top = has_top ? std::max(1, y_starts[yi - 1] + tile_h - y0) : 0;
                    const int ov_bot = has_bot ? std::max(1, y0 + tile_h - y_starts[yi + 1]) : 0;

                    for (size_t xi = 0; xi < x_starts.size(); ++xi)
                    {
                        const int x0 = x_starts[xi];
                        const bool has_left = (xi > 0);
                        const bool has_right = (xi + 1 < x_starts.size());
                        const int ov_left = has_left ? std::max(1, x_starts[xi - 1] + tile_w - x0) : 0;
                        const int ov_right = has_right ? std::max(1, x0 + tile_w - x_starts[xi + 1]) : 0;

                        ncnn::Mat tile_lat(128, tile_seq);
                        for (int r = 0; r < tile_h; ++r)
                            for (int c = 0; c < tile_w; ++c)
                                std::memcpy(tile_lat.row(r * tile_w + c), hr_lat.row((y0 + r) * lvl_lw + (x0 + c)), 128 * sizeof(float));

                        seg_ctx_.seq_txt = 1 << 30;
                        seg_ctx_.seq_txt_img = 1 << 30;
                        ncnn::Mat h_img_t;
                        {
                            ncnn::Extractor ex = early_img_.create_extractor();
                            if (ex.input("in0", tile_lat) != 0 ||
                                ex.input("mod_table", eimg_mod) != 0 ||
                                ex.input("cos", tile_img_cos) != 0 ||
                                ex.input("sin", tile_img_sin) != 0 ||
                                ex.extract("out0", h_img_t) != 0)
                            {
                                err = "HR refine early_img failed";
                                return false;
                            }
                        }

                        ncnn::Mat h_joint_t = concat_tokens_seq({ h_txt_ref, h_img_t });
                        seg_ctx_.seq_txt = seq_txt;
                        seg_ctx_.seq_txt_img = seq_txt + tile_seq;
                        ncnn::Mat out_joint_t;
                        {
                            ncnn::Extractor ex = single_blocks_.create_extractor();
                            if (ex.input("in0", h_joint_t) != 0 ||
                                ex.input("mod_table", joint_mod) != 0 ||
                                ex.input("cos", tile_joint_cos) != 0 ||
                                ex.input("sin", tile_joint_sin) != 0 ||
                                ex.extract("out0", out_joint_t) != 0)
                            {
                                err = "HR refine single_blocks failed";
                                return false;
                            }
                        }

                        ncnn::Mat img_slice_t = out_joint_t.row_range(seq_txt, tile_seq);
                        ncnn::Mat vel_t;
                        {
                            ncnn::Extractor ex = out_head_.create_extractor();
                            if (ex.input("in0", img_slice_t) != 0 ||
                                ex.input("out_scale1", rmod.out_scale1) != 0 ||
                                ex.input("out_shift", rmod.out_shift) != 0 ||
                                ex.extract("out0", vel_t) != 0)
                            {
                                err = "HR refine out_head failed";
                                return false;
                            }
                        }

                        for (int r = 0; r < tile_h; ++r)
                        {
                            float wy = 1.0f;
                            if (has_top && r < ov_top)
                                wy = std::min(wy, 0.5f - 0.5f * std::cos(kPi * (r + 0.5f) / (float)ov_top));
                            if (has_bot && r >= tile_h - ov_bot)
                                wy = std::min(wy, 0.5f - 0.5f * std::cos(kPi * (tile_h - 1 - r + 0.5f) / (float)ov_bot));
                            for (int c = 0; c < tile_w; ++c)
                            {
                                float wx = 1.0f;
                                if (has_left && c < ov_left)
                                    wx = std::min(wx, 0.5f - 0.5f * std::cos(kPi * (c + 0.5f) / (float)ov_left));
                                if (has_right && c >= tile_w - ov_right)
                                    wx = std::min(wx, 0.5f - 0.5f * std::cos(kPi * (tile_w - 1 - c + 0.5f) / (float)ov_right));
                                const float w = std::max(1e-4f, wy * wx);
                                const int gidx = (y0 + r) * lvl_lw + (x0 + c);
                                w_acc[gidx] += w;
                                float* dst_v = vel_acc.row(gidx);
                                const float* src_v = vel_t.row(r * tile_w + c);
                                for (int ch = 0; ch < 128; ++ch)
                                    dst_v[ch] += w * src_v[ch];
                            }
                        }
                    }
                }
                }

                    for (int idx = 0; idx < lvl_lh * lvl_lw; ++idx)
                    {
                        const float inv_w = 1.0f / w_acc[idx];
                        float* vrow = vel_acc.row(idx);
                        for (int ch = 0; ch < 128; ++ch)
                            vrow[ch] *= inv_w;
                    }
                    euler_step(hr_lat, vel_acc, ref_sigmas[rs], ref_sigmas[rs + 1]);
                }

                if (do_prof)
                {
                    std::fprintf(stderr, "[PROFILE] HR pyramid L%zu (%dx%d, %zux%zu tiles x %d steps)\n",
                        lvl + 1, lvl_lw * 16, lvl_lh * 16, x_starts.size(), y_starts.size(), ref_steps);
                }
                cur_lat = hr_lat;
                cur_lh = lvl_lh;
                cur_lw = lvl_lw;
            }

            if (do_prof)
            {
                std::fprintf(stderr, "[PROFILE] HR pyramid total (%dx%d, %zu levels): %.0fms\n",
                    out_w, out_h, pyramid.size(), elapsed_ms(t_hr));
            }
            latents = cur_lat;
            lh = cur_lh;
            lw = cur_lw;
        }

        if (cfg_.low_vram)
        {
            dit_guard.should_unload = false;
            unload_dit();
        }
        else
        {
            dit_guard.should_unload = false;
            // On <= 12 GB GPUs, drop early_cond_ (587 MB) after Edit finishes so resident T2I keeps headroom
            if (tight_vram && dit_cond_loaded_)
            {
                early_cond_.clear();
                dit_cond_loaded_ = false;
            }
        }
        timings.transformer_ms = elapsed_ms(t0);
    }

    // 5. VAE Decode
    {
        const auto t0 = Clock::now();
        if (!vae_.load_decoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
            return false;

        const bool use_tiled = tight_vram || ((long long)out_w * out_h > 1024LL * 1024LL);
        if (!vae_.decode_from_tokens(latents, lh, lw, out_rgb, use_tiled, err))
            return false;

        if (has_cond && !user_specified_size && ref_crop.valid)
            out_rgb = crop_rgb_image(out_rgb, ref_crop);

        if (tight_vram || !cfg_.keep_resident)
            vae_.unload_decoder();
        timings.vae_decoder_ms = elapsed_ms(t0);
    }

    if (!cfg_.keep_resident)
        unload_all();

    timings.total_ms = elapsed_ms(t_total);
    return true;
}

} // namespace flux3
