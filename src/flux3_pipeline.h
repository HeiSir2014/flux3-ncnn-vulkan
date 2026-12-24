#pragma once

#include "bpe_tokenizer.h"
#include "edit_input.h"
#include "flux2_vae.h"
#include "flux3_ops.h"
#include "mat.h"
#include "net.h"
#include "time_mod.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace flux3 {

struct EngineConfig {
    std::string model_dir;
    int gpu_id = 0;
    bool low_vram = false;
    int num_threads = 4;
    bool keep_resident = true;
};

struct GenerateParams {
    std::string prompt;
    int width = 0;   // 0 -> default 1024 (T2I) or first ref canvas (Edit)
    int height = 0;
    int steps = 16;
    int cache_interval = 1; // TaylorSeer single_blocks cache stride: 1=off, 2=fast, 3=ultra
    uint64_t seed = 42;
    std::vector<ncnn::Mat> ref_images; // packed RGB u8, 0..10 images
    // Optional precomputed FXC1 condition blob / cache key from a remote encoder worker
    const uint8_t* precomputed_condition_data = nullptr;
    size_t precomputed_condition_size = 0;
    std::string precomputed_condition_key;
    bool precomputed_condition_is_edit = false;
};

struct CachedCondition {
    std::string key;
    bool is_edit = false;
    ncnn::Mat prompt_embeds;
    ncnn::Mat cond_tokens;
    ncnn::Mat cond_cos;
    ncnn::Mat cond_sin;
    std::vector<std::pair<int, int>> ref_dims; // (rlh, rlw) per reference image
    int default_out_w = 0;
    int default_out_h = 0;
    ReferenceCrop ref_crop;
};

struct Timings {
    double text_encoder_ms = 0.0;
    double vae_encoder_ms = 0.0;
    double transformer_ms = 0.0;
    double vae_decoder_ms = 0.0;
    double total_ms = 0.0;
};

using ProgressCallback = std::function<void(int step, int total_steps)>;

class Flux3Pipeline {
public:
    Flux3Pipeline() = default;
    ~Flux3Pipeline();

    bool init(const EngineConfig& cfg, std::string& err);
    void unload_all();
    bool is_loaded() const;
    void request_cancel() { cancel_requested_.store(true, std::memory_order_relaxed); }

    bool encode_condition(
        const GenerateParams& params,
        const std::string& condition_key,
        std::vector<uint8_t>& out_blob,
        bool& out_is_edit,
        bool& out_cache_hit,
        Timings& timings,
        std::string& err
    );

    bool has_condition(const std::string& condition_key, bool is_edit) const;

    bool generate(
        const GenerateParams& params,
        ncnn::Mat& out_rgb,
        Timings& timings,
        std::string& err,
        const ProgressCallback& progress_cb = nullptr
    );

private:
    bool load_tokenizer(std::string& err);
    bool load_text_encoder(std::string& err);
    bool load_dit(bool need_cond, std::string& err);
    void unload_text_encoder();
    void unload_dit();

    bool encode_prompt(const std::string& prompt, ncnn::Mat& prompt_embeds, std::string& err);
    void configure_quant_net(ncnn::Net& net);
    const CachedCondition* find_cached_condition(const std::string& key, bool is_edit) const;
    void store_cached_condition(CachedCondition cond);

    EngineConfig cfg_;
    std::atomic<bool> cancel_requested_{false};
    Flux3SegContext seg_ctx_;

    std::unique_ptr<BpeTokenizer> tokenizer_;

    ncnn::Net text_encoder_;
    bool te_loaded_ = false;

    TimeModulator time_mod_;
    ncnn::Net early_txt_;
    ncnn::Net early_img_;
    ncnn::Net early_cond_;
    ncnn::Net single_blocks_;
    ncnn::Net out_head_;
    bool dit_base_loaded_ = false;
    bool dit_cond_loaded_ = false;
#if NCNN_VULKAN
    Flux3GpuOps gpu_ops_;
#endif

    Flux2Vae vae_;
    std::vector<CachedCondition> condition_cache_;
};

} // namespace flux3
