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
    if (cfg_.gpu_id >= 0)
    {
        net.set_vulkan_device(cfg_.gpu_id);
        net.opt.use_vulkan_compute = true;
    }
#endif
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
#if NCNN_VULKAN
    if (cfg_.gpu_id >= 0 && ncnn::get_gpu_info(cfg_.gpu_id).support_bf16_storage())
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

void Flux3Pipeline::unload_all()
{
    unload_text_encoder();
    unload_dit();
    vae_.unload_all();
    time_mod_.unload();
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

    ncnn::Extractor ex = text_encoder_.create_extractor();
    if (ex.input("in0", ids_mat) != 0 ||
        ex.input("in1", mask_mat) != 0 ||
        ex.input("in2", cos_mat) != 0 ||
        ex.input("in3", sin_mat) != 0 ||
        ex.extract("out0", prompt_embeds) != 0)
    {
        err = "text_encoder inference failed";
        return false;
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

    const bool has_cond = !params.ref_images.empty();
    const int steps = params.steps > 0 ? params.steps : 16;

    // 1. Encode Prompt
    ncnn::Mat prompt_embeds;
    {
        const auto t0 = Clock::now();
        if (!encode_prompt(params.prompt, prompt_embeds, err))
            return false;
        debug_mat_stats("prompt_embeds", prompt_embeds);
        timings.text_encoder_ms = elapsed_ms(t0);
    }
    if (cfg_.low_vram)
        unload_text_encoder();

    if (cancel_requested_.load(std::memory_order_relaxed))
    {
        err = "cancelled";
        return false;
    }

    // 2. Encode Reference Images (if Edit mode)
    ReferenceCrop ref_crop;
    ncnn::Mat cond_tokens;
    ncnn::Mat cond_cos, cond_sin;
    int out_w = params.width;
    int out_h = params.height;
    const bool user_specified_size = (out_w > 0 && out_h > 0);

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

        if (cfg_.low_vram)
            vae_.unload_encoder();
        timings.vae_encoder_ms = elapsed_ms(t0);
    }

    if (out_w <= 0) out_w = 1024;
    if (out_h <= 0) out_h = 1024;
    out_w = std::max(64, (out_w / 16) * 16);
    out_h = std::max(64, (out_h / 16) * 16);

    const int lw = out_w / 16;
    const int lh = out_h / 16;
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
            ncnn::VkAllocator* blob_alloc = vkdev->acquire_blob_allocator();
            ncnn::VkAllocator* staging_alloc = vkdev->acquire_staging_allocator();
            struct AllocGuard {
                const ncnn::VulkanDevice* dev;
                ncnn::VkAllocator* blob;
                ncnn::VkAllocator* staging;
                ~AllocGuard() {
                    dev->reclaim_blob_allocator(blob);
                    dev->reclaim_staging_allocator(staging);
                }
            } alloc_guard{ vkdev, blob_alloc, staging_alloc };

            ncnn::Option opt_dit = early_img_.opt;
            opt_dit.blob_vkallocator = blob_alloc;
            opt_dit.workspace_vkallocator = blob_alloc;
            opt_dit.staging_vkallocator = staging_alloc;

            ncnn::Option opt_f32 = opt_dit;
            opt_f32.use_bf16_packed = false;
            opt_f32.use_bf16_storage = false;
            opt_f32.use_fp16_packed = false;
            opt_f32.use_fp16_storage = false;

            auto bind_allocs = [&](ncnn::Extractor& ex) {
                ex.set_blob_vkallocator(blob_alloc);
                ex.set_workspace_vkallocator(blob_alloc);
                ex.set_staging_vkallocator(staging_alloc);
            };

            // Upload all static inputs + initial latents ONCE before the denoising loop
            ncnn::VkMat prompt_vk, txt_cos_vk, txt_sin_vk;
            ncnn::VkMat img_cos_vk, img_sin_vk, joint_cos_vk, joint_sin_vk;
            ncnn::VkMat cond_vk, cond_cos_vk, cond_sin_vk;
            ncnn::VkMat latents_in_vk, latents_f32_vk;
            // TaylorSeer GPU-resident residual cache state
            const int cache_interval = std::max(1, params.cache_interval);
            ncnn::VkMat taylor_delta_vk, taylor_tmp_vk, taylor_deriv_vk;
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
                ncnn::VkMat h_joint_vk;
                {
                    auto ts = Clock::now();
                    ncnn::VkCompute cmd(vkdev);
                    const int joint_h = h_txt_vk.h + h_img_vk.h + (has_cond ? h_cond_vk.h : 0);
                    h_joint_vk.create(h_txt_vk.w, joint_h, h_txt_vk.elemsize, h_txt_vk.elempack, blob_alloc);
                    if (h_joint_vk.empty())
                    {
                        err = "OOM allocating h_joint_vk";
                        return false;
                    }
                    gpu_ops_.record_copy_rows(h_txt_vk, 0, h_joint_vk, 0, h_txt_vk.h, cmd);
                    gpu_ops_.record_copy_rows(h_img_vk, 0, h_joint_vk, h_txt_vk.h, h_img_vk.h, cmd);
                    if (has_cond)
                        gpu_ops_.record_copy_rows(h_cond_vk, 0, h_joint_vk, h_txt_vk.h + h_img_vk.h, h_cond_vk.h, cmd);
                    if (cmd.submit_and_wait() != 0)
                    {
                        err = "GPU concat failed";
                        return false;
                    }
                    if (do_prof) p_prep += elapsed_ms(ts);
                }
                const int txt_h_packed = h_txt_vk.h;
                const int img_h_packed = h_img_vk.h;
                h_txt_vk.release();
                h_img_vk.release();
                h_cond_vk.release();

                seg_ctx_.seq_txt = seq_txt;
                seg_ctx_.seq_txt_img = seq_txt + seq_img;

                const bool run_single = (cache_interval <= 1) ||
                                        (step <= 1) ||
                                        (step == steps - 1) ||
                                        !has_delta ||
                                        ((step - last_anchor_step) >= cache_interval);

                ncnn::VkMat out_joint_vk;
                {
                    auto ts = Clock::now();
                    if (run_single)
                    {
                        ++single_ran_count;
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
                            ex.extract("out0", out_joint_vk, cmd) != 0)
                        {
                            err = "single_blocks GPU inference failed";
                            return false;
                        }
                        if (cache_interval > 1 && step < steps - 1)
                        {
                            if (taylor_tmp_vk.empty())
                                taylor_tmp_vk.create(out_joint_vk.w, out_joint_vk.h, out_joint_vk.elemsize, out_joint_vk.elempack, blob_alloc);
                            if (taylor_deriv_vk.empty())
                                taylor_deriv_vk.create(out_joint_vk.w, out_joint_vk.h, out_joint_vk.elemsize, out_joint_vk.elempack, blob_alloc);
                            const float d_sigma = sigma_curr - last_anchor_sigma;
                            const float inv_dt_damped = (has_delta && std::fabs(d_sigma) > 1e-6f) ? (0.75f / d_sigma) : 0.0f;
                            gpu_ops_.record_taylor_update(
                                out_joint_vk,
                                h_joint_vk,
                                taylor_delta_vk,
                                taylor_tmp_vk,
                                taylor_deriv_vk,
                                inv_dt_damped,
                                has_delta ? 1 : 0,
                                cmd
                            );
                        }
                        if (cmd.submit_and_wait() != 0)
                        {
                            err = "single_blocks GPU submit failed";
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
                    }
                    else
                    {
                        out_joint_vk.create(h_joint_vk.w, h_joint_vk.h, h_joint_vk.elemsize, h_joint_vk.elempack, blob_alloc);
                        if (out_joint_vk.empty())
                        {
                            err = "OOM allocating TaylorSeer out_joint_vk";
                            return false;
                        }
                        ncnn::VkCompute cmd(vkdev);
                        const float dt_cache = sigma_curr - last_anchor_sigma;
                        gpu_ops_.record_taylor_predict(
                            h_joint_vk,
                            taylor_delta_vk,
                            taylor_deriv_vk,
                            out_joint_vk,
                            dt_cache,
                            has_deriv ? 1 : 0,
                            cmd
                        );
                        if (cmd.submit_and_wait() != 0)
                        {
                            err = "TaylorSeer predict GPU submit failed";
                            return false;
                        }
                    }
                    if (do_prof) p_single += elapsed_ms(ts);
                }
                h_joint_vk.release();

                // Stage 3: Zero-PCIe GPU slice + out_head + FP32 Euler update
                {
                    auto ts = Clock::now();
                    ncnn::VkCompute cmd(vkdev);
                    ncnn::VkMat img_slice_vk;
                    img_slice_vk.create(out_joint_vk.w, img_h_packed, out_joint_vk.elemsize, out_joint_vk.elempack, blob_alloc);
                    if (img_slice_vk.empty())
                    {
                        err = "OOM allocating img_slice_vk";
                        return false;
                    }
                    gpu_ops_.record_copy_rows(out_joint_vk, txt_h_packed, img_slice_vk, 0, img_h_packed, cmd);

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
                    const float dt = sigma_next - sigma_curr;
                    gpu_ops_.record_euler_step(latents_f32_vk, velocity_vk, latents_in_vk, dt, cmd);
                    if (cmd.submit_and_wait() != 0)
                    {
                        err = "out_head/euler GPU submit failed";
                        return false;
                    }
                    if (do_prof) p_head += elapsed_ms(ts);
                }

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
                "[PROFILE] dit_load=%.0fms | 16-step compute: time_mod=%.0fms early_txt=%.0fms early_img=%.0fms early_cond=%.0fms prep=%.0fms single=%.0fms head=%.0fms (sum=%.0fms)\n",
                dit_load_ms, p_tmod, p_etxt, p_eimg, p_econd, p_prep, p_single, p_head,
                p_tmod + p_etxt + p_eimg + p_econd + p_prep + p_single + p_head);
        }

        if (cfg_.low_vram)
            unload_dit();
        timings.transformer_ms = elapsed_ms(t0);
    }

    // 5. VAE Decode
    {
        const auto t0 = Clock::now();
        if (!vae_.load_decoder(cfg_.model_dir, cfg_.gpu_id, cfg_.num_threads, err))
            return false;

        const bool use_tiled = cfg_.low_vram || ((long long)out_w * out_h > 1024LL * 1024LL);
        if (!vae_.decode_from_tokens(latents, lh, lw, out_rgb, use_tiled, err))
            return false;

        if (has_cond && !user_specified_size && ref_crop.valid)
            out_rgb = crop_rgb_image(out_rgb, ref_crop);

        if (cfg_.low_vram || !cfg_.keep_resident)
            vae_.unload_decoder();
        timings.vae_decoder_ms = elapsed_ms(t0);
    }

    if (!cfg_.keep_resident)
        unload_all();

    timings.total_ms = elapsed_ms(t_total);
    return true;
}

} // namespace flux3
