#pragma once

#include "mat.h"
#include "net.h"
#include <string>

namespace flux3 {

class Flux2Vae {
public:
    bool load_bn(const std::string& bn_path, std::string& err);
    bool load_encoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err);
    bool load_decoder(const std::string& model_dir, int gpu_id, int num_threads, std::string& err);

    void unload_encoder();
    void unload_decoder();
    void unload_all();

    bool encoder_loaded() const { return encoder_loaded_; }
    bool decoder_loaded() const { return decoder_loaded_; }

    /// Encode packed RGB u8 image (W, H divisible by 16) into normalized packed latent tokens [w=128, h=lh*lw].
    bool encode_to_tokens(const ncnn::Mat& rgb_u8, ncnn::Mat& tokens_out, int& lh, int& lw, std::string& err);

    /// Decode normalized packed latent tokens [w=128, h=lh*lw] into packed RGB u8 image [w=lw*16, h=lh*16].
    bool decode_from_tokens(const ncnn::Mat& tokens, int lh, int lw, ncnn::Mat& rgb_u8_out, bool tiled, std::string& err);

private:
    bool run_decoder_raw(const ncnn::Mat& latent32, ncnn::Mat& rgb_f32, std::string& err);

    float bn_mean_[128] = {};
    float bn_std_[128] = {};
    bool bn_loaded_ = false;

    ncnn::Net encoder_;
    ncnn::Net decoder_;
    bool encoder_loaded_ = false;
    bool decoder_loaded_ = false;
};

} // namespace flux3
