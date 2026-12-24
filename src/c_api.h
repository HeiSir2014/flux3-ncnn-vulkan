// Wire-compatible C ABI for flux3-ncnn-vulkan persistent inference engine.
// Matches qwenimage-ncnn-vulkan / h3image-ncnn-vulkan C ABI (qi_*) so
// ncnn-image-studio's Rust napi-rs FFI loader mounts flux3_c with zero FFI duplication.

#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(FLUX3_C_API_EXPORTS)
#define QI_API __declspec(dllexport)
#else
#define QI_API __declspec(dllimport)
#endif
#else
#define QI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qi_engine qi_engine_t;

typedef struct qi_engine_config
{
    const char* model_dir;
    int32_t gpu_id;
    int32_t low_vram;
    int32_t num_threads;
    int32_t keep_resident;
} qi_engine_config_t;

typedef struct qi_buffer_view
{
    const uint8_t* data;
    size_t size;
} qi_buffer_view_t;

typedef struct qi_generate_request
{
    const char* prompt;
    const char* negative_prompt;
    float guidance_scale;
    int32_t width;
    int32_t height;
    int32_t steps;
    int32_t batch;
    uint64_t seed;
    const char* output_format;
    const char* lora_path;
    float lora_scale;
    const char* control_image;
    const char* controlnet_path;
    float control_scale;
    const char* const* ref_images;
    int32_t ref_image_count;
    const qi_buffer_view_t* ref_image_buffers;
    int32_t ref_image_buffer_count;
    const uint8_t* precomputed_condition_data;
    size_t precomputed_condition_size;
    const char* precomputed_condition_key;
    int32_t precomputed_condition_is_edit;
} qi_generate_request_t;

typedef struct qi_timings
{
    double vision_ms;
    double text_encoder_ms;
    double vae_encoder_ms;
    double transformer_ms;
    double vae_decoder_ms;
    double total_ms;
} qi_timings_t;

typedef struct qi_image_item
{
    uint8_t* data;
    size_t size;
    int32_t width;
    int32_t height;
    uint64_t seed;
} qi_image_item_t;

typedef struct qi_generate_result
{
    int32_t status_code;
    char* error_message;
    qi_image_item_t* images;
    int32_t image_count;
    qi_timings_t timings;
} qi_generate_result_t;

typedef struct qi_encode_result
{
    int32_t status_code;          // 0 = OK, non-zero = error
    char* error_message;          // NULL on success
    uint8_t* condition_data;      // Serialized FXC1 condition blob
    size_t condition_size;
    char* condition_key;          // Deterministic cache key for L2 reuse
    int32_t is_edit;              // 0 = T2I, 1 = Edit
    qi_timings_t timings;
} qi_encode_result_t;

typedef enum qi_log_level
{
    QI_LOG_DEBUG = 0,
    QI_LOG_INFO = 1,
    QI_LOG_WARN = 2,
    QI_LOG_ERROR = 3
} qi_log_level_t;

typedef void (*qi_log_cb)(int32_t level, const char* tag, const char* message, void* user_data);
typedef void (*qi_progress_cb)(int32_t step, int32_t total_steps, void* user_data);

QI_API void qi_set_log_callback(qi_log_cb cb, void* user_data);
QI_API qi_engine_t* qi_engine_create(const qi_engine_config_t* config, char* err_buf, size_t err_buf_size);
QI_API void qi_engine_destroy(qi_engine_t* engine);
QI_API void qi_engine_unload(qi_engine_t* engine);
QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine);
QI_API void qi_engine_cancel(qi_engine_t* engine);

QI_API int32_t qi_engine_generate(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_progress_cb progress_cb,
    void* user_data,
    qi_generate_result_t* out_result
);

QI_API void qi_result_free(qi_generate_result_t* result);
QI_API void qi_generate_result_free(qi_generate_result_t* result);

QI_API int32_t qi_engine_encode_condition(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_encode_result_t* out_result
);

QI_API void qi_encode_result_free(qi_encode_result_t* result);

QI_API int32_t qi_engine_has_condition(
    qi_engine_t* engine,
    const char* condition_key,
    int32_t is_edit
);

#ifdef __cplusplus
}
#endif
