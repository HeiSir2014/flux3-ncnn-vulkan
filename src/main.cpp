#include "flux3_pipeline.h"
#include "image_io.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_usage()
{
    std::fprintf(stderr,
        "Usage: flux3-ncnn-vulkan -m <model_dir> -p <prompt> -o <output.png> [options]\n"
        "\n"
        "Options:\n"
        "  -m <dir>        Model directory (converted by flux3-convert)\n"
        "  -p <prompt>     Text prompt\n"
        "  -P <file>       Read UTF-8 prompt from file\n"
        "  -o <path>       Output image path (.png / .jpg / .webp)\n"
        "  -i <path>       Reference image path for editing (repeatable, up to 10)\n"
        "  -s <WxH>        Output size (e.g. 1024x1024; default 1024x1024 for T2I, ref canvas for Edit)\n"
        "  -l <steps>      Denoising steps (default: 16)\n"
        "  -r <seed>       Random seed (default: 42)\n"
        "  --cache <mode>  TaylorSeer DiT cache: off(1), fast(2), ultra(3) (default: off)\n"
        "  -g <gpu_id>     Vulkan GPU device index (-1 for CPU, default: 0)\n"
        "  -j <threads>    CPU threads (default: 4)\n"
        "  --low-vram      Unload components between stages for 8 GB GPUs\n"
    );
}

int main(int argc, char** argv)
{
    flux3::EngineConfig cfg;
    flux3::GenerateParams params;
    std::string out_path = "output.png";
    std::vector<std::string> ref_paths;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc)
            cfg.model_dir = argv[++i];
        else if (arg == "-p" && i + 1 < argc)
            params.prompt = argv[++i];
        else if ((arg == "-P" || arg == "--prompt-file") && i + 1 < argc)
        {
            std::ifstream pf(argv[++i], std::ios::binary);
            if (!pf)
            {
                std::fprintf(stderr, "Failed to read prompt file: %s\n", argv[i]);
                return 1;
            }
            params.prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            while (!params.prompt.empty() && (params.prompt.back() == '\n' || params.prompt.back() == '\r'))
                params.prompt.pop_back();
        }
        else if (arg == "-o" && i + 1 < argc)
            out_path = argv[++i];
        else if (arg == "-i" && i + 1 < argc)
            ref_paths.push_back(argv[++i]);
        else if (arg == "-s" && i + 1 < argc)
        {
            int w = 0, h = 0;
            if (std::sscanf(argv[++i], "%dx%d", &w, &h) == 2 && w > 0 && h > 0)
            {
                params.width = w;
                params.height = h;
            }
        }
        else if (arg == "-l" && i + 1 < argc)
            params.steps = std::atoi(argv[++i]);
        else if (arg == "-r" && i + 1 < argc)
            params.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--cache" && i + 1 < argc)
        {
            const std::string cm = argv[++i];
            if (cm == "off" || cm == "1") params.cache_interval = 1;
            else if (cm == "fast" || cm == "2") params.cache_interval = 2;
            else if (cm == "ultra" || cm == "3") params.cache_interval = 3;
            else params.cache_interval = std::max(1, std::atoi(cm.c_str()));
        }
        else if (arg == "-g" && i + 1 < argc)
            cfg.gpu_id = std::atoi(argv[++i]);
        else if (arg == "-j" && i + 1 < argc)
            cfg.num_threads = std::atoi(argv[++i]);
        else if (arg == "--low-vram")
            cfg.low_vram = true;
        else if (arg == "-h" || arg == "--help")
        {
            print_usage();
            return 0;
        }
    }

    if (cfg.model_dir.empty() || params.prompt.empty())
    {
        print_usage();
        return 1;
    }

    for (const auto& rp : ref_paths)
    {
        ncnn::Mat img;
#if _WIN32
        std::wstring wp(rp.begin(), rp.end());
        int ret = ImageIO::load_image(wp, img);
#else
        int ret = ImageIO::load_image(rp, img);
#endif
        if (ret != 0 || img.empty())
        {
            std::fprintf(stderr, "Failed to load reference image: %s\n", rp.c_str());
            return 1;
        }
        params.ref_images.push_back(std::move(img));
    }

    flux3::Flux3Pipeline pipe;
    std::string err;
    if (!pipe.init(cfg, err))
    {
        std::fprintf(stderr, "Init failed: %s\n", err.c_str());
        return 1;
    }

    ncnn::Mat out_rgb;
    flux3::Timings timings;
    bool ok = pipe.generate(params, out_rgb, timings, err, [](int step, int total) {
        std::fprintf(stderr, "\r[FLUX.3] Step %d / %d", step, total);
        if (step == total) std::fprintf(stderr, "\n");
    });
    if (!ok)
    {
        std::fprintf(stderr, "\nGeneration failed: %s\n", err.c_str());
        return 1;
    }

#if _WIN32
    std::wstring wout(out_path.begin(), out_path.end());
    int sret = ImageIO::save_image(wout, out_rgb, 0, 1);
#else
    int sret = ImageIO::save_image(out_path, out_rgb, 0, 1);
#endif
    if (sret == 0)
    {
        std::fprintf(stderr, "Failed to save output image: %s\n", out_path.c_str());
        return 1;
    }

    std::fprintf(stderr,
        "[FLUX.3] Saved %s (%dx%d) | TE=%.0fms VAE_ENC=%.0fms DiT=%.0fms VAE_DEC=%.0fms Total=%.0fms\n",
        out_path.c_str(), out_rgb.w, out_rgb.h,
        timings.text_encoder_ms, timings.vae_encoder_ms,
        timings.transformer_ms, timings.vae_decoder_ms, timings.total_ms);
    return 0;
}
