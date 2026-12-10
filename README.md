# flux3-ncnn-vulkan

Zero-Python C++17 Vulkan inference engine for **Black Forest Labs FLUX.3 Image Klein (5.6B)** — supporting Text-to-Image (T2I) and pixel-consistent Multi-Reference Image Editing (up to 10 reference images) via `ncnn` + Vulkan Compute (`QuantGemm` Q4_SQ / Q8_SQ / Q4_1 / Q8_0 + `VK_KHR_cooperative_matrix`).

## Features

- **5.6B FLUX.3 Flow-Map DiT** (`flow_map=true`, 16-step distilled, CFG=1.0, `shift=6.93`) with 4-in-1 fused `to_qkv_ff` (`[27648, 3072]`)
- **Pruned Qwen3-VL-4B Text Encoder** (layers `0..=31` only, 8-layer `[4,8,12,16,20,24,28,32]` concat → `20480` dim; Vision Tower & `lm_head` pruned)
- **FLUX.2 32-Channel VAE** (`AutoencoderKLFlux2`, BatchNorm + `2×2` patchify/unpatchify, Tiled Decode)
- **4-Axis RoPE `(t, h, w, l)`** supporting up to 10 reference images (`l = -1 .. -10`)
- **Wire-compatible `qi_*` C ABI** (`flux3_c.{dll,so,dylib}`) for `ncnn-image-studio`

## Build

```bash
git clone --recursive -b develop https://github.com/HeiSir2014/flux3-ncnn-vulkan.git
cd flux3-ncnn-vulkan
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

## Usage

```bash
# Text-to-Image (16 steps)
./build/flux3-ncnn-vulkan -m /path/to/flux3-klein-q4sq \
  -p "A red fox sitting in a snowy pine forest at golden hour, sharp focus, photorealistic" \
  -s 1024x1024 -l 16 -r 42 -g 0 -o output.png

# Multi-Reference Image Editing (repeat -i up to 10 times)
./build/flux3-ncnn-vulkan -m /path/to/flux3-klein-q4sq \
  -i ref1.png -p "Make the red fox wear a cozy red knitted winter scarf" \
  -l 16 -r 123 -g 0 -o edit.png
```
