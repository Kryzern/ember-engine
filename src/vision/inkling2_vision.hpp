#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::vision {

struct EncodedImage {
    int width_patches = 0;
    int height_patches = 0;
    int n_tokens = 0;
    int n_embd = 2304;
    double decode_ms = 0.0;
    double encode_ms = 0.0;
    std::vector<float> embd;  // [n_tokens * n_embd]
};

class Inkling2Vision {
  public:
    // Loads mmproj-Inkling-2-Mini-(Q8_0|BF16).gguf into pinned zero-copy host RAM (0 MiB VRAM).
    Inkling2Vision(const std::string& mmproj_path, void* cuda_stream);
    ~Inkling2Vision();

    Inkling2Vision(const Inkling2Vision&) = delete;
    Inkling2Vision& operator=(const Inkling2Vision&) = delete;

    // Decode PNG/JPEG/BMP/WebP bytes via WIC and run CUDA inkling2v ViT + projector.
    // Reuses caller's idle GPU scratch arena (0 cudaMalloc, 0 WDDM eviction) when provided.
    EncodedImage encode_image_bytes(const uint8_t* data, size_t len, int max_pixels = 800 * 600,
                                    void* scratch_arena = nullptr, size_t scratch_bytes = 0) const;

    // Decode a data:image/...;base64,... URL or raw base64 string into image bytes.
    static std::vector<uint8_t> decode_image_url(const std::string& url);

    int projection_dim() const;
    uint64_t host_weight_bytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace ember::vision
