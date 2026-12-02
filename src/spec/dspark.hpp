#pragma once

#include "../serving/exec_snapshot/src/model/gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::spec {

struct dspark_options {
    uint64_t max_context = 4096;
    int max_block = 8; // 1 anchor + up to 7 drafts
};

struct dspark_draft_result {
    static constexpr int max_k = 7;
    static constexpr int q_width = 16;
    uint32_t tokens[max_k] = {};
    uint32_t q_ids[max_k * q_width] = {};
    float q_probs[max_k * q_width] = {};
};

class dspark_drafter {
  public:
    dspark_drafter(const std::string& gguf_path,
                   const uint8_t* target_embd_q8, int64_t embd_row_bytes,
                   const float* target_embd_norm,
                   const uint8_t* target_lm_head_q8, int64_t lm_head_row_bytes,
                   bool lm_head_split, int64_t n_vocab_padded, int64_t n_vocab_unpadded,
                   void* cuda_stream, dspark_options opt = {}, bool lm_head_is_q6k = false,
                   bool embd_is_q6k = false);
    ~dspark_drafter();

    dspark_drafter(const dspark_drafter&) = delete;
    dspark_drafter& operator=(const dspark_drafter&) = delete;

    // Ingest `rows` committed positions' 4 target hidden taps ([4][tap_row_stride][2304] fp32 on device)
    // starting at `start_pos`. Updates DSpark's 3-layer FP16 KV caches and Markov context ring.
    void ingest_taps(const float* taps4_dev, int rows, int64_t start_pos, int tap_row_stride = 0);

    // Propose `K` draft tokens (1 <= K <= 7) in ONE parallel forward pass given `anchor_token`
    // at `anchor_pos` (the position of anchor_token; drafts predict anchor_pos+1 .. anchor_pos+K).
    void draft(uint32_t anchor_token, int64_t anchor_pos, int K,
               uint32_t* out_drafts_host, double* out_draft_ms = nullptr,
               dspark_draft_result* stochastic_out = nullptr,
               float temperature = 0.0f, uint64_t seed = 0, float min_p = 0.0f);

    uint64_t device_bytes() const;
    bool is_dflash2() const;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace ember::spec
