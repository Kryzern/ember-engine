#pragma once
// Qwen4 interleaved mRoPE (config: mrope_interleaved=true, mrope_section=[11,11,10]).
//
// Text-only prompts: g_qwen4_mrope_tab == nullptr -> rope position == cache position (unchanged path).
// Prompts with images: the worker uploads a [max_seq][3] table of (t, h, w) rope positions built
// exactly like HF Qwen3-VL get_rope_index: image patches get (st, st+row, st+col) on the merged
// grid, text resumes at st + max(rows, cols). Frequency slot i picks its component like HF
// apply_interleaved_mrope: i%3==1 && i<33 -> h, i%3==2 && i<30 -> w, else t.
#include <cuda_runtime.h>
#include <cstdint>

__device__ int32_t* g_qwen4_mrope_tab = nullptr;

// fi = rotary frequency index (0..31 for the 64-dim partial rope of QSA attention / MTP).
__device__ __forceinline__ int qwen4_mrope_pos(int pos, int fi) {
    const int32_t* t = g_qwen4_mrope_tab;
    if (t == nullptr) return pos;
    const int c = (fi % 3 == 1 && fi < 33) ? 1 : ((fi % 3 == 2 && fi < 30) ? 2 : 0);
    return t[(size_t)pos * 3 + c];
}

// Indexer PRoPE (16 freqs, 1-D): use the temporal/text component.
__device__ __forceinline__ int qwen4_mrope_pos_1d(int pos) {
    const int32_t* t = g_qwen4_mrope_tab;
    return (t == nullptr) ? pos : t[(size_t)pos * 3];
}
