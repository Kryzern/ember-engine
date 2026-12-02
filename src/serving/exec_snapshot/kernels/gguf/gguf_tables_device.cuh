// Device constant-memory IQ3_S grid table, compile-time initialized into the
// module image (no cudaMemcpyToSymbol needed). Values come from the same single
// source of truth as the host table: src/formats/gguf/iq3s_grid_values.inc.

#pragma once

#include <cstdint>

__constant__ const uint32_t iq3s_grid_ct[512] = {
#include "../../src/formats/gguf/iq3s_grid_values.inc"
};
