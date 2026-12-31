#pragma once
// AMD has no instruction with NVIDIA's m16n8 fragment layout, and every kernel packs its operands for that layout.
// These helpers say which lane of a 32-lane wave holds each operand, so the kernels can stay as they are.
// Lane = group * 4 + t. A row g / g+8 and C row g / g+8 belong to group g; B column n belongs to group n.
#ifndef EMBER_HD
#define EMBER_HD
#endif
namespace ember::rocm {
// Lane holding the slice `t` of the A rows that this lane's outputs need.
EMBER_HD inline int mma_a_lane(int lane, int t) { return (lane & ~3) | t; }
// Lane holding the slice `t` of B column (2 * (lane & 3) + side), where side is 0 or 1.
EMBER_HD inline int mma_b_lane(int lane, int t, int side) { return (2 * (lane & 3) + side) * 4 + t; }
}
