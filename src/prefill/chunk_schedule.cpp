#include "chunk_schedule.h"

namespace ember::prefill {

bool check_geometry(const Geometry& g, const char** violation) noexcept {
    const char* what = nullptr;
    bool ok = true;
    if (g.window == 0 || g.ring_capacity == 0 || g.conv_slots == 0 || g.conv_depth < 2 ||
        g.max_context == 0) {
        what = "geometry fields must be nonzero and conv_depth >= 2";
        ok = false;
    } else if (!inline_write_scan_safe(g.ring_capacity, g.window, g.max_verify_rows)) {
        what = "R1: ring_capacity must be >= window + max_verify_rows - 1";
        ok = false;
    } else if (g.ring_capacity < g.window - 1) {
        what = "R2: ring_capacity must be >= window - 1 for deferred prefill writeback";
        ok = false;
    } else if (!conv_inline_write_safe(g.conv_slots, g.conv_depth - 1 + 1, g.max_verify_rows)) {
        // conv_depth taps means depth-1 history positions plus the row itself.
        what = "R3: conv_slots must be >= max_verify_rows + conv_depth - 1";
        ok = false;
    }
    if (!ok && violation != nullptr) { *violation = what; }
    return ok;
}

}  // namespace ember::prefill
