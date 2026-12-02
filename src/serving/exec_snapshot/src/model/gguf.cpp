#include "gguf.h"

#include <algorithm>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ember::gguf {

uint16_t load_le16(const void* p) {
    const auto* b = static_cast<const uint8_t*>(p);
    return static_cast<uint16_t>(b[0] | (uint16_t(b[1]) << 8));
}

uint32_t load_le32(const void* p) {
    const auto* b = static_cast<const uint8_t*>(p);
    return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}

uint64_t load_le64(const void* p) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint64_t lo = load_le32(b);
    uint64_t hi = load_le32(b + 4);
    return lo | (hi << 32);
}

void store_le32(void* p, uint32_t v) {
    auto* b = static_cast<uint8_t*>(p);
    b[0] = uint8_t(v);
    b[1] = uint8_t(v >> 8);
    b[2] = uint8_t(v >> 16);
    b[3] = uint8_t(v >> 24);
}

void store_le64(void* p, uint64_t v) {
    auto* b = static_cast<uint8_t*>(p);
    store_le32(b, uint32_t(v));
    store_le32(b + 4, uint32_t(v >> 32));
}

uint32_t scalar_size(value_type t) {
    switch (t) {
        case value_type::u8:
        case value_type::i8:
        case value_type::boolean: return 1;
        case value_type::u16:
        case value_type::i16:     return 2;
        case value_type::u32:
        case value_type::i32:
        case value_type::f32:     return 4;
        case value_type::u64:
        case value_type::i64:
        case value_type::f64:     return 8;
        default:                  return 0;
    }
}

const char* value_type_name(value_type t) {
    switch (t) {
        case value_type::u8:      return "u8";
        case value_type::i8:      return "i8";
        case value_type::u16:     return "u16";
        case value_type::i16:     return "i16";
        case value_type::u32:     return "u32";
        case value_type::i32:     return "i32";
        case value_type::f32:     return "f32";
        case value_type::boolean: return "bool";
        case value_type::string:  return "str";
        case value_type::array:   return "arr";
        case value_type::u64:     return "u64";
        case value_type::i64:     return "i64";
        case value_type::f64:     return "f64";
    }
    return "?";
}

const char* errc_name(errc c) {
    switch (c) {
        case errc::ok:                  return "ok";
        case errc::io:                  return "io_error";
        case errc::bad_magic:           return "bad_magic";
        case errc::bad_version:         return "bad_version";
        case errc::endianness_mismatch: return "endianness_mismatch";
        case errc::truncated:           return "truncated";
        case errc::oversized:           return "oversized";
        case errc::overflow:            return "overflow";
        case errc::duplicate_key:       return "duplicate_key";
        case errc::duplicate_tensor:    return "duplicate_tensor";
        case errc::empty_key:           return "empty_key";
        case errc::bad_value_type:      return "bad_value_type";
        case errc::bad_alignment:       return "bad_alignment";
        case errc::bad_dims:            return "bad_dims";
        case errc::bad_type_id:         return "bad_type_id";
        case errc::bad_block_geometry:  return "bad_block_geometry";
        case errc::bad_tensor_offset:   return "bad_tensor_offset";
    }
    return "?";
}

bool value::as_u32(uint32_t& out) const {
    if (is_array || bytes.size() != 4) return false;
    switch (type) {
        case value_type::u32:
        case value_type::i32: out = load_le32(bytes.data()); return true;
        default: return false;
    }
}

bool value::as_i32(int32_t& out) const {
    uint32_t u;
    if (!as_u32(u)) return false;
    out = static_cast<int32_t>(u);
    return true;
}

bool value::as_u64(uint64_t& out) const {
    if (is_array) return false;
    if (bytes.size() == 8) {
        switch (type) {
            case value_type::u64:
            case value_type::i64: out = load_le64(bytes.data()); return true;
            default: return false;
        }
    }
    if (bytes.size() == 4) {
        uint32_t u;
        if (!as_u32(u)) return false;
        out = u;
        return true;
    }
    if (bytes.size() == 2 && (type == value_type::u16 || type == value_type::i16)) {
        out = load_le16(bytes.data());
        return true;
    }
    if (bytes.size() == 1 && (type == value_type::u8 || type == value_type::i8)) {
        out = bytes[0];
        return true;
    }
    return false;
}

bool value::as_i64(int64_t& out) const {
    uint64_t u;
    if (!as_u64(u)) return false;
    out = static_cast<int64_t>(u);
    return true;
}

bool value::as_f32(float& out) const {
    if (is_array || type != value_type::f32 || bytes.size() != 4) return false;
    uint32_t u = load_le32(bytes.data());
    static_assert(sizeof(float) == 4);
    std::memcpy(&out, &u, 4);
    return true;
}

bool value::as_f64(double& out) const {
    if (is_array || type != value_type::f64 || bytes.size() != 8) return false;
    uint64_t u = load_le64(bytes.data());
    static_assert(sizeof(double) == 8);
    std::memcpy(&out, &u, 8);
    return true;
}

bool value::as_bool(bool& out) const {
    if (is_array || type != value_type::boolean || bytes.size() != 1) return false;
    out = bytes[0] != 0;
    return true;
}

bool value::as_string(std::string& out) const {
    if (is_array || type != value_type::string || strings.size() != 1) return false;
    out = strings[0];
    return true;
}

bool value::arr_elem_u64(uint64_t idx, uint64_t& out) const {
    if (!is_array || idx >= count || type == value_type::string) return false;
    const uint32_t sz = scalar_size(type);
    if (!sz || bytes.size() < (idx + 1) * uint64_t(sz)) return false;
    const uint8_t* p = bytes.data() + idx * sz;
    switch (sz) {
        case 1: out = p[0]; return true;
        case 2: out = load_le16(p); return true;
        case 4: out = load_le32(p); return true;
        case 8: out = load_le64(p); return true;
    }
    return false;
}

bool value::arr_elem_f64(uint64_t idx, double& out) const {
    if (!is_array || idx >= count) return false;
    if (type == value_type::f32) {
        const uint8_t* p = bytes.data() + idx * 4;
        if (bytes.size() < (idx + 1) * 4) return false;
        uint32_t u = load_le32(p);
        float f;
        std::memcpy(&f, &u, 4);
        out = f;
        return true;
    }
    if (type == value_type::f64) {
        if (bytes.size() < (idx + 1) * 8) return false;
        uint64_t u = load_le64(bytes.data() + idx * 8);
        std::memcpy(&out, &u, 8);
        return true;
    }
    uint64_t u;
    if (!arr_elem_u64(idx, u)) return false;
    out = static_cast<double>(u);
    return true;
}

bool value::arr_elem_bool(uint64_t idx, bool& out) const {
    if (!is_array || type != value_type::boolean || idx >= count) return false;
    if (bytes.size() <= idx) return false;
    out = bytes[idx] != 0;
    return true;
}

uint64_t tensor_info::elements() const {
    uint64_t n = ne[0];
    for (int i = 1; i < 4; ++i) n *= ne[i];
    return n;
}

// file_source -----------------------------------------------------------------

#ifdef _WIN32
static std::wstring utf8_to_wide(const std::string& path) {
    if (path.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                                      static_cast<int>(path.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                            static_cast<int>(path.size()), out.data(), n) != n) return {};
    return out;
}
#endif

file_source::file_source(const std::string& path) : path_(path) {
#ifdef _WIN32
    const std::wstring wide = utf8_to_wide(path);
    if (!wide.empty()) file_ = _wfopen(wide.c_str(), L"rb");
#else
    file_ = std::fopen(path.c_str(), "rb");
#endif
    if (!file_) return;
#ifdef _WIN32
    if (_fseeki64(file_, 0, SEEK_END) != 0) {
        std::fclose(file_);
        file_ = nullptr;
        return;
    }
    const int64_t end = _ftelli64(file_);
#else
    if (std::fseek(file_, 0, SEEK_END) != 0) {
        std::fclose(file_);
        file_ = nullptr;
        return;
    }
    const long end = std::ftell(file_);
#endif
    if (end < 0) {
        std::fclose(file_);
        file_ = nullptr;
        return;
    }
    size_ = static_cast<uint64_t>(end);
}

file_source::~file_source() {
    if (file_) std::fclose(file_);
}

bool file_source::read(uint64_t offset, void* dst, uint64_t len) const {
    if (!file_) return false;
    if (len == 0) return true;
    if (offset > size_ || len > size_ - offset) return false;
    std::lock_guard<std::mutex> lock(io_mutex_);
#ifdef _WIN32
    if (_fseeki64(file_, static_cast<int64_t>(offset), SEEK_SET) != 0) return false;
#else
    if (std::fseek(file_, static_cast<long>(offset), SEEK_SET) != 0) return false;
#endif
    // fread is bounded by size_t; chunk the read for very large spans
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t left = len;
    while (left > 0) {
        const size_t chunk = left > (1ull << 30) ? (1u << 30) : static_cast<size_t>(left);
        if (std::fread(out, 1, chunk, file_) != chunk) return false;
        out += chunk;
        left -= chunk;
    }
    return true;
}

bool memory_source::read(uint64_t offset, void* dst, uint64_t len) const {
    if (len == 0) return true;
    if (!data_ || offset > len_ || len > len_ - offset) return false;
    std::memcpy(dst, data_ + offset, static_cast<size_t>(len));
    return true;
}

// cursor ----------------------------------------------------------------------

namespace {

// Sequential reader over a source with mandatory pre-read bounds checks. Header
// parsing is millions of tiny forward reads on real files, so reads are served
// through a refill window; spans larger than the window bypass it directly.
struct cursor {
    static constexpr uint64_t window_bytes = 1u << 20;

    const source& src;
    uint64_t pos = 0;
    uint64_t buf_lo = 0; // source range [buf_lo, buf_hi) currently in buf
    uint64_t buf_hi = 0;
    std::vector<uint8_t> buf;

    explicit cursor(const source& s, uint64_t start = 0) : src(s), pos(start) { buf.resize(window_bytes); }

    bool fill() {
        if (pos >= src.size()) return false;
        const uint64_t want = std::min<uint64_t>(window_bytes, src.size() - pos);
        if (!src.read(pos, buf.data(), want)) return false;
        buf_lo = pos;
        buf_hi = pos + want;
        return true;
    }

    bool read(void* dst, uint64_t len) {
        auto* out = static_cast<uint8_t*>(dst);
        uint64_t left = len;
        while (left > 0) {
            if (pos < buf_lo || pos >= buf_hi) {
                if (left >= window_bytes / 2) {
                    // large span: bypass the window, no copy amplification
                    if (!src.read(pos, out, left)) return false;
                    pos += left;
                    return true;
                }
                if (!fill()) return false;
            }
            const uint64_t avail = buf_hi - pos;
            const uint64_t take = std::min(avail, left);
            std::memcpy(out, buf.data() + (pos - buf_lo), static_cast<size_t>(take));
            out += take;
            pos += take;
            left -= take;
        }
        return true;
    }

    bool u8(uint8_t& v)  { return read(&v, 1); }
    bool u32(uint32_t& v) {
        uint8_t b[4];
        if (!read(b, 4)) return false;
        v = load_le32(b);
        return true;
    }
    bool u64(uint64_t& v) {
        uint8_t b[8];
        if (!read(b, 8)) return false;
        v = load_le64(b);
        return true;
    }

    uint64_t remaining() const {
        const uint64_t sz = src.size();
        return pos < sz ? sz - pos : 0;
    }
};

void fail(error& err, errc code, const cursor& c, const std::string& detail) {
    err.code = code;
    err.detail = detail;
    err.position = c.pos;
}

void fail(error& err, errc code, uint64_t pos, const std::string& detail) {
    err.code = code;
    err.detail = detail;
    err.position = pos;
}

bool valid_value_type(uint32_t t) {
    return t <= static_cast<uint32_t>(value_type::f64);
}

// Reads a length-prefixed string with pre-allocation bounds checks.
bool read_string(cursor& c, std::string& out, error& err, const char* what, uint64_t hard_cap) {
    uint64_t len = 0;
    if (!c.u64(len)) {
        fail(err, errc::truncated, c, std::string("truncated reading ") + what + " length");
        return false;
    }
    if (len > hard_cap) {
        fail(err, errc::oversized, c, std::string(what) + " length exceeds cap");
        return false;
    }
    if (len > c.remaining()) {
        fail(err, errc::oversized, c, std::string(what) + " length exceeds remaining source bytes");
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len && !c.read(out.data(), len)) {
        fail(err, errc::truncated, c, std::string("truncated reading ") + what);
        return false;
    }
    return true;
}

// Reads one metadata value payload (scalar or array body) after the type tag.
bool read_value_payload(cursor& c, value& v, error& err, const std::string& key) {
    if (v.type == value_type::string) {
        std::string s;
        if (!read_string(c, s, err, "string value", max_string_bytes)) return false;
        v.strings.push_back(std::move(s));
        v.count = 1;
        return true;
    }
    const uint32_t sz = scalar_size(v.type);
    if (!sz) {
        fail(err, errc::bad_value_type, c, "scalar of type array/invalid for key '" + key + "'");
        return false;
    }
    v.bytes.resize(sz);
    v.count = 1;
    if (!c.read(v.bytes.data(), sz)) {
        fail(err, errc::truncated, c, "truncated in scalar value of key '" + key + "'");
        return false;
    }
    return true;
}

bool read_array_payload(cursor& c, value& v, error& err, const std::string& key) {
    uint32_t elem_type_u = 0;
    if (!c.u32(elem_type_u)) {
        fail(err, errc::truncated, c, "truncated reading array element type of key '" + key + "'");
        return false;
    }
    if (!valid_value_type(elem_type_u) || elem_type_u == static_cast<uint32_t>(value_type::array)) {
        fail(err, errc::bad_value_type, c, "invalid or nested array element type for key '" + key + "'");
        return false;
    }
    v.type = static_cast<value_type>(elem_type_u);

    uint64_t n = 0;
    if (!c.u64(n)) {
        fail(err, errc::truncated, c, "truncated reading array length of key '" + key + "'");
        return false;
    }
    if (n > max_array_elements) {
        fail(err, errc::oversized, c, "array length of key '" + key + "' exceeds cap");
        return false;
    }
    v.count = n;

    if (v.type == value_type::string) {
        v.strings.reserve(static_cast<size_t>(std::min<uint64_t>(n, 1u << 20)));
        for (uint64_t i = 0; i < n; ++i) {
            std::string s;
            if (!read_string(c, s, err, "array string element", max_string_bytes)) return false;
            v.strings.push_back(std::move(s));
        }
        return true;
    }

    const uint32_t sz = scalar_size(v.type);
    if (!sz) {
        fail(err, errc::bad_value_type, c, "array element type has no size for key '" + key + "'");
        return false;
    }
    if (n && n > c.remaining() / sz) {
        fail(err, errc::oversized, c, "array byte span of key '" + key + "' exceeds remaining source bytes");
        return false;
    }
    v.bytes.resize(static_cast<size_t>(n) * sz);
    if (n && !c.read(v.bytes.data(), static_cast<uint64_t>(v.bytes.size()))) {
        fail(err, errc::truncated, c, "truncated in array payload of key '" + key + "'");
        return false;
    }
    return true;
}

uint64_t pad_to(uint64_t x, uint64_t alignment) {
    // alignment is a nonzero power of two; x + alignment - 1 cannot overflow for offsets < 2^63
    return (x + alignment - 1) & ~(alignment - 1);
}

// Reads exactly n_kv metadata pairs at the cursor position into f.
bool read_kv_pairs(cursor& c, uint64_t n_kv, file& f, error& err) {
    f.kv_values.reserve(static_cast<size_t>(n_kv));
    f.kv_keys.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!read_string(c, key, err, "kv key", max_string_bytes)) return false;
        if (key.empty()) {
            fail(err, errc::empty_key, c, "empty key at kv index " + std::to_string(i));
            return false;
        }
        if (f.kv_index.count(key)) {
            fail(err, errc::duplicate_key, c, "duplicate key '" + key + "'");
            return false;
        }
        uint32_t type_u = 0;
        if (!c.u32(type_u)) {
            fail(err, errc::truncated, c, "truncated at value type of key '" + key + "'");
            return false;
        }
        if (!valid_value_type(type_u)) {
            fail(err, errc::bad_value_type, c, "invalid value type for key '" + key + "'");
            return false;
        }
        value v;
        const bool is_array = type_u == static_cast<uint32_t>(value_type::array);
        v.is_array = is_array;
        v.type = static_cast<value_type>(type_u);
        bool ok;
        if (is_array) {
            ok = read_array_payload(c, v, err, key);
        } else {
            ok = read_value_payload(c, v, err, key);
        }
        if (!ok) return false;
        f.kv_index.emplace(key, f.kv_values.size());
        f.kv_keys.push_back(key);
        f.kv_values.push_back(std::move(v));
    }
    return true;
}

} // namespace

// file accessors --------------------------------------------------------------

const value* file::find_kv(const std::string& key) const {
    const auto it = kv_index.find(key);
    return it == kv_index.end() ? nullptr : &kv_values[it->second];
}

const tensor_info* file::find_tensor(const std::string& name) const {
    const auto it = tensor_index.find(name);
    return it == tensor_index.end() ? nullptr : &tensors[it->second];
}

bool file::get_u32(const std::string& key, uint32_t& out) const {
    const value* v = find_kv(key);
    return v && v->as_u32(out);
}
bool file::get_i32(const std::string& key, int32_t& out) const {
    const value* v = find_kv(key);
    return v && v->as_i32(out);
}
bool file::get_u64(const std::string& key, uint64_t& out) const {
    const value* v = find_kv(key);
    return v && v->as_u64(out);
}
bool file::get_f32(const std::string& key, float& out) const {
    const value* v = find_kv(key);
    return v && v->as_f32(out);
}
bool file::get_f64(const std::string& key, double& out) const {
    const value* v = find_kv(key);
    return v && v->as_f64(out);
}
bool file::get_bool(const std::string& key, bool& out) const {
    const value* v = find_kv(key);
    return v && v->as_bool(out);
}
bool file::get_string(const std::string& key, std::string& out) const {
    const value* v = find_kv(key);
    return v && v->as_string(out);
}

// parse -----------------------------------------------------------------------

file parse(const source& src, error& err) {
    file f;
    err = {};
    cursor c{src, 0};

    const uint64_t src_size = src.size();

    // magic
    {
        char magic[4];
        if (!c.read(magic, 4)) {
            fail(err, errc::truncated, c, "source smaller than magic");
            return f;
        }
        if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
            fail(err, errc::bad_magic, c, "magic is not 'GGUF'");
            return f;
        }
    }

    // version
    {
        uint32_t version = 0;
        if (!c.u32(version)) {
            fail(err, errc::truncated, c, "truncated at version");
            return f;
        }
        // a big-endian file's version bytes read as a huge little-endian number with zero low bits
        if ((version & 0xFFFF) == 0) {
            fail(err, errc::endianness_mismatch, c, "version field looks byte-swapped; non-little-endian files are rejected");
            return f;
        }
        if (version < 2 || version > version_supported_max) {
            fail(err, errc::bad_version, c, "unsupported gguf version " + std::to_string(version));
            return f;
        }
        f.version = version;
    }

    // counts
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.u64(n_tensors) || !c.u64(n_kv)) {
        fail(err, errc::truncated, c, "truncated at header counts");
        return f;
    }
    if (n_tensors > max_entries || n_kv > max_entries) {
        fail(err, errc::oversized, c, "tensor/kv counts exceed sanity cap");
        return f;
    }
    // feasibility: each kv needs at least 8+4 bytes (empty key string + type), each tensor
    // info at least 8+4+4+8 = 24 bytes (empty name + n_dims + type + offset)
    if (n_kv > c.remaining() / 12 || n_tensors > c.remaining() / 24) {
        fail(err, errc::oversized, c, "tensor/kv counts impossible for source size");
        return f;
    }

    // metadata kv pairs
    f.kv_begin = c.pos;
    if (!read_kv_pairs(c, n_kv, f, err)) return f;
    f.kv_end = c.pos;
    f.table_begin = c.pos;

    // alignment
    {
        const value* al = f.find_kv("general.alignment");
        if (al) {
            uint32_t a = 0;
            if (!al->as_u32(a)) {
                fail(err, errc::bad_alignment, c, "general.alignment is not u32");
                return f;
            }
            if (a == 0 || (a & (a - 1)) != 0) {
                fail(err, errc::bad_alignment, c, "general.alignment is not a power of two");
                return f;
            }
            f.alignment = a;
        }
    }

    // tensor table
    f.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        tensor_info ti;
        if (!read_string(c, ti.name, err, "tensor name", max_string_bytes)) return f;
        if (ti.name.size() >= max_name_bytes) {
            fail(err, errc::oversized, c, "tensor name too long at index " + std::to_string(i));
            return f;
        }
        if (ti.name.empty()) {
            fail(err, errc::oversized, c, "empty tensor name at index " + std::to_string(i));
            return f;
        }
        if (f.tensor_index.count(ti.name)) {
            fail(err, errc::duplicate_tensor, c, "duplicate tensor name '" + ti.name + "'");
            return f;
        }

        uint32_t n_dims = 0;
        if (!c.u32(n_dims)) {
            fail(err, errc::truncated, c, "truncated at n_dims of tensor '" + ti.name + "'");
            return f;
        }
        if (n_dims == 0 || n_dims > max_dims) {
            fail(err, errc::bad_dims, c, "tensor '" + ti.name + "' has invalid n_dims " + std::to_string(n_dims));
            return f;
        }
        ti.n_dims = n_dims;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!c.u64(ti.ne[d])) {
                fail(err, errc::truncated, c, "truncated at dims of tensor '" + ti.name + "'");
                return f;
            }
            // dims must fit the element-count multiplication in u64 with headroom;
            // reject individual dims at the int64 positive range like the reference
            if (ti.ne[d] > uint64_t(INT64_MAX)) {
                fail(err, errc::overflow, c, "tensor '" + ti.name + "' dim exceeds int64 range");
                return f;
            }
        }
        // checked element-count product
        {
            uint64_t acc = ti.ne[0];
            for (int d = 1; d < 4; ++d) {
                const uint64_t n = (d < static_cast<int>(n_dims)) ? ti.ne[d] : 1;
                ti.ne[d] = n;
                if (n > 1 && acc > UINT64_MAX / n) {
                    fail(err, errc::overflow, c, "tensor '" + ti.name + "' element count overflows u64");
                    return f;
                }
                acc *= n;
            }
        }

        uint32_t type_id = 0;
        if (!c.u32(type_id)) {
            fail(err, errc::truncated, c, "truncated at type of tensor '" + ti.name + "'");
            return f;
        }
        if (!ggml_type_known(type_id)) {
            fail(err, errc::bad_type_id, c, "tensor '" + ti.name + "' has unknown/removed ggml type " + std::to_string(type_id));
            return f;
        }
        ti.type = type_id;

        const ggml_type_traits& tr = ggml_type_info(type_id);
        if (ti.ne[0] % tr.block_elems != 0) {
            fail(err, errc::bad_block_geometry, c,
                 "tensor '" + ti.name + "' contiguous dim not divisible by block size of " + tr.name);
            return f;
        }
        // payload bytes with overflow check: rows = product of blocks-per-row and outer dims
        {
            uint64_t rows = ti.ne[0] / tr.block_elems;
            for (int d = 1; d < 4; ++d) {
                rows *= ti.ne[d]; // safe: element product was already checked, rows <= elements
            }
            if (rows > UINT64_MAX / tr.block_bytes) {
                fail(err, errc::overflow, c, "tensor '" + ti.name + "' byte size overflows u64");
                return f;
            }
            ti.payload_bytes = rows * tr.block_bytes;
        }

        uint64_t rel_offset = 0;
        if (!c.u64(rel_offset)) {
            fail(err, errc::truncated, c, "truncated at data offset of tensor '" + ti.name + "'");
            return f;
        }
        ti.payload_offset = rel_offset; // relative for now; rebased after the data offset is known

        f.tensor_index.emplace(ti.name, f.tensors.size());
        f.tensors.push_back(std::move(ti));
    }

    f.header_bytes = c.pos;
    f.table_end = c.pos;

    // data section start: aligned padding after the tensor table (only when tensors exist)
    if (!f.tensors.empty()) {
        f.data_offset = pad_to(c.pos, f.alignment);
    } else {
        f.data_offset = c.pos;
    }

    // tensor payload geometry: alignment of offsets, source containment, no overlaps
    {
        struct span {
            uint64_t begin, end, index;
        };
        std::vector<span> spans;
        spans.reserve(f.tensors.size());
        for (size_t i = 0; i < f.tensors.size(); ++i) {
            tensor_info& ti = f.tensors[i];
            const uint64_t rel = ti.payload_offset;
            if (rel % f.alignment != 0) {
                fail(err, errc::bad_tensor_offset, f.data_offset,
                     "tensor '" + ti.name + "' data offset not aligned to " + std::to_string(f.alignment));
                return f;
            }
            if (rel > UINT64_MAX - f.data_offset) {
                fail(err, errc::overflow, f.data_offset, "tensor '" + ti.name + "' offset overflows");
                return f;
            }
            const uint64_t abs_off = f.data_offset + rel;
            if (abs_off > src_size || ti.payload_bytes > src_size - abs_off) {
                fail(err, errc::bad_tensor_offset, abs_off,
                     "tensor '" + ti.name + "' payload extends past end of source");
                return f;
            }
            ti.payload_offset = abs_off;
            spans.push_back({abs_off, abs_off + ti.payload_bytes, i});
        }
        std::sort(spans.begin(), spans.end(), [](const span& a, const span& b) { return a.begin < b.begin; });
        for (size_t i = 1; i < spans.size(); ++i) {
            // zero-length payloads cannot meaningfully overlap; equal empty spans are still rejected
            if (spans[i].begin < spans[i - 1].end) {
                fail(err, errc::bad_tensor_offset, spans[i].begin,
                     "tensor '" + f.tensors[spans[i].index].name + "' payload overlaps tensor '" +
                         f.tensors[spans[i - 1].index].name + "'");
                return f;
            }
        }
    }

    return f;
}

file parse_kv_section(const source& src, uint64_t offset, uint64_t kv_count, error& err) {
    file f;
    err = {};
    if (kv_count > max_entries) {
        fail(err, errc::oversized, offset, "kv count exceeds sanity cap");
        return f;
    }
    if (offset >= src.size() && kv_count > 0) {
        fail(err, errc::truncated, offset, "kv section starts past end of source");
        return f;
    }
    cursor c{src, offset};
    f.kv_begin = offset;
    read_kv_pairs(c, kv_count, f, err);
    f.kv_end = c.pos;
    return f;
}

} // namespace ember::gguf
