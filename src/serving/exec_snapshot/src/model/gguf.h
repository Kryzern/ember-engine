// Dependency-free GGUF v2/v3 parser: header, metadata key-values, tensor
// descriptors and data offsets, with defensive bounds checking for hostile files.
//
// Format facts implemented here (reference: ggml/include/gguf.h header comment and
// ggml/src/gguf.cpp of llama.cpp commit 33aeb17, read-only):
//   - byte 0..3   ASCII "GGUF"
//   - u32le       version (2 or 3 accepted; v1 rejected upstream since 2024)
//   - u64le       tensor_count
//   - u64le       metadata_kv_count
//   - kv pairs    key string (u64le length + bytes), u32le value type, payload
//   - arrays      u32le element type + u64le count + packed elements; nested arrays invalid
//   - tensor info name string, u32le n_dims (<= 4), n_dims u64le sizes (contiguous
//                 dim first), u32le ggml type id, u64le data offset relative to the
//                 data section
//   - data section starts at the first multiple of `alignment` after the tensor
//     table (alignment = general.alignment u32 metadata or 32); only when tensors exist
//   - all integers little-endian; byte-swapped files are detected via the version
//     field and rejected, never converted
//
// Security invariants enforced during parse (see gguf.cpp for the exact checks):
//   - every read is bounds-checked against the source size before it happens
//   - all length/count multiplication is overflow-checked in u64
//   - string and array byte spans must fit inside the source before allocation
//   - duplicate keys / tensor names, empty keys, names >= 64 bytes are rejected
//   - tensor payloads must be aligned, non-overlapping and inside the source
//
// The parser never touches tensor payload bytes; descriptors carry absolute source
// offsets so callers can stream payloads afterwards.

#pragma once

#include "ggml_types.h"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::gguf {

inline constexpr uint32_t version_supported_max = 3;
inline constexpr uint32_t default_alignment     = 32;
inline constexpr uint64_t max_string_bytes      = 1024ull * 1024 * 1024; // matches upstream cap
inline constexpr uint64_t max_array_elements    = 1024ull * 1024 * 1024; // matches upstream cap
inline constexpr uint64_t max_entries           = 1ull << 22;            // tensors or kvs, sanity cap
inline constexpr uint64_t max_name_bytes        = 64;                    // ggml fixed-name compatibility
inline constexpr uint32_t max_dims              = 4;

enum class value_type : uint32_t {
    u8     = 0,
    i8     = 1,
    u16    = 2,
    i16    = 3,
    u32    = 4,
    i32    = 5,
    f32    = 6,
    boolean = 7,
    string = 8,
    array  = 9,
    u64    = 10,
    i64    = 11,
    f64    = 12,
};

// Byte size of one scalar of a numeric/bool type, 0 for string/array/invalid.
uint32_t scalar_size(value_type t);
const char* value_type_name(value_type t);

struct value {
    value_type type  = value_type::u8; // element type when is_array
    bool       is_array = false;
    uint64_t   count = 1;              // array length; 1 for scalars

    // numeric/bool payload in the file's little-endian encoding, count*scalar_size bytes.
    std::vector<uint8_t> bytes;
    // string payload: exactly one entry for scalar strings, count entries for string arrays.
    std::vector<std::string> strings;

    // Typed scalar accessors; false on type mismatch or array values.
    bool as_u32(uint32_t& out) const;
    bool as_i32(int32_t& out) const;
    bool as_u64(uint64_t& out) const;
    bool as_i64(int64_t& out) const;
    bool as_f32(float& out) const;
    bool as_f64(double& out) const;
    bool as_bool(bool& out) const;
    bool as_string(std::string& out) const;

    // Numeric array element access with type conversion to double/u64 for inspection tools.
    bool arr_elem_u64(uint64_t idx, uint64_t& out) const;
    bool arr_elem_f64(uint64_t idx, double& out) const;
    bool arr_elem_bool(uint64_t idx, bool& out) const;
};

struct tensor_info {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    ne[4] = {1, 1, 1, 1}; // contiguous dim first, as stored
    uint32_t    type = 0;             // ggml type id
    uint64_t    payload_offset = 0;   // absolute offset in the source
    uint64_t    payload_bytes = 0;    // packed byte size from the type table

    uint64_t elements() const;
};

enum class errc {
    ok = 0,
    io,                // source read failure
    bad_magic,
    bad_version,        // version 0, 1 or > supported
    endianness_mismatch, // version bytes look byte-swapped
    truncated,          // source ends inside a structure
    oversized,          // a count/length exceeds caps or the source size
    overflow,           // arithmetic overflow in sizes/offsets
    duplicate_key,
    duplicate_tensor,
    empty_key,
    bad_value_type,
    bad_alignment,
    bad_dims,
    bad_type_id,
    bad_block_geometry, // ne[0] not divisible by the type's block size
    bad_tensor_offset,  // misaligned, overlapping or out-of-source payload
};

const char* errc_name(errc c);

struct error {
    errc       code = errc::ok;
    std::string detail;      // human-readable specifics, never user-controlled formats
    uint64_t    position = 0; // source offset near the failure

    explicit operator bool() const { return code != errc::ok; }
};

// Random-access byte source. read() must copy exactly len bytes or return false.
class source {
  public:
    virtual ~source() = default;
    virtual bool     read(uint64_t offset, void* dst, uint64_t len) const = 0;
    virtual uint64_t size() const = 0;
};

// Portable FILE*-backed source. Opens read-only/binary; large-file safe on Windows.
class file_source final : public source {
  public:
    explicit file_source(const std::string& path);
    ~file_source() override;

    file_source(const file_source&) = delete;
    file_source& operator=(const file_source&) = delete;

    bool     is_open() const { return file_ != nullptr; }
    bool     read(uint64_t offset, void* dst, uint64_t len) const override;
    uint64_t size() const override { return size_; }
    const std::string& path() const { return path_; }

  private:
    std::FILE* file_ = nullptr;
    uint64_t   size_ = 0;
    std::string path_;
    mutable std::mutex io_mutex_; // stdio seek+read is serialized for thread-safe random access
};

// Contiguous-memory source for tests and embedded blobs.
class memory_source final : public source {
  public:
    memory_source(const void* data, uint64_t len) : data_(static_cast<const uint8_t*>(data)), len_(len) {}
    bool     read(uint64_t offset, void* dst, uint64_t len) const override;
    uint64_t size() const override { return len_; }

  private:
    const uint8_t* data_;
    uint64_t len_;
};

struct file {
    uint32_t version = 0;
    uint32_t alignment = default_alignment;
    uint64_t data_offset = 0;    // absolute source offset of the tensor data section
    uint64_t header_bytes = 0;   // source bytes consumed before data_offset padding

    // section positions in the source, for verbatim metadata extraction:
    // the kv section is [kv_begin, kv_end) and the tensor table [table_begin, table_end)
    uint64_t kv_begin = 0;
    uint64_t kv_end = 0;
    uint64_t table_begin = 0;
    uint64_t table_end = 0;

    std::vector<value>       kv_values;
    std::vector<std::string> kv_keys;
    std::unordered_map<std::string, uint64_t> kv_index;

    std::vector<tensor_info> tensors;
    std::unordered_map<std::string, uint64_t> tensor_index;

    const value* find_kv(const std::string& key) const;
    const tensor_info* find_tensor(const std::string& name) const;

    // Typed metadata convenience: false when missing or wrong type.
    bool get_u32(const std::string& key, uint32_t& out) const;
    bool get_i32(const std::string& key, int32_t& out) const;
    bool get_u64(const std::string& key, uint64_t& out) const;
    bool get_f32(const std::string& key, float& out) const;
    bool get_f64(const std::string& key, double& out) const;
    bool get_bool(const std::string& key, bool& out) const;
    bool get_string(const std::string& key, std::string& out) const;
};

// Parses the full header/metadata/tensor-table and validates payload geometry.
// On success err.code == errc::ok. The source must remain alive for later payload streaming.
file parse(const source& src, error& err);

// Parses a standalone kv section of exactly kv_count pairs at `offset` (the artifact
// container stores GGUF metadata verbatim in this form). Populates the kv fields of
// the returned file; tensor/table/data fields stay zero.
file parse_kv_section(const source& src, uint64_t offset, uint64_t kv_count, error& err);

// Little-endian scalar decode/encode helpers (host-endianness independent).
uint16_t load_le16(const void* p);
uint32_t load_le32(const void* p);
uint64_t load_le64(const void* p);
void     store_le32(void* p, uint32_t v);
void     store_le64(void* p, uint64_t v);

} // namespace ember::gguf
