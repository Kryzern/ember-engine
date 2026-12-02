// ember::text::Value — order-preserving dynamic value for JSON, template contexts and the
// serving request/response model.
//
// Objects preserve member insertion order: prompt rendering must reproduce the client's exact
// member order so that a replayed conversation renders byte-identically (the inference prefix
// cache is keyed on exact bytes). JSON serialization reproduces the reference semantics of
// Python's json.dumps as llama.cpp's jinja engine implements them (raw UTF-8 output by
// default, Python float repr, byte-order key sorting); see FRONTEND-DESIGN.md.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ember::text {

class Value;
using ValuePtr = std::shared_ptr<Value>;

class Value {
public:
    enum class Type : std::uint8_t { None, Bool, Int, Double, String, Array, Object };

    using Array = std::vector<Value>;
    // insertion-ordered pairs; lookup is linear (objects in templates/requests are small)
    using Object = std::vector<std::pair<std::string, Value>>;

    Type type = Type::None;
    bool boolean = false;
    std::int64_t integer = 0;
    double real = 0.0;
    std::string str;
    Array array;
    Object object;

    Value() = default;
    static Value make_none() { return Value(); }
    static Value make_bool(bool v);
    static Value make_int(std::int64_t v);
    static Value make_double(double v);
    static Value make_string(std::string v);
    static Value make_array(Array v = {});
    static Value make_object(Object v = {});

    bool is_none() const { return type == Type::None; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_double() const { return type == Type::Double; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    // Object member access; nullptr when absent. linear scan, order-preserving insert.
    const Value* find(std::string_view key) const;
    Value* find(std::string_view key);
    // Insert or replace keeping first-insertion position for existing keys.
    void set(std::string key, Value v);
    bool contains(std::string_view key) const { return find(key) != nullptr; }

    double as_number(double fallback = 0.0) const;
    std::int64_t as_int(std::int64_t fallback = 0) const;
    bool as_bool(bool fallback = false) const;      // strict: only bool values count
    const std::string& as_string() const { return str; }

    bool operator==(const Value& other) const;
    bool operator!=(const Value& other) const { return !(*this == other); }
};

struct JsonError {
    std::string message;
    std::size_t offset = 0;
};

// Strict JSON parse: no comments, no trailing commas, no NaN/Infinity literals. Numbers
// outside int64 range parse as double. Member order is preserved; duplicate keys keep the
// first position and the last value (matching Python's json.loads object_pairs_hook order
// semantics closely enough for replay purposes).
// Throws std::runtime_error on malformed input (offset-encoded message).
Value json_parse(std::string_view text);
// Non-throwing variant.
bool json_parse(std::string_view text, Value& out, JsonError& err);

struct JsonWriteOptions {
    // separators as in Python json.dumps: defaults differ by indent, but Ember never indents
    // in canonical output paths.
    std::string item_separator = ", ";
    std::string key_separator = ": ";
    bool sort_keys = false;         // byte-order (= codepoint-order) stable sort of object keys
    bool ensure_ascii = false;      // llama.cpp jinja default: false (raw UTF-8 output)
};

// Serialize compactly/exactly per options. Floats use Python-repr formatting; non-finite
// doubles serialize as NaN/Infinity bare tokens exactly like Python's json.dumps (they are
// not valid JSON, mirroring the reference behavior).
std::string json_write(const Value& v, const JsonWriteOptions& opt = {});

// Python str(float)/repr(float) formatting: shortest round-trip digits, fixed notation for
// 1e-4 <= |v| < 1e16, scientific with two-digit signed exponent otherwise, integral floats
// keep a trailing ".0". nan/inf print as Python does.
std::string python_float_repr(double v);

// Escape a string into JSON string form (including the quotes) per the reference table:
// \", \\, \b, \f, \n, \r, \t, \u00xx for other controls; non-ASCII raw or \uXXXX-escaped
// (with surrogates) when ensure_ascii.
std::string json_escape_string(std::string_view text, bool ensure_ascii = false);

} // namespace ember::text
