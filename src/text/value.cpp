#include "text/value.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ember::text {

Value Value::make_bool(bool v) {
    Value x;
    x.type = Type::Bool;
    x.boolean = v;
    return x;
}
Value Value::make_int(std::int64_t v) {
    Value x;
    x.type = Type::Int;
    x.integer = v;
    return x;
}
Value Value::make_double(double v) {
    Value x;
    x.type = Type::Double;
    x.real = v;
    return x;
}
Value Value::make_string(std::string v) {
    Value x;
    x.type = Type::String;
    x.str = std::move(v);
    return x;
}
Value Value::make_array(Array v) {
    Value x;
    x.type = Type::Array;
    x.array = std::move(v);
    return x;
}
Value Value::make_object(Object v) {
    Value x;
    x.type = Type::Object;
    x.object = std::move(v);
    return x;
}

const Value* Value::find(std::string_view key) const {
    for (const auto& [k, v] : object) {
        if (k == key) return &v;
    }
    return nullptr;
}
Value* Value::find(std::string_view key) {
    for (auto& [k, v] : object) {
        if (k == key) return &v;
    }
    return nullptr;
}
void Value::set(std::string key, Value v) {
    for (auto& [k, slot] : object) {
        if (k == key) {
            slot = std::move(v);
            return;
        }
    }
    object.emplace_back(std::move(key), std::move(v));
}

double Value::as_number(double fallback) const {
    if (type == Type::Int) return static_cast<double>(integer);
    if (type == Type::Double) return real;
    return fallback;
}
std::int64_t Value::as_int(std::int64_t fallback) const {
    if (type == Type::Int) return integer;
    if (type == Type::Double) return static_cast<std::int64_t>(real);
    return fallback;
}
bool Value::as_bool(bool fallback) const {
    if (type == Type::Bool) return boolean;
    return fallback;
}

bool Value::operator==(const Value& other) const {
    if (type != other.type) return false;
    switch (type) {
        case Type::None: return true;
        case Type::Bool: return boolean == other.boolean;
        case Type::Int: return integer == other.integer;
        case Type::Double: return real == other.real;
        case Type::String: return str == other.str;
        case Type::Array: return array == other.array;
        case Type::Object: return object == other.object;
    }
    return false;
}

// --------------------------------------------------------------------------- float formatting

std::string python_float_repr(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";

    // shortest round-trip decimal digits + decimal exponent, via to_chars scientific
    char buf[40];
    const auto out = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string sci(buf, out.ptr);
    // sci looks like [-]d[.ddd]e[+-]xx — collect the mantissa digits and the exponent
    const bool neg = !sci.empty() && sci[0] == '-';
    const std::size_t epos = sci.find('e');
    std::string digits;
    for (std::size_t i = (neg ? 1 : 0); i < epos; ++i) {
        if (sci[i] != '.') digits.push_back(sci[i]);
    }
    // strip trailing zeros (1.500e3 -> digits "15" reads back identically once re-positioned)
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int exp10 = std::atoi(sci.c_str() + epos + 1);

    const int n = static_cast<int>(digits.size());
    const int point = exp10 + 1;  // digits before the decimal point in fixed notation
    std::string out_str = neg ? "-" : "";
    if (point > -4 && point <= 16) {
        if (point <= 0) {
            out_str += "0." + std::string(static_cast<std::size_t>(-point), '0') + digits;
        } else if (point >= n) {
            out_str += digits + std::string(static_cast<std::size_t>(point - n), '0') + ".0";
        } else {
            out_str += digits.substr(0, static_cast<std::size_t>(point)) + "." +
                       digits.substr(static_cast<std::size_t>(point));
        }
    } else {
        char ebuf[16];
        std::snprintf(ebuf, sizeof(ebuf), "e%c%02d", exp10 < 0 ? '-' : '+',
                      exp10 < 0 ? -exp10 : exp10);
        out_str += digits.substr(0, 1);
        if (n > 1) out_str += "." + digits.substr(1);
        out_str += ebuf;
    }
    return out_str;
}

// --------------------------------------------------------------------------- JSON writing

std::string json_escape_string(std::string_view text, bool ensure_ascii) {
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        switch (c) {
            case '"': out += "\\\""; ++i; continue;
            case '\\': out += "\\\\"; ++i; continue;
            case '\b': out += "\\b"; ++i; continue;
            case '\f': out += "\\f"; ++i; continue;
            case '\n': out += "\\n"; ++i; continue;
            case '\r': out += "\\r"; ++i; continue;
            case '\t': out += "\\t"; ++i; continue;
            default: break;
        }
        if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
            ++i;
            continue;
        }
        if (c < 0x80 || !ensure_ascii) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        // ensure_ascii: escape the decoded codepoint as \uXXXX (surrogate pair above BMP);
        // invalid input bytes escape as U+FFFD, matching the reference implementation.
        std::size_t len = 1;
        std::uint32_t cp = 0xFFFD;
        if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(text[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
            cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(text[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(text[i + 3]) & 0x3Fu);
            len = 4;
        }
        auto append_u16 = [&out](std::uint32_t value) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", value);
            out += buf;
        };
        if (cp <= 0xFFFF) {
            append_u16(cp);
        } else {
            const std::uint32_t v = cp - 0x10000;
            append_u16(0xD800 + (v >> 10));
            append_u16(0xDC00 + (v & 0x3FF));
        }
        i += len;
    }
    out.push_back('"');
    return out;
}

namespace {

void json_write_into(std::string& out, const Value& v, const JsonWriteOptions& opt, int depth) {
    if (depth > 200) {
        throw std::runtime_error("json_write: value nested too deeply");
    }
    switch (v.type) {
        case Value::Type::None: out += "null"; return;
        case Value::Type::Bool: out += v.boolean ? "true" : "false"; return;
        case Value::Type::Int: {
            char buf[24];
            const auto r = std::to_chars(buf, buf + sizeof(buf), v.integer);
            out.append(buf, r.ptr);
            return;
        }
        case Value::Type::Double: {
            if (std::isnan(v.real)) {
                out += "NaN";
            } else if (std::isinf(v.real)) {
                out += v.real < 0 ? "-Infinity" : "Infinity";
            } else {
                out += python_float_repr(v.real);
            }
            return;
        }
        case Value::Type::String: {
            out += json_escape_string(v.str, opt.ensure_ascii);
            return;
        }
        case Value::Type::Array: {
            out.push_back('[');
            for (std::size_t i = 0; i < v.array.size(); ++i) {
                if (i) out += opt.item_separator;
                json_write_into(out, v.array[i], opt, depth + 1);
            }
            out.push_back(']');
            return;
        }
        case Value::Type::Object: {
            std::vector<const std::pair<std::string, Value>*> items;
            items.reserve(v.object.size());
            for (const auto& kv : v.object) items.push_back(&kv);
            if (opt.sort_keys) {
                std::stable_sort(items.begin(), items.end(),
                                 [](const auto* a, const auto* b) { return a->first < b->first; });
            }
            out.push_back('{');
            bool first = true;
            for (const auto* kv : items) {
                if (!first) out += opt.item_separator;
                first = false;
                out += json_escape_string(kv->first, opt.ensure_ascii);
                out += opt.key_separator;
                json_write_into(out, kv->second, opt, depth + 1);
            }
            out.push_back('}');
            return;
        }
    }
}

} // namespace

std::string json_write(const Value& v, const JsonWriteOptions& opt) {
    std::string out;
    json_write_into(out, v, opt, 0);
    return out;
}

// --------------------------------------------------------------------------- JSON parsing

namespace {

struct Parser {
    std::string_view text;
    std::size_t pos = 0;
    int depth = 0;

    // nesting cap: matches the writer's round-trip boundary and keeps both the recursive
    // parser and the recursive Value destructor inside a small, fixed stack budget —
    // hostile deeply-nested input must produce a parse error, never a crash
    static constexpr int kMaxDepth = 200;

    [[noreturn]] void fail(const std::string& msg) {
        throw std::runtime_error("JSON parse error at byte " + std::to_string(pos) + ": " + msg);
    }

    char peek() const { return pos < text.size() ? text[pos] : '\0'; }
    char take() { return pos < text.size() ? text[pos++] : '\0'; }

    void skip_ws() {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' ||
                                     text[pos] == '\r')) {
            ++pos;
        }
    }

    void expect(char c, const char* what) {
        if (take() != c) fail(std::string("expected ") + what);
    }

    Value parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return Value::make_string(parse_string());
        if (c == 't') return parse_literal("true", Value::make_bool(true));
        if (c == 'f') return parse_literal("false", Value::make_bool(false));
        if (c == 'n') return parse_literal("null", Value::make_none());
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail("unexpected character");
    }

    Value parse_literal(const char* word, Value v) {
        for (const char* p = word; *p; ++p) {
            if (take() != *p) fail("invalid literal");
        }
        return v;
    }

    Value parse_number() {
        const std::size_t begin = pos;
        if (peek() == '-') take();
        if (peek() == '0') {
            take();
        } else if (peek() >= '1' && peek() <= '9') {
            while (peek() >= '0' && peek() <= '9') take();
        } else {
            fail("invalid number");
        }
        bool real = false;
        if (peek() == '.') {
            real = true;
            take();
            if (!(peek() >= '0' && peek() <= '9')) fail("invalid fraction");
            while (peek() >= '0' && peek() <= '9') take();
        }
        if (peek() == 'e' || peek() == 'E') {
            real = true;
            take();
            if (peek() == '+' || peek() == '-') take();
            if (!(peek() >= '0' && peek() <= '9')) fail("invalid exponent");
            while (peek() >= '0' && peek() <= '9') take();
        }
        const std::string_view tok = text.substr(begin, pos - begin);
        if (!real) {
            std::int64_t v = 0;
            const auto r = std::from_chars(tok.data(), tok.data() + tok.size(), v);
            if (r.ec == std::errc{} && r.ptr == tok.data() + tok.size()) {
                return Value::make_int(v);
            }
            // falls through to double on int64 overflow
        }
        double d = 0.0;
        const auto r = std::from_chars(tok.data(), tok.data() + tok.size(), d);
        if (r.ec != std::errc{}) fail("invalid number");
        return Value::make_double(d);
    }

    std::string parse_string() {
        expect('"', "string");
        std::string out;
        for (;;) {
            if (pos >= text.size()) fail("unterminated string");
            const char c = take();
            if (c == '"') return out;
            if (c == '\\') {
                const char e = take();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        const std::uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            // surrogate pair
                            if (pos + 1 < text.size() && text[pos] == '\\' && text[pos + 1] == 'u') {
                                pos += 2;
                                const std::uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    encode_one(0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00), out);
                                } else {
                                    encode_one(0xFFFD, out);
                                    encode_one(lo, out);
                                }
                            } else {
                                encode_one(0xFFFD, out);  // lone high surrogate
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            encode_one(0xFFFD, out);      // lone low surrogate
                        } else {
                            encode_one(cp, out);
                        }
                        break;
                    }
                    default: fail("invalid escape");
                }
            } else {
                if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
                out.push_back(c);
            }
        }
    }

    static void encode_one(std::uint32_t cp, std::string& out) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::uint32_t parse_hex4() {
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = take();
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
            else fail("invalid \\u escape");
        }
        return v;
    }

    struct DepthGuard {
        Parser& p;
        explicit DepthGuard(Parser& p) : p(p) {
            if (++p.depth > kMaxDepth) p.fail("maximum nesting depth exceeded");
        }
        ~DepthGuard() { --p.depth; }
    };

    Value parse_array() {
        DepthGuard guard(*this);
        expect('[', "array");
        Value::Array items;
        skip_ws();
        if (peek() == ']') {
            take();
            return Value::make_array(std::move(items));
        }
        for (;;) {
            items.push_back(parse_value());
            skip_ws();
            const char c = take();
            if (c == ']') return Value::make_array(std::move(items));
            if (c != ',') fail("expected ',' or ']'");
        }
    }

    Value parse_object() {
        DepthGuard guard(*this);
        expect('{', "object");
        Value::Object members;
        skip_ws();
        if (peek() == '}') {
            take();
            return Value::make_object(std::move(members));
        }
        for (;;) {
            skip_ws();
            if (peek() != '"') fail("expected object key");
            std::string key = parse_string();
            skip_ws();
            expect(':', "':'");
            Value v = parse_value();
            // duplicate keys keep first position, last value (Python json.loads semantics)
            bool replaced = false;
            for (auto& [k, slot] : members) {
                if (k == key) {
                    slot = std::move(v);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) members.emplace_back(std::move(key), std::move(v));
            skip_ws();
            const char c = take();
            if (c == '}') return Value::make_object(std::move(members));
            if (c != ',') fail("expected ',' or '}'");
        }
    }
};

} // namespace

Value json_parse(std::string_view text) {
    Parser p{text};
    Value v = p.parse_value();
    p.skip_ws();
    if (p.pos != text.size()) {
        throw std::runtime_error("JSON parse error at byte " + std::to_string(p.pos) +
                                 ": trailing content");
    }
    return v;
}

bool json_parse(std::string_view text, Value& out, JsonError& err) {
    try {
        out = json_parse(text);
        return true;
    } catch (const std::runtime_error& e) {
        err.message = e.what();
        return false;
    }
}

} // namespace ember::text
