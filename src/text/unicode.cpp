#include "text/unicode.hpp"

#include <array>

namespace ember::text::uni {

namespace {

struct CategoryRange {
    std::uint32_t first;
    std::uint32_t last;
    std::uint8_t mask;
};

#include "text/unicode_tables.inc"

} // namespace

CodepointSpan codepoint_at(std::string_view text, std::size_t offset) noexcept {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char lead = byte(offset);
    if (lead < 0x80) {
        return CodepointSpan{lead, offset, 1};
    }
    const auto continuation = [&](std::size_t i) {
        return i < text.size() && (byte(i) & 0xC0) == 0x80;
    };
    const auto bad = [&]() { return CodepointSpan{0xFFFDu, offset, 1}; };
    if ((lead & 0xE0) == 0xC0) {
        if (!continuation(offset + 1)) return bad();
        const std::uint32_t cp = ((lead & 0x1Fu) << 6) | (byte(offset + 1) & 0x3Fu);
        if (cp < 0x80) return bad();  // overlong
        return CodepointSpan{cp, offset, 2};
    }
    if ((lead & 0xF0) == 0xE0) {
        if (!continuation(offset + 1) || !continuation(offset + 2)) return bad();
        const std::uint32_t cp =
            ((lead & 0x0Fu) << 12) | ((byte(offset + 1) & 0x3Fu) << 6) | (byte(offset + 2) & 0x3Fu);
        if (cp < 0x800) return bad();                        // overlong
        if (cp >= 0xD800 && cp <= 0xDFFF) return bad();      // surrogate
        return CodepointSpan{cp, offset, 3};
    }
    if ((lead & 0xF8) == 0xF0) {
        if (!continuation(offset + 1) || !continuation(offset + 2) || !continuation(offset + 3)) {
            return bad();
        }
        const std::uint32_t cp = ((lead & 0x07u) << 18) | ((byte(offset + 1) & 0x3Fu) << 12) |
                                 ((byte(offset + 2) & 0x3Fu) << 6) | (byte(offset + 3) & 0x3Fu);
        if (cp < 0x10000 || cp > 0x10FFFF) return bad();     // overlong / out of range
        return CodepointSpan{cp, offset, 4};
    }
    return bad();
}

std::vector<CodepointSpan> codepoints(std::string_view text) {
    std::vector<CodepointSpan> out;
    for (std::size_t i = 0; i < text.size();) {
        CodepointSpan span = codepoint_at(text, i);
        out.push_back(span);
        i += span.length;
    }
    return out;
}

void encode_utf8(std::uint32_t cp, std::string& out) {
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;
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

std::string encode_utf8(std::uint32_t cp) {
    std::string out;
    encode_utf8(cp, out);
    return out;
}

std::size_t utf8_len(char c) noexcept {
    const auto lead = static_cast<unsigned char>(c);
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) return 2;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return 4;
    return 1;
}

std::uint8_t category(std::uint32_t cp) noexcept {
    std::uint32_t lo = 0, hi = kCategoryRangeCount;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        const CategoryRange& r = kCategoryRanges[mid];
        if (cp < r.first) {
            hi = mid;
        } else if (cp > r.last) {
            lo = mid + 1;
        } else {
            return r.mask;
        }
    }
    return 0;
}

std::uint32_t fold_contraction_letter(std::uint32_t cp) noexcept {
    if (cp == 0x017F) return 's';  // long s folds onto s in Unicode simple case folding
    if (cp >= 'A' && cp <= 'Z') return cp + ('a' - 'A');
    return cp;
}

namespace {

struct ByteAlphabet {
    std::array<std::uint32_t, 256> cpt_of{};
    std::array<int, 0x2600> byte_of{};  // indexed by codepoint; byte cpts stay below 256+68
    std::array<std::string, 256> utf8_of{};

    ByteAlphabet() {
        byte_of.fill(-1);
        std::uint32_t next = 256;
        for (int byte = 0; byte < 256; ++byte) {
            const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                                 (byte >= 174 && byte <= 255);
            const std::uint32_t cp = visible ? static_cast<std::uint32_t>(byte) : next++;
            cpt_of[byte] = cp;
            byte_of[cp] = byte;
            utf8_of[byte] = encode_utf8(cp);
        }
    }
};

const ByteAlphabet& alphabet() {
    static const ByteAlphabet instance;
    return instance;
}

} // namespace

const std::string& byte_to_token_cpt(unsigned char byte) { return alphabet().utf8_of[byte]; }

std::uint32_t byte_to_cpt(unsigned char byte) noexcept { return alphabet().cpt_of[byte]; }

int cpt_to_byte(std::uint32_t cp) noexcept {
    if (cp >= alphabet().byte_of.size()) return -1;
    return alphabet().byte_of[cp];
}

} // namespace ember::text::uni
