// ember::text — Jinja-subset engine implementation. See jinja.hpp for the scope contract.
//
// Pipeline: tag splitting with whitespace control -> token lexer -> recursive-descent parser
// -> tree-walking interpreter with Jinja2 block scoping (for-loop bodies scope assignments,
// if bodies do not; namespace objects mutate through shared state).
#include "text/jinja.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

namespace ember::text {
namespace {

// =====================================================================================
// values
// =====================================================================================

// A string with a per-byte input-provenance mask; empty mask means entirely template-generated.
struct JStr {
    std::string text;
    std::vector<std::uint8_t> input;

    static JStr literal(std::string t) { return JStr{std::move(t), {}}; }
    static JStr user(std::string t) {
        JStr s{std::move(t), {}};
        s.input.assign(s.text.size(), 1);
        return s;
    }
    bool any_input() const {
        return !input.empty() &&
               std::any_of(input.begin(), input.end(), [](std::uint8_t b) { return b != 0; });
    }
};

JStr concat(const JStr& a, const JStr& b) {
    JStr out;
    out.text = a.text + b.text;
    if (a.any_input() || b.any_input()) {
        out.input.assign(a.text.size() + b.text.size(), 0);
        if (!a.input.empty()) std::copy(a.input.begin(), a.input.end(), out.input.begin());
        if (!b.input.empty()) {
            std::copy(b.input.begin(), b.input.end(),
                      out.input.begin() + static_cast<std::ptrdiff_t>(a.text.size()));
        }
    }
    return out;
}

JStr slice_bytes(const JStr& s, std::size_t begin, std::size_t end) {
    JStr out;
    out.text = s.text.substr(begin, end - begin);
    if (!s.input.empty()) {
        out.input.assign(s.input.begin() + static_cast<std::ptrdiff_t>(begin),
                         s.input.begin() + static_cast<std::ptrdiff_t>(end));
    }
    return out;
}

struct JValue;
struct MacroDef;
struct Scope;

struct NamespaceState {
    std::vector<std::pair<std::string, JValue>> members;
};

struct JValue {
    enum class T : std::uint8_t { Undefined, None, Bool, Int, Double, Str, Arr, Obj, Ns, Macro, Builtin };
    T type = T::Undefined;
    bool boolean = false;
    std::int64_t integer = 0;
    double real = 0.0;
    JStr str;
    std::vector<JValue> arr;
    std::vector<std::pair<std::string, JValue>> obj;
    std::shared_ptr<NamespaceState> ns;
    std::shared_ptr<MacroDef> mac;
    int builtin = 0;  // Builtin: 0=namespace, 1=raise_exception, 2=range

    static JValue undefined() { return JValue{}; }
    static JValue none() {
        JValue v;
        v.type = T::None;
        return v;
    }
    static JValue of_bool(bool b) {
        JValue v;
        v.type = T::Bool;
        v.boolean = b;
        return v;
    }
    static JValue of_int(std::int64_t i) {
        JValue v;
        v.type = T::Int;
        v.integer = i;
        return v;
    }
    static JValue of_double(double d) {
        JValue v;
        v.type = T::Double;
        v.real = d;
        return v;
    }
    static JValue of_str(JStr s) {
        JValue v;
        v.type = T::Str;
        v.str = std::move(s);
        return v;
    }
    static JValue of_arr(std::vector<JValue> a = {}) {
        JValue v;
        v.type = T::Arr;
        v.arr = std::move(a);
        return v;
    }
    static JValue of_obj(std::vector<std::pair<std::string, JValue>> o = {}) {
        JValue v;
        v.type = T::Obj;
        v.obj = std::move(o);
        return v;
    }

    bool truthy() const {
        switch (type) {
            case T::Undefined:
            case T::None: return false;
            case T::Bool: return boolean;
            case T::Int: return integer != 0;
            case T::Double: return real != 0.0;
            case T::Str: return !str.text.empty();
            case T::Arr: return !arr.empty();
            case T::Obj: return !obj.empty();
            case T::Ns:
            case T::Macro:
            case T::Builtin: return true;
        }
        return false;
    }

    double as_number() const {
        if (type == T::Int) return static_cast<double>(integer);
        if (type == T::Double) return real;
        if (type == T::Bool) return boolean ? 1.0 : 0.0;
        return 0.0;
    }
    bool numeric() const { return type == T::Int || type == T::Double || type == T::Bool; }
};

const JValue* obj_find(const JValue& v, std::string_view key) {
    if (v.type != JValue::T::Obj) return nullptr;
    for (const auto& [k, val] : v.obj) {
        if (k == key) return &val;
    }
    return nullptr;
}
bool values_equal(const JValue& a, const JValue& b) {
    if (a.numeric() && b.numeric()) {
        if (a.type == JValue::T::Int && b.type == JValue::T::Int) return a.integer == b.integer;
        return a.as_number() == b.as_number();
    }
    if (a.type != b.type) return false;
    switch (a.type) {
        case JValue::T::Undefined:
        case JValue::T::None: return true;
        case JValue::T::Bool: return a.boolean == b.boolean;
        case JValue::T::Int: return a.integer == b.integer;
        case JValue::T::Double: return a.real == b.real;
        case JValue::T::Str: return a.str.text == b.str.text;
        case JValue::T::Arr: {
            if (a.arr.size() != b.arr.size()) return false;
            for (std::size_t i = 0; i < a.arr.size(); ++i) {
                if (!values_equal(a.arr[i], b.arr[i])) return false;
            }
            return true;
        }
        case JValue::T::Obj: {
            if (a.obj.size() != b.obj.size()) return false;
            for (std::size_t i = 0; i < a.obj.size(); ++i) {
                if (a.obj[i].first != b.obj[i].first ||
                    !values_equal(a.obj[i].second, b.obj[i].second)) {
                    return false;
                }
            }
            return true;
        }
        case JValue::T::Ns: return a.ns == b.ns;
        case JValue::T::Macro: return a.mac == b.mac;
        case JValue::T::Builtin: return a.builtin == b.builtin;
    }
    return false;
}

JStr value_repr(const JValue& v);

// Python str() conversion, for output expressions and `~`
JStr value_to_str(const JValue& v) {
    switch (v.type) {
        case JValue::T::Undefined: return JStr::literal("");
        case JValue::T::None: return JStr::literal("None");
        case JValue::T::Bool: return JStr::literal(v.boolean ? "True" : "False");
        case JValue::T::Int: return JStr::literal(std::to_string(v.integer));
        case JValue::T::Double: return JStr::literal(python_float_repr(v.real));
        case JValue::T::Str: return v.str;
        case JValue::T::Arr:
        case JValue::T::Obj: return value_repr(v);
        case JValue::T::Ns: return JStr::literal("<namespace>");
        case JValue::T::Macro: return JStr::literal("<macro>");
        case JValue::T::Builtin: return JStr::literal("<builtin>");
    }
    return JStr::literal("");
}

JStr value_repr(const JValue& v) {
    if (v.type == JValue::T::Str) {
        if (v.str.text.find('\'') == std::string::npos) {
            return concat(JStr::literal("'"), concat(v.str, JStr::literal("'")));
        }
        // Python prefers double quotes when the text holds a single quote
        JStr out = JStr::literal("\"");
        for (char c : v.str.text) {
            if (c == '"' || c == '\\') out = concat(out, JStr::literal("\\"));
            out = concat(out, JStr::literal(std::string(1, c)));
        }
        return concat(out, JStr::literal("\""));
    }
    if (v.type == JValue::T::Arr) {
        JStr out = JStr::literal("[");
        for (std::size_t i = 0; i < v.arr.size(); ++i) {
            if (i) out = concat(out, JStr::literal(", "));
            out = concat(out, value_repr(v.arr[i]));
        }
        return concat(out, JStr::literal("]"));
    }
    if (v.type == JValue::T::Obj) {
        JStr out = JStr::literal("{");
        bool first = true;
        for (const auto& [k, val] : v.obj) {
            if (!first) out = concat(out, JStr::literal(", "));
            first = false;
            out = concat(out, value_repr(JValue::of_str(JStr::literal(k))));
            out = concat(out, JStr::literal(": "));
            out = concat(out, value_repr(val));
        }
        return concat(out, JStr::literal("}"));
    }
    return value_to_str(v);
}

// =====================================================================================
// stage 1: split the source into text/expr/stmt pieces with whitespace control
// =====================================================================================

struct Piece {
    enum class K : std::uint8_t { Text, Expr, Stmt } kind;
    std::string content;
    std::size_t pos = 0;
    bool trim_left = false;
    bool trim_right = false;
    bool drop = false;  // comments
};

std::vector<Piece> split_pieces(std::string_view src) {
    std::vector<Piece> pieces;
    const auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    std::size_t pos = 0;
    while (pos < src.size()) {
        std::size_t open = std::string_view::npos;
        char open_kind = 0;
        for (std::size_t i = pos; i + 1 < src.size(); ++i) {
            if (src[i] == '{' && (src[i + 1] == '{' || src[i + 1] == '%' || src[i + 1] == '#')) {
                open = i;
                open_kind = src[i + 1];
                break;
            }
        }
        if (open == std::string_view::npos) {
            pieces.push_back({Piece::K::Text, std::string(src.substr(pos)), pos, false, false, false});
            pos = src.size();
            break;
        }
        // text before the tag (possibly empty; kept so trimming has an adjacent piece)
        pieces.push_back(
            {Piece::K::Text, std::string(src.substr(pos, open - pos)), pos, false, false, false});
        std::size_t p = open + 2;
        bool trim_left = false;
        if (p < src.size() && src[p] == '-') {
            trim_left = true;
            ++p;
        } else if (p < src.size() && src[p] == '+') {
            ++p;  // explicit no-trim marker; accepted and ignored
        }
        const char close_a = open_kind == '{' ? '}' : open_kind == '%' ? '%' : '#';
        const std::size_t content_begin = p;
        std::size_t close = std::string_view::npos;
        bool trim_right = false;
        char quote = 0;
        for (std::size_t i = p; i < src.size(); ++i) {
            const char c = src[i];
            if (quote) {
                if (c == '\\') {
                    ++i;
                    continue;
                }
                if (c == quote) quote = 0;
                continue;
            }
            if (c == '"' || c == '\'') {
                quote = c;
                continue;
            }
            if (c == '-' && i + 2 < src.size() && src[i + 1] == close_a && src[i + 2] == '}') {
                close = i;
                trim_right = true;
                break;
            }
            if (c == close_a && i + 1 < src.size() && src[i + 1] == '}') {
                close = i;
                break;
            }
        }
        if (close == std::string_view::npos) {
            throw TemplateError("unterminated tag opening at byte " + std::to_string(open));
        }
        const std::size_t after = close + (trim_right ? 3 : 2);
        Piece piece;
        piece.kind = open_kind == '{' ? Piece::K::Expr : Piece::K::Stmt;
        piece.content = std::string(src.substr(content_begin, close - content_begin));
        piece.pos = open;
        piece.trim_left = trim_left;
        piece.trim_right = trim_right;
        piece.drop = open_kind == '#';
        pieces.push_back(piece);
        pos = after;
    }

    // whitespace control: trim within the immediately adjacent text pieces
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].kind == Piece::K::Text) continue;
        if (pieces[i].trim_left && i > 0 && pieces[i - 1].kind == Piece::K::Text) {
            std::string& t = pieces[i - 1].content;
            while (!t.empty() && is_ws(t.back())) t.pop_back();
        }
        if (pieces[i].trim_right && i + 1 < pieces.size() &&
            pieces[i + 1].kind == Piece::K::Text) {
            std::string& t = pieces[i + 1].content;
            std::size_t k = 0;
            while (k < t.size() && is_ws(t[k])) ++k;
            t.erase(0, k);
        }
    }

    std::vector<Piece> out;
    for (auto& p : pieces) {
        if (p.drop) continue;
        if (p.kind == Piece::K::Text && p.content.empty()) continue;
        out.push_back(std::move(p));
    }
    return out;
}

// =====================================================================================
// stage 2: token lexer for the code inside one tag
// =====================================================================================

enum class TT : std::uint8_t { End, Name, Int, Float, Str, Op };

struct Token {
    TT type = TT::End;
    std::string text;
    std::int64_t integer = 0;
    double real = 0.0;
};

class Lexer {
public:
    explicit Lexer(std::string_view code) : code_(code) { next(); }

    const Token& peek() const { return cur_; }
    Token take() {
        Token t = cur_;
        next();
        return t;
    }
    bool at_op(const char* op) const { return cur_.type == TT::Op && cur_.text == op; }
    bool at_name(const char* name) const { return cur_.type == TT::Name && cur_.text == name; }
    void expect_op(const char* op) {
        if (!at_op(op)) {
            throw TemplateError(std::string("template parse error: expected '") + op + "' got '" +
                                cur_.text + "'");
        }
        take();
    }

private:
    std::string_view code_;
    std::size_t pos_ = 0;
    Token cur_;

    void skip_ws() {
        while (pos_ < code_.size() &&
               (code_[pos_] == ' ' || code_[pos_] == '\t' || code_[pos_] == '\n' ||
                code_[pos_] == '\r')) {
            ++pos_;
        }
    }

    void next() {
        skip_ws();
        cur_ = Token{};
        if (pos_ >= code_.size()) {
            cur_.type = TT::End;
            return;
        }
        const char c = code_[pos_];
        if (c == '"' || c == '\'') {
            cur_.type = TT::Str;
            const char quote = c;
            ++pos_;
            std::string out;
            while (pos_ < code_.size()) {
                const char ch = code_[pos_++];
                if (ch == quote) break;
                if (ch == '\\' && pos_ < code_.size()) {
                    const char e = code_[pos_++];
                    switch (e) {
                        case 'n': out.push_back('\n'); break;
                        case 't': out.push_back('\t'); break;
                        case 'r': out.push_back('\r'); break;
                        case '0': out.push_back('\0'); break;
                        case '\\': out.push_back('\\'); break;
                        case '\'': out.push_back('\''); break;
                        case '"': out.push_back('"'); break;
                        default:
                            out.push_back('\\');
                            out.push_back(e);
                            break;
                    }
                } else {
                    out.push_back(ch);
                }
            }
            cur_.text = std::move(out);
            return;
        }
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
            cur_.type = TT::Name;
            std::size_t start = pos_;
            while (pos_ < code_.size() &&
                   ((code_[pos_] >= 'a' && code_[pos_] <= 'z') ||
                    (code_[pos_] >= 'A' && code_[pos_] <= 'Z') ||
                    (code_[pos_] >= '0' && code_[pos_] <= '9') || code_[pos_] == '_')) {
                ++pos_;
            }
            cur_.text = std::string(code_.substr(start, pos_ - start));
            return;
        }
        if ((c >= '0' && c <= '9') || (c == '.' && pos_ + 1 < code_.size() &&
                                       code_[pos_ + 1] >= '0' && code_[pos_ + 1] <= '9')) {
            std::size_t start = pos_;
            bool real = false;
            while (pos_ < code_.size() && code_[pos_] >= '0' && code_[pos_] <= '9') ++pos_;
            if (pos_ < code_.size() && code_[pos_] == '.') {
                real = true;
                ++pos_;
                while (pos_ < code_.size() && code_[pos_] >= '0' && code_[pos_] <= '9') ++pos_;
            }
            if (pos_ < code_.size() && (code_[pos_] == 'e' || code_[pos_] == 'E')) {
                std::size_t save = pos_;
                ++pos_;
                if (pos_ < code_.size() && (code_[pos_] == '+' || code_[pos_] == '-')) ++pos_;
                if (pos_ < code_.size() && code_[pos_] >= '0' && code_[pos_] <= '9') {
                    real = true;
                    while (pos_ < code_.size() && code_[pos_] >= '0' && code_[pos_] <= '9') ++pos_;
                } else {
                    pos_ = save;
                }
            }
            const std::string text(code_.substr(start, pos_ - start));
            if (real) {
                cur_.type = TT::Float;
                cur_.real = std::strtod(text.c_str(), nullptr);
            } else {
                cur_.type = TT::Int;
                cur_.integer = std::strtoll(text.c_str(), nullptr, 10);
            }
            cur_.text = text;
            return;
        }
        // operators, longest first
        static const char* ops[] = {
            "**", "//", "==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "~",
            "<",  ">",  "=", "(", ")", "[", "]", "{", "}", ",", ":", ".", "|",
        };
        for (const char* op : ops) {
            const std::size_t len = std::strlen(op);
            if (pos_ + len <= code_.size() && code_.substr(pos_, len) == op) {
                cur_.type = TT::Op;
                cur_.text = op;
                pos_ += len;
                return;
            }
        }
        throw TemplateError(std::string("template parse error: unexpected character '") + c + "'");
    }
};

// =====================================================================================
// stage 3: parser
// =====================================================================================

struct Expr {
    enum class K : std::uint8_t {
        Literal,   // literal value in `lit`
        Name,
        GetAttr,
        GetItem,
        Call,
        Filter,    // value | name(args)
        Test,      // value is [not] name(args)
        Unary,     // not / - / +
        Binary,    // arithmetic, comparison, boolean, membership, concat
        Cond,      // a if c else b
        ListLit,
        TupleLit,
        DictLit,
    } kind = K::Literal;

    JValue lit;
    std::string name;                       // Name, GetAttr attr, Filter/Test name
    std::vector<std::unique_ptr<Expr>> args;
    std::vector<std::pair<std::string, std::unique_ptr<Expr>>> kwargs;
    std::unique_ptr<Expr> a, b, c;          // operands (c: Cond else-branch)
    std::string op;                         // Binary/Unary operator
    bool negated = false;                   // Test: is not
    std::vector<std::pair<std::unique_ptr<Expr>, std::unique_ptr<Expr>>> dict_items;

    Expr() = default;
};

struct Stmt {
    enum class K : std::uint8_t {
        Text,
        Output,      // {{ expr }}
        If,
        For,
        Set,         // set target = expr
        SetBlock,    // set target %} ... {% endset
        MacroDef,
        Generation,  // pass-through wrapper
    } kind = K::Text;

    std::string text;                       // Text content / names
    std::unique_ptr<Expr> expr;
    std::vector<std::unique_ptr<Stmt>> body;
    std::vector<std::unique_ptr<Stmt>> else_body;
    // If: chain of (cond, body); bodies[0] is the first branch in `cond_chain`
    std::vector<std::pair<std::unique_ptr<Expr>, std::vector<std::unique_ptr<Stmt>>>> branches;
    // For: target names, iterable expr
    std::vector<std::string> targets;
    // Set: attribute target path when dotted (namespace.attr)
    std::string target;
    bool target_is_attr = false;
    std::string target_attr;
    // MacroDef: parameter names and defaults
    std::vector<std::pair<std::string, std::unique_ptr<Expr>>> params;
};

// ----- expression parsing (precedence climbing) -----

std::unique_ptr<Expr> parse_expression(Lexer& lx);

std::unique_ptr<Expr> parse_primary(Lexer& lx) {
    const Token& t = lx.peek();
    if (t.type == TT::Int) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Literal;
        e->lit = JValue::of_int(lx.take().integer);
        return e;
    }
    if (t.type == TT::Float) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Literal;
        e->lit = JValue::of_double(lx.take().real);
        return e;
    }
    if (t.type == TT::Str) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Literal;
        e->lit = JValue::of_str(JStr::literal(lx.take().text));
        return e;
    }
    if (t.type == TT::Name) {
        if (t.text == "true" || t.text == "True") {
            lx.take();
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::Literal;
            e->lit = JValue::of_bool(true);
            return e;
        }
        if (t.text == "false" || t.text == "False") {
            lx.take();
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::Literal;
            e->lit = JValue::of_bool(false);
            return e;
        }
        if (t.text == "none" || t.text == "None" || t.text == "null") {
            lx.take();
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::Literal;
            e->lit = JValue::none();
            return e;
        }
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Name;
        e->name = lx.take().text;
        return e;
    }
    if (lx.at_op("(")) {
        lx.take();
        // parenthesized expression or tuple
        if (lx.at_op(")")) {
            lx.take();
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::TupleLit;
            return e;
        }
        auto first = parse_expression(lx);
        if (lx.at_op(",")) {
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::TupleLit;
            e->args.push_back(std::move(first));
            while (lx.at_op(",")) {
                lx.take();
                if (lx.at_op(")")) break;
                e->args.push_back(parse_expression(lx));
            }
            lx.expect_op(")");
            return e;
        }
        lx.expect_op(")");
        return first;
    }
    if (lx.at_op("[")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::ListLit;
        while (!lx.at_op("]")) {
            e->args.push_back(parse_expression(lx));
            if (!lx.at_op(",")) break;
            lx.take();
        }
        lx.expect_op("]");
        return e;
    }
    if (lx.at_op("{")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::DictLit;
        while (!lx.at_op("}")) {
            auto key = parse_expression(lx);
            lx.expect_op(":");
            auto val = parse_expression(lx);
            e->dict_items.emplace_back(std::move(key), std::move(val));
            if (!lx.at_op(",")) break;
            lx.take();
        }
        lx.expect_op("}");
        return e;
    }
    throw TemplateError("template parse error: unexpected token '" + t.text + "'");
}

// postfix: attribute, subscript, call, filter — binds tightest
std::unique_ptr<Expr> parse_postfix(Lexer& lx) {
    auto e = parse_primary(lx);
    for (;;) {
        if (lx.at_op(".")) {
            lx.take();
            if (lx.peek().type != TT::Name) {
                throw TemplateError("template parse error: expected attribute name");
            }
            auto n = std::make_unique<Expr>();
            n->kind = Expr::K::GetAttr;
            n->a = std::move(e);
            n->name = lx.take().text;
            e = std::move(n);
            continue;
        }
        if (lx.at_op("[")) {
            lx.take();
            auto idx = parse_expression(lx);
            lx.expect_op("]");
            auto n = std::make_unique<Expr>();
            n->kind = Expr::K::GetItem;
            n->a = std::move(e);
            n->b = std::move(idx);
            e = std::move(n);
            continue;
        }
        if (lx.at_op("(")) {
            lx.take();
            auto n = std::make_unique<Expr>();
            n->kind = Expr::K::Call;
            n->a = std::move(e);
            while (!lx.at_op(")")) {
                // keyword arguments: a bare Name immediately followed by '='. Probe with a
                // saved lexer copy so positional expressions parse with full postfix syntax.
                Lexer probe = lx;
                if (probe.peek().type == TT::Name) {
                    const std::string cand = probe.take().text;
                    if (probe.at_op("=")) {
                        lx = probe;  // consume name and '='
                        lx.take();
                        n->kwargs.emplace_back(cand, parse_expression(lx));
                        if (!lx.at_op(",")) break;
                        lx.take();
                        continue;
                    }
                }
                n->args.push_back(parse_expression(lx));
                if (!lx.at_op(",")) break;
                lx.take();
            }
            lx.expect_op(")");
            e = std::move(n);
            continue;
        }
        if (lx.at_op("|")) {
            lx.take();
            if (lx.peek().type != TT::Name) {
                throw TemplateError("template parse error: expected filter name");
            }
            auto n = std::make_unique<Expr>();
            n->kind = Expr::K::Filter;
            n->a = std::move(e);
            n->name = lx.take().text;
            if (lx.at_op("(")) {
                lx.take();
                while (!lx.at_op(")")) {
                    Lexer probe = lx;
                    if (probe.peek().type == TT::Name) {
                        const std::string cand = probe.take().text;
                        if (probe.at_op("=")) {
                            lx = probe;
                            lx.take();
                            n->kwargs.emplace_back(cand, parse_expression(lx));
                            if (!lx.at_op(",")) break;
                            lx.take();
                            continue;
                        }
                    }
                    n->args.push_back(parse_expression(lx));
                    if (!lx.at_op(",")) break;
                    lx.take();
                }
                lx.expect_op(")");
            }
            e = std::move(n);
            continue;
        }
        break;
    }
    return e;
}

std::unique_ptr<Expr> parse_pow(Lexer& lx) {
    auto base = parse_postfix(lx);
    if (lx.at_op("**")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Binary;
        e->op = "**";
        e->a = std::move(base);
        e->b = parse_pow(lx);  // right associative
        return e;
    }
    return base;
}

std::unique_ptr<Expr> parse_unary(Lexer& lx) {
    if (lx.at_op("-") || lx.at_op("+")) {
        const std::string op = lx.take().text;
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Unary;
        e->op = op;
        e->a = parse_unary(lx);
        return e;
    }
    return parse_pow(lx);
}

std::unique_ptr<Expr> parse_mul(Lexer& lx) {
    auto left = parse_unary(lx);
    while (lx.at_op("*") || lx.at_op("/") || lx.at_op("//") || lx.at_op("%")) {
        const std::string op = lx.take().text;
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Binary;
        e->op = op;
        e->a = std::move(left);
        e->b = parse_unary(lx);
        left = std::move(e);
    }
    return left;
}

std::unique_ptr<Expr> parse_add(Lexer& lx) {
    auto left = parse_mul(lx);
    while (lx.at_op("+") || lx.at_op("-")) {
        const std::string op = lx.take().text;
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Binary;
        e->op = op;
        e->a = std::move(left);
        e->b = parse_mul(lx);
        left = std::move(e);
    }
    return left;
}

// `~` string concat: binds looser than arithmetic in Jinja2
std::unique_ptr<Expr> parse_concat(Lexer& lx) {
    auto left = parse_add(lx);
    while (lx.at_op("~")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Binary;
        e->op = "~";
        e->a = std::move(left);
        e->b = parse_add(lx);
        left = std::move(e);
    }
    return left;
}

// comparisons, membership and tests: == != < <= > >=, in, not in, is [not] test
std::unique_ptr<Expr> parse_compare(Lexer& lx) {
    auto left = parse_concat(lx);
    for (;;) {
        if (lx.at_op("==") || lx.at_op("!=") || lx.at_op("<") || lx.at_op("<=") || lx.at_op(">") ||
            lx.at_op(">=")) {
            const std::string op = lx.take().text;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::Binary;
            e->op = op;
            e->a = std::move(left);
            e->b = parse_concat(lx);
            left = std::move(e);
            continue;
        }
        if (lx.at_name("in")) {
            lx.take();
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::Binary;
            e->op = "in";
            e->a = std::move(left);
            e->b = parse_concat(lx);
            left = std::move(e);
            continue;
        }
        if (lx.at_name("not")) {
            // not in — lookahead
            lx.take();
            if (lx.at_name("in")) {
                lx.take();
                auto e = std::make_unique<Expr>();
                e->kind = Expr::K::Binary;
                e->op = "not in";
                e->a = std::move(left);
                e->b = parse_concat(lx);
                left = std::move(e);
                continue;
            }
            throw TemplateError("template parse error: expected 'in' after 'not'");
        }
        if (lx.at_name("is")) {
            lx.take();
            bool negated = false;
            if (lx.at_name("not")) {
                lx.take();
                negated = true;
            }
            if (lx.peek().type != TT::Name) {
                throw TemplateError("template parse error: expected test name after 'is'");
            }
            auto e = std::make_unique<Expr>();
            e->kind = Expr::K::Test;
            e->a = std::move(left);
            e->name = lx.take().text;
            e->negated = negated;
            if (lx.at_op("(")) {
                lx.take();
                while (!lx.at_op(")")) {
                    e->args.push_back(parse_expression(lx));
                    if (!lx.at_op(",")) break;
                    lx.take();
                }
                lx.expect_op(")");
            } else if ((lx.peek().type == TT::Str || lx.peek().type == TT::Int ||
                        lx.peek().type == TT::Float) &&
                       (e->name == "eq" || e->name == "equalto" || e->name == "in")) {
                // tests that take one bare argument without parentheses
                e->args.push_back(parse_expression(lx));
            }
            left = std::move(e);
            continue;
        }
        break;
    }
    return left;
}

std::unique_ptr<Expr> parse_not(Lexer& lx) {
    if (lx.at_name("not")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Unary;
        e->op = "not";
        e->a = parse_not(lx);
        return e;
    }
    return parse_compare(lx);
}

std::unique_ptr<Expr> parse_and(Lexer& lx) {
    auto left = parse_not(lx);
    while (lx.at_name("and")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Binary;
        e->op = "and";
        e->a = std::move(left);
        e->b = parse_not(lx);
        left = std::move(e);
    }
    return left;
}

std::unique_ptr<Expr> parse_or(Lexer& lx) {
    auto left = parse_and(lx);
    while (lx.at_name("or")) {
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Binary;
        e->op = "or";
        e->a = std::move(left);
        e->b = parse_and(lx);
        left = std::move(e);
    }
    return left;
}

std::unique_ptr<Expr> parse_expression(Lexer& lx) {
    auto first = parse_or(lx);
    if (lx.at_name("if")) {
        lx.take();
        auto cond = parse_or(lx);
        if (!lx.at_name("else")) {
            throw TemplateError("template parse error: inline 'if' requires 'else'");
        }
        lx.take();
        auto e = std::make_unique<Expr>();
        e->kind = Expr::K::Cond;
        e->a = std::move(first);
        e->b = std::move(cond);
        e->c = parse_expression(lx);
        return e;
    }
    return first;
}

// =====================================================================================
// statement parsing over the piece list
// =====================================================================================

struct ParsedTemplate {
    std::vector<std::unique_ptr<Stmt>> body;
};

class TemplateParser {
public:
    explicit TemplateParser(std::vector<Piece> pieces) : pieces_(std::move(pieces)) {}

    ParsedTemplate parse() {
        ParsedTemplate out;
        std::size_t pos = 0;
        out.body = parse_block(pos, {});
        if (pos != pieces_.size()) {
            throw TemplateError("template parse error: unexpected trailing tag");
        }
        return out;
    }

private:
    std::vector<Piece> pieces_;

    static Lexer lex_piece(const Piece& p) { return Lexer(p.content); }

    // Parse statements until one of end_names is encountered (consumed by caller inspection).
    // Returns the nodes; pos points at the ender piece.
    std::vector<std::unique_ptr<Stmt>> parse_block(std::size_t& pos,
                                                   std::initializer_list<const char*> end_names) {
        std::vector<std::unique_ptr<Stmt>> out;
        while (pos < pieces_.size()) {
            Piece& p = pieces_[pos];
            if (p.kind == Piece::K::Text) {
                auto s = std::make_unique<Stmt>();
                s->kind = Stmt::K::Text;
                s->text = p.content;
                out.push_back(std::move(s));
                ++pos;
                continue;
            }
            if (p.kind == Piece::K::Expr) {
                Lexer lx = lex_piece(p);
                auto s = std::make_unique<Stmt>();
                s->kind = Stmt::K::Output;
                s->expr = parse_expression(lx);
                out.push_back(std::move(s));
                ++pos;
                continue;
            }
            // statement tag — check enders first
            Lexer probe = lex_piece(p);
            const std::string head = probe.peek().type == TT::Name ? probe.peek().text : "";
            bool is_end = false;
            for (const char* e : end_names) {
                if (head == e) {
                    is_end = true;
                    break;
                }
            }
            if (is_end) return out;

            if (head == "if") {
                out.push_back(parse_if(pos));
            } else if (head == "for") {
                out.push_back(parse_for(pos));
            } else if (head == "set") {
                out.push_back(parse_set(pos));
            } else if (head == "macro") {
                out.push_back(parse_macro(pos));
            } else if (head == "generation") {
                out.push_back(parse_generation(pos));
            } else if (head == "do") {
                // {% do expr %} evaluates for side effects; parse and discard result
                ++pos;
                auto s = std::make_unique<Stmt>();
                s->kind = Stmt::K::Output;
                Lexer lx = lex_piece(pieces_[pos - 1]);
                lx.take();  // 'do'
                s->expr = parse_expression(lx);
                // mark as do — reuse Output but suppress emission via a wrapper trick:
                // simplest exact behavior: evaluate and discard. Represented as Output with
                // text marker; interpreter checks `text`.
                s->text = "\x01do";
                out.push_back(std::move(s));
            } else if (head == "filter") {
                throw TemplateError("template parse error: {% filter %} is not supported");
            } else {
                throw TemplateError("template parse error: unsupported statement '" + head + "'");
            }
        }
        return out;
    }

    std::unique_ptr<Stmt> parse_if(std::size_t& pos) {
        auto s = std::make_unique<Stmt>();
        s->kind = Stmt::K::If;
        // {% if cond %}
        {
            Lexer lx = lex_piece(pieces_[pos]);
            lx.take();  // if
            auto cond = parse_expression(lx);
            ++pos;
            auto body = parse_block(pos, {"elif", "else", "endif"});
            s->branches.emplace_back(std::move(cond), std::move(body));
        }
        // zero or more elif
        while (pos < pieces_.size()) {
            Lexer probe = lex_piece(pieces_[pos]);
            const std::string head = probe.peek().type == TT::Name ? probe.peek().text : "";
            if (head == "elif") {
                Lexer lx = lex_piece(pieces_[pos]);
                lx.take();
                auto cond = parse_expression(lx);
                ++pos;
                auto body = parse_block(pos, {"elif", "else", "endif"});
                s->branches.emplace_back(std::move(cond), std::move(body));
                continue;
            }
            if (head == "else") {
                ++pos;
                s->else_body = parse_block(pos, {"endif"});
                break;
            }
            break;
        }
        expect_ender(pos, "endif");
        ++pos;
        return s;
    }

    std::unique_ptr<Stmt> parse_for(std::size_t& pos) {
        auto s = std::make_unique<Stmt>();
        s->kind = Stmt::K::For;
        Lexer lx = lex_piece(pieces_[pos]);
        lx.take();  // for
        // targets: comma-separated names, optionally parenthesized
        bool paren = lx.at_op("(");
        if (paren) lx.take();
        for (;;) {
            if (lx.peek().type != TT::Name) {
                throw TemplateError("template parse error: expected loop variable");
            }
            s->targets.push_back(lx.take().text);
            if (!lx.at_op(",")) break;
            lx.take();
        }
        if (paren) lx.expect_op(")");
        if (!lx.at_name("in")) {
            throw TemplateError("template parse error: expected 'in' in for statement");
        }
        lx.take();
        s->expr = parse_expression(lx);
        ++pos;
        s->body = parse_block(pos, {"else", "endfor"});
        if (pos < pieces_.size()) {
            Lexer probe = lex_piece(pieces_[pos]);
            if (probe.peek().type == TT::Name && probe.peek().text == "else") {
                ++pos;
                s->else_body = parse_block(pos, {"endfor"});
            }
        }
        expect_ender(pos, "endfor");
        ++pos;
        return s;
    }

    std::unique_ptr<Stmt> parse_set(std::size_t& pos) {
        auto s = std::make_unique<Stmt>();
        Lexer lx = lex_piece(pieces_[pos]);
        lx.take();  // set
        if (lx.peek().type != TT::Name) {
            throw TemplateError("template parse error: expected variable name after set");
        }
        s->target = lx.take().text;
        // dotted assignment target: namespace.attr
        if (lx.at_op(".")) {
            lx.take();
            if (lx.peek().type != TT::Name) {
                throw TemplateError("template parse error: expected attribute name in set");
            }
            s->target_is_attr = true;
            s->target_attr = lx.take().text;
        }
        if (lx.at_op("=")) {
            lx.take();
            s->kind = Stmt::K::Set;
            s->expr = parse_expression(lx);
            ++pos;
            return s;
        }
        // block form: {% set x %} ... {% endset %}
        s->kind = Stmt::K::SetBlock;
        ++pos;
        s->body = parse_block(pos, {"endset"});
        expect_ender(pos, "endset");
        ++pos;
        return s;
    }

    std::unique_ptr<Stmt> parse_macro(std::size_t& pos) {
        auto s = std::make_unique<Stmt>();
        s->kind = Stmt::K::MacroDef;
        Lexer lx = lex_piece(pieces_[pos]);
        lx.take();  // macro
        if (lx.peek().type != TT::Name) {
            throw TemplateError("template parse error: expected macro name");
        }
        s->target = lx.take().text;
        lx.expect_op("(");
        while (!lx.at_op(")")) {
            if (lx.peek().type != TT::Name) {
                throw TemplateError("template parse error: expected macro parameter");
            }
            std::string pname = lx.take().text;
            std::unique_ptr<Expr> def;
            if (lx.at_op("=")) {
                lx.take();
                def = parse_expression(lx);
            }
            s->params.emplace_back(std::move(pname), std::move(def));
            if (!lx.at_op(",")) break;
            lx.take();
        }
        lx.expect_op(")");
        ++pos;
        s->body = parse_block(pos, {"endmacro"});
        expect_ender(pos, "endmacro");
        ++pos;
        return s;
    }

    std::unique_ptr<Stmt> parse_generation(std::size_t& pos) {
        auto s = std::make_unique<Stmt>();
        s->kind = Stmt::K::Generation;
        ++pos;  // the generation tag itself carries no expression
        s->body = parse_block(pos, {"endgeneration"});
        expect_ender(pos, "endgeneration");
        ++pos;
        return s;
    }

    void expect_ender(std::size_t pos, const char* name) {
        if (pos >= pieces_.size()) {
            throw TemplateError(std::string("template parse error: missing ") + name);
        }
        Lexer probe = lex_piece(pieces_[pos]);
        if (probe.peek().type != TT::Name || probe.peek().text != name) {
            throw TemplateError(std::string("template parse error: expected ") + name);
        }
    }
};

// =====================================================================================
// stage 4: interpreter
// =====================================================================================

// Output accumulator with per-byte input provenance.
struct OutBuf {
    std::string text;
    std::vector<std::uint8_t> mask;

    void write(const JStr& s) {
        const std::size_t base = text.size();
        text += s.text;
        mask.resize(text.size(), 0);
        if (!s.input.empty()) {
            for (std::size_t i = 0; i < s.text.size() && i < s.input.size(); ++i) {
                if (s.input[i]) mask[base + i] = 1;
            }
        }
    }
};

struct Scope {
    std::shared_ptr<Scope> parent;
    std::vector<std::pair<std::string, JValue>> vars;

    const JValue* lookup(std::string_view name) const {
        for (const Scope* s = this; s; s = s->parent.get()) {
            for (const auto& [k, v] : s->vars) {
                if (k == name) return &v;
            }
        }
        return nullptr;
    }
    void set(std::string name, JValue v) {
        for (auto& [k, slot] : vars) {
            if (k == name) {
                slot = std::move(v);
                return;
            }
        }
        vars.emplace_back(std::move(name), std::move(v));
    }
};

// Macros borrow the template's immutable AST: parameter defaults and the body are non-owning
// pointers into nodes that outlive every render of the template.
struct MacroDef {
    std::vector<std::pair<std::string, const Expr*>> params;
    const std::vector<std::unique_ptr<Stmt>>* body = nullptr;
    std::shared_ptr<Scope> closure;
};

struct Eval {
    OutBuf out;
    int depth = 0;  // recursion guard for macro calls / render nesting

    JValue eval_expr(const Expr& e, const std::shared_ptr<Scope>& scope);
    void exec_block(const std::vector<std::unique_ptr<Stmt>>& body, const std::shared_ptr<Scope>& scope,
                    OutBuf& out);
    JValue call_value(const JValue& fn, std::vector<JValue> args,
                      std::vector<std::pair<std::string, JValue>> kwargs, const std::shared_ptr<Scope>& scope);
};

[[noreturn]] void eval_error(const std::string& msg) { throw TemplateError("template error: " + msg); }

// ----- conversion of JSON-ish values into the engine with recursive input marking -----

JValue from_json(const Value& v, bool input) {
    switch (v.type) {
        case Value::Type::None: return JValue::none();
        case Value::Type::Bool: return JValue::of_bool(v.boolean);
        case Value::Type::Int: return JValue::of_int(v.integer);
        case Value::Type::Double: return JValue::of_double(v.real);
        case Value::Type::String:
            return JValue::of_str(input ? JStr::user(v.str) : JStr::literal(v.str));
        case Value::Type::Array: {
            std::vector<JValue> items;
            items.reserve(v.array.size());
            for (const Value& item : v.array) items.push_back(from_json(item, input));
            return JValue::of_arr(std::move(items));
        }
        case Value::Type::Object: {
            std::vector<std::pair<std::string, JValue>> members;
            members.reserve(v.object.size());
            for (const auto& [k, val] : v.object) {
                members.emplace_back(k, from_json(val, input));
            }
            return JValue::of_obj(std::move(members));
        }
    }
    return JValue::undefined();
}

// ----- attribute access and subscripts -----

JValue getattr_of(const JValue& base, const std::string& name) {
    if (base.type == JValue::T::Obj) {
        if (const JValue* v = obj_find(base, name)) return *v;
        return JValue::undefined();
    }
    if (base.type == JValue::T::Ns) {
        for (const auto& [k, v] : base.ns->members) {
            if (k == name) return v;
        }
        return JValue::undefined();
    }
    if (base.type == JValue::T::Undefined) return JValue::undefined();
    // scalar/array attribute access is undefined in jinja (no method support here)
    return JValue::undefined();
}

JValue getitem_of(const JValue& base, const JValue& key) {
    if (base.type == JValue::T::Obj) {
        if (key.type == JValue::T::Str) {
            if (const JValue* v = obj_find(base, key.str.text)) return *v;
        }
        return JValue::undefined();
    }
    if (base.type == JValue::T::Arr) {
        if (key.type == JValue::T::Int) {
            std::int64_t idx = key.integer;
            if (idx < 0) idx += static_cast<std::int64_t>(base.arr.size());
            if (idx >= 0 && idx < static_cast<std::int64_t>(base.arr.size())) {
                return base.arr[static_cast<std::size_t>(idx)];
            }
        }
        return JValue::undefined();
    }
    if (base.type == JValue::T::Str && key.type == JValue::T::Int) {
        // Python indexes strings by codepoint
        std::int64_t idx = key.integer;
        std::vector<std::pair<std::size_t, std::size_t>> spans;
        for (std::size_t i = 0; i < base.str.text.size();) {
            std::size_t len = 1;
            const unsigned char c = static_cast<unsigned char>(base.str.text[i]);
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            spans.emplace_back(i, len);
            i += len;
        }
        if (idx < 0) idx += static_cast<std::int64_t>(spans.size());
        if (idx >= 0 && idx < static_cast<std::int64_t>(spans.size())) {
            const auto [off, len] = spans[static_cast<std::size_t>(idx)];
            return JValue::of_str(slice_bytes(base.str, off, off + len));
        }
        return JValue::undefined();
    }
    return JValue::undefined();
}

// ----- filters -----

bool ascii_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

JStr trim_jstr(const JStr& s) {
    std::size_t begin = 0, end = s.text.size();
    while (begin < end && ascii_ws(s.text[begin])) ++begin;
    while (end > begin && ascii_ws(s.text[end - 1])) --end;
    return slice_bytes(s, begin, end);
}

// Serialize a JValue with the exact semantics of the reference tojson: insertion order unless
// sort_keys, raw UTF-8, Python float repr, configurable separators.
void tojson_into(std::string& out, const JValue& v, const std::string& item_sep,
                 const std::string& key_sep, bool sort_keys, int depth, bool& any_input) {
    if (depth > 200) eval_error("value is nested too deeply for tojson");
    switch (v.type) {
        case JValue::T::Undefined:
        case JValue::T::None: out += "null"; return;
        case JValue::T::Bool: out += v.boolean ? "true" : "false"; return;
        case JValue::T::Int: out += std::to_string(v.integer); return;
        case JValue::T::Double: {
            if (std::isnan(v.real)) {
                out += "NaN";
            } else if (std::isinf(v.real)) {
                out += v.real < 0 ? "-Infinity" : "Infinity";
            } else {
                out += python_float_repr(v.real);
            }
            return;
        }
        case JValue::T::Str: {
            if (v.str.any_input()) any_input = true;
            out += json_escape_string(v.str.text, false);
            return;
        }
        case JValue::T::Arr: {
            out.push_back('[');
            for (std::size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += item_sep;
                tojson_into(out, v.arr[i], item_sep, key_sep, sort_keys, depth + 1, any_input);
            }
            out.push_back(']');
            return;
        }
        case JValue::T::Obj: {
            std::vector<const std::pair<std::string, JValue>*> items;
            items.reserve(v.obj.size());
            for (const auto& kv : v.obj) items.push_back(&kv);
            if (sort_keys) {
                std::stable_sort(items.begin(), items.end(),
                                 [](const auto* a, const auto* b) { return a->first < b->first; });
            }
            out.push_back('{');
            bool first = true;
            for (const auto* kv : items) {
                if (!first) out += item_sep;
                first = false;
                out += json_escape_string(kv->first, false);
                out += key_sep;
                tojson_into(out, kv->second, item_sep, key_sep, sort_keys, depth + 1, any_input);
            }
            out.push_back('}');
            return;
        }
        case JValue::T::Ns:
        case JValue::T::Macro:
        case JValue::T::Builtin: out += "null"; return;
    }
}

JValue apply_filter(const std::string& name, const JValue& value, std::vector<JValue> args,
                    std::vector<std::pair<std::string, JValue>>& kwargs) {
    const auto kwarg = [&](const char* key, std::size_t pos) -> const JValue* {
        for (const auto& [k, v] : kwargs) {
            if (k == key) return &v;
        }
        if (pos < args.size()) return &args[pos];
        return nullptr;
    };

    if (name == "trim" || name == "strip") {
        return JValue::of_str(trim_jstr(value_to_str(value)));
    }
    if (name == "float") {
        if (value.type == JValue::T::Double) return value;
        if (value.type == JValue::T::Int) return JValue::of_double(static_cast<double>(value.integer));
        if (value.type == JValue::T::Bool) return JValue::of_double(value.boolean ? 1.0 : 0.0);
        if (value.type == JValue::T::Str) {
            return JValue::of_double(std::strtod(value.str.text.c_str(), nullptr));
        }
        const JValue* def = kwarg("default", 1);
        if (def) return *def;
        return JValue::of_double(0.0);
    }
    if (name == "int") {
        if (value.type == JValue::T::Int) return value;
        if (value.type == JValue::T::Double) return JValue::of_int(static_cast<std::int64_t>(value.real));
        if (value.type == JValue::T::Bool) return JValue::of_int(value.boolean ? 1 : 0);
        if (value.type == JValue::T::Str) return JValue::of_int(std::strtoll(value.str.text.c_str(), nullptr, 10));
        return JValue::of_int(0);
    }
    if (name == "string") {
        return JValue::of_str(value_to_str(value));
    }
    if (name == "tojson") {
        const JValue* sort = kwarg("sort_keys", 4);
        const JValue* seps = kwarg("separators", 3);
        const JValue* ascii = kwarg("ensure_ascii", 1);
        const bool sort_keys = sort && sort->truthy();
        std::string item_sep = ", ";
        std::string key_sep = ": ";
        if (seps && seps->type == JValue::T::Arr) {
            if (!seps->arr.empty()) item_sep = value_to_str(seps->arr[0]).text;
            if (seps->arr.size() > 1) key_sep = value_to_str(seps->arr[1]).text;
        }
        if (ascii && ascii->truthy()) {
            // ensure_ascii=true re-escapes non-ASCII; rare in chat templates. Implemented by
            // re-escaping the final output string-wise is incorrect for structure, so the
            // exact implementation is deferred — fail loudly rather than render wrong bytes.
            eval_error("tojson(ensure_ascii=true) is not implemented");
        }
        std::string out;
        bool any_input = false;
        tojson_into(out, value, item_sep, key_sep, sort_keys, 0, any_input);
        // input provenance is whole-string: the JSON punctuation interleaves with input bytes
        // and byte-exact masks cannot be reconstructed after escapes; marking the whole output
        // input is the safe direction (it can only ever suppress false control tokens)
        return JValue::of_str(any_input ? JStr::user(std::move(out)) : JStr::literal(std::move(out)));
    }
    if (name == "dictsort") {
        if (value.type != JValue::T::Obj) {
            eval_error("dictsort requires a mapping");
        }
        const JValue* cs = kwarg("case_sensitive", 1);
        const JValue* rev = kwarg("reverse", 3);
        const bool case_sensitive = cs && cs->truthy();
        const bool reverse = rev && rev->truthy();
        std::vector<std::pair<std::string, JValue>> items = value.obj;
        std::stable_sort(items.begin(), items.end(), [&](const auto& a, const auto& b) {
            if (case_sensitive) return a.first < b.first;
            // case-insensitive: ASCII-folded comparison
            const auto fold = [](const std::string& s) {
                std::string out = s;
                for (char& c : out) {
                    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                }
                return out;
            };
            return fold(a.first) < fold(b.first);
        });
        if (reverse) std::reverse(items.begin(), items.end());
        // Python Jinja: list of (key, value) tuples
        std::vector<JValue> pairs;
        pairs.reserve(items.size());
        for (auto& [k, v] : items) {
            std::vector<JValue> pair;
            pair.push_back(JValue::of_str(JStr::literal(k)));
            pair.push_back(v);
            pairs.push_back(JValue::of_arr(std::move(pair)));
        }
        return JValue::of_arr(std::move(pairs));
    }
    if (name == "length" || name == "count") {
        if (value.type == JValue::T::Str) return JValue::of_int(static_cast<std::int64_t>(value.str.text.size()));
        if (value.type == JValue::T::Arr) return JValue::of_int(static_cast<std::int64_t>(value.arr.size()));
        if (value.type == JValue::T::Obj) return JValue::of_int(static_cast<std::int64_t>(value.obj.size()));
        return JValue::of_int(0);
    }
    if (name == "join") {
        if (value.type != JValue::T::Arr) eval_error("join requires a sequence");
        JStr sep = JStr::literal("");
        if (!args.empty()) sep = value_to_str(args[0]);
        JStr out = JStr::literal("");
        for (std::size_t i = 0; i < value.arr.size(); ++i) {
            if (i) out = concat(out, sep);
            out = concat(out, value_to_str(value.arr[i]));
        }
        return JValue::of_str(out);
    }
    if (name == "default" || name == "d") {
        if (args.empty()) eval_error("default requires an argument");
        if (value.type == JValue::T::Undefined) return args[0];
        return value;
    }
    if (name == "list") {
        if (value.type == JValue::T::Arr) return value;
        if (value.type == JValue::T::Obj) {
            std::vector<JValue> keys;
            for (const auto& [k, v] : value.obj) keys.push_back(JValue::of_str(JStr::literal(k)));
            return JValue::of_arr(std::move(keys));
        }
        return JValue::of_arr({});
    }
    if (name == "keys") {
        if (value.type != JValue::T::Obj) eval_error("keys requires a mapping");
        std::vector<JValue> keys;
        for (const auto& [k, v] : value.obj) keys.push_back(JValue::of_str(JStr::literal(k)));
        return JValue::of_arr(std::move(keys));
    }
    if (name == "values") {
        if (value.type != JValue::T::Obj) eval_error("values requires a mapping");
        std::vector<JValue> vals;
        for (const auto& [k, v] : value.obj) vals.push_back(v);
        return JValue::of_arr(std::move(vals));
    }
    if (name == "first") {
        if (value.type == JValue::T::Arr && !value.arr.empty()) return value.arr.front();
        return JValue::undefined();
    }
    if (name == "last") {
        if (value.type == JValue::T::Arr && !value.arr.empty()) return value.arr.back();
        return JValue::undefined();
    }
    if (name == "upper" || name == "lower") {
        // ASCII-only case mapping, documented: templates for the target models do not case-map
        // non-ASCII, and byte-length-preserving mapping keeps input masks exact
        JStr s = value_to_str(value);
        for (char& c : s.text) {
            if (name == "upper" && c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            if (name == "lower" && c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return JValue::of_str(s);
    }
    if (name == "replace") {
        if (args.size() < 2) eval_error("replace requires old and new");
        JStr s = value_to_str(value);
        const std::string from = value_to_str(args[0]).text;
        const std::string to = value_to_str(args[1]).text;
        if (from.empty()) return JValue::of_str(s);
        // positions shift arbitrarily: conservative whole-string input propagation
        bool input = s.any_input();
        std::string out;
        std::size_t pos = 0;
        for (;;) {
            const std::size_t at = s.text.find(from, pos);
            if (at == std::string::npos) break;
            out += s.text.substr(pos, at - pos);
            out += to;
            pos = at + from.size();
        }
        out += s.text.substr(pos);
        return JValue::of_str(input ? JStr::user(std::move(out)) : JStr::literal(std::move(out)));
    }
    if (name == "sort") {
        if (value.type != JValue::T::Arr) eval_error("sort requires a sequence");
        std::vector<JValue> items = value.arr;
        std::stable_sort(items.begin(), items.end(), [](const JValue& a, const JValue& b) {
            if (a.numeric() && b.numeric()) return a.as_number() < b.as_number();
            return value_to_str(a).text < value_to_str(b).text;
        });
        return JValue::of_arr(std::move(items));
    }
    if (name == "safe" || name == "e" || name == "escape") {
        // safe is a no-op here (no autoescaping layer); escape performs minimal HTML escaping
        if (name == "safe") return value;
        JStr s = value_to_str(value);
        std::string out;
        for (char c : s.text) {
            switch (c) {
                case '&': out += "&amp;"; break;
                case '<': out += "&lt;"; break;
                case '>': out += "&gt;"; break;
                case '"': out += "&#34;"; break;
                case '\'': out += "&#39;"; break;
                default: out.push_back(c);
            }
        }
        return JValue::of_str(s.any_input() ? JStr::user(std::move(out)) : JStr::literal(std::move(out)));
    }
    eval_error("unknown filter '" + name + "'");
}

// ----- tests -----

bool apply_test(const std::string& name, const JValue& value, std::vector<JValue>& args) {
    using T = JValue::T;
    if (name == "defined") return value.type != T::Undefined;
    if (name == "undefined") return value.type == T::Undefined;
    if (name == "none") return value.type == T::None;
    if (name == "string") return value.type == T::Str;
    if (name == "mapping") return value.type == T::Obj;
    if (name == "number") return value.type == T::Int || value.type == T::Double;
    if (name == "integer") return value.type == T::Int;
    if (name == "float") return value.type == T::Double;
    if (name == "boolean") return value.type == T::Bool;
    if (name == "true") return value.type == T::Bool && value.boolean;
    if (name == "false") return value.type == T::Bool && !value.boolean;
    if (name == "sequence" || name == "iterable") {
        return value.type == T::Arr || value.type == T::Str || value.type == T::Obj;
    }
    if (name == "eq" || name == "equalto" || name == "ne" || name == "lt" || name == "le" ||
        name == "gt" || name == "ge") {
        if (args.empty()) eval_error("test '" + name + "' requires an argument");
        const JValue& other = args[0];
        if (name == "eq" || name == "equalto") return values_equal(value, other);
        if (name == "ne") return !values_equal(value, other);
        const double a = value.as_number(), b = other.as_number();
        if (name == "lt") return a < b;
        if (name == "le") return a <= b;
        if (name == "gt") return a > b;
        return a >= b;
    }
    eval_error("unknown test '" + name + "'");
}

// ----- binary operators -----

JValue binary_op(const std::string& op, const JValue& a, const JValue& b) {
    using T = JValue::T;
    if (op == "~") {
        return JValue::of_str(concat(value_to_str(a), value_to_str(b)));
    }
    if (op == "+") {
        if (a.type == T::Int && b.type == T::Int) return JValue::of_int(a.integer + b.integer);
        if (a.numeric() && b.numeric()) return JValue::of_double(a.as_number() + b.as_number());
        if (a.type == T::Str || b.type == T::Str) {
            return JValue::of_str(concat(value_to_str(a), value_to_str(b)));
        }
        if (a.type == T::Arr && b.type == T::Arr) {
            std::vector<JValue> out = a.arr;
            out.insert(out.end(), b.arr.begin(), b.arr.end());
            return JValue::of_arr(std::move(out));
        }
        eval_error("unsupported operand types for +");
    }
    if (op == "-") {
        if (a.type == T::Int && b.type == T::Int) return JValue::of_int(a.integer - b.integer);
        if (a.numeric() && b.numeric()) return JValue::of_double(a.as_number() - b.as_number());
        eval_error("unsupported operand types for -");
    }
    if (op == "*") {
        if (a.type == T::Int && b.type == T::Int) return JValue::of_int(a.integer * b.integer);
        if (a.numeric() && b.numeric()) return JValue::of_double(a.as_number() * b.as_number());
        if ((a.type == T::Str && b.type == T::Int) || (a.type == T::Int && b.type == T::Str)) {
            const JStr& s = a.type == T::Str ? a.str : b.str;
            const std::int64_t n = a.type == T::Int ? a.integer : b.integer;
            JStr out = JStr::literal("");
            for (std::int64_t i = 0; i < n; ++i) out = concat(out, s);
            return JValue::of_str(out);
        }
        if ((a.type == T::Arr && b.type == T::Int) || (a.type == T::Int && b.type == T::Arr)) {
            const std::vector<JValue>& items = a.type == T::Arr ? a.arr : b.arr;
            const std::int64_t n = a.type == T::Int ? a.integer : b.integer;
            std::vector<JValue> out;
            for (std::int64_t i = 0; i < n; ++i) {
                out.insert(out.end(), items.begin(), items.end());
            }
            return JValue::of_arr(std::move(out));
        }
        eval_error("unsupported operand types for *");
    }
    if (op == "/" || op == "//" || op == "%") {
        if (op == "/" ) {
            if (!a.numeric() || !b.numeric()) eval_error("unsupported operand types for /");
            return JValue::of_double(a.as_number() / b.as_number());
        }
        if (op == "//") {
            if (!a.numeric() || !b.numeric()) eval_error("unsupported operand types for //");
            return JValue::of_double(std::floor(a.as_number() / b.as_number()));
        }
        if (!a.numeric() || !b.numeric()) eval_error("unsupported operand types for %");
        if (a.type == T::Int && b.type == T::Int) {
            if (b.integer == 0) eval_error("integer modulo by zero");
            return JValue::of_int(a.integer % b.integer);
        }
        return JValue::of_double(std::fmod(a.as_number(), b.as_number()));
    }
    if (op == "**") {
        if (!a.numeric() || !b.numeric()) eval_error("unsupported operand types for **");
        return JValue::of_double(std::pow(a.as_number(), b.as_number()));
    }
    if (op == "==") return JValue::of_bool(values_equal(a, b));
    if (op == "!=") return JValue::of_bool(!values_equal(a, b));
    if (op == "<" || op == "<=" || op == ">" || op == ">=") {
        bool result;
        if (a.numeric() && b.numeric()) {
            const double x = a.as_number(), y = b.as_number();
            result = op == "<" ? x < y : op == "<=" ? x <= y : op == ">" ? x > y : x >= y;
        } else if (a.type == T::Str && b.type == T::Str) {
            const std::string& x = a.str.text;
            const std::string& y = b.str.text;
            result = op == "<" ? x < y : op == "<=" ? x <= y : op == ">" ? x > y : x >= y;
        } else {
            eval_error("unsupported operand types for comparison");
        }
        return JValue::of_bool(result);
    }
    if (op == "in" || op == "not in") {
        bool found = false;
        if (b.type == T::Str && a.type == T::Str) {
            found = b.str.text.find(a.str.text) != std::string::npos;
        } else if (b.type == T::Arr) {
            for (const JValue& item : b.arr) {
                if (values_equal(item, a)) {
                    found = true;
                    break;
                }
            }
        } else if (b.type == T::Obj && a.type == T::Str) {
            found = obj_find(b, a.str.text) != nullptr;
        } else {
            eval_error("unsupported operand types for 'in'");
        }
        return JValue::of_bool(op == "in" ? found : !found);
    }
    eval_error("unsupported operator '" + op + "'");
}

// ----- expression evaluation -----

JValue Eval::eval_expr(const Expr& e, const std::shared_ptr<Scope>& scope) {
    switch (e.kind) {
        case Expr::K::Literal: return e.lit;
        case Expr::K::Name: {
            if (const JValue* v = scope->lookup(e.name)) return *v;
            return JValue::undefined();
        }
        case Expr::K::GetAttr: {
            const JValue base = eval_expr(*e.a, scope);
            return getattr_of(base, e.name);
        }
        case Expr::K::GetItem: {
            const JValue base = eval_expr(*e.a, scope);
            const JValue key = eval_expr(*e.b, scope);
            return getitem_of(base, key);
        }
        case Expr::K::Call: {
            const JValue fn = eval_expr(*e.a, scope);
            std::vector<JValue> args;
            args.reserve(e.args.size());
            for (const auto& a : e.args) args.push_back(eval_expr(*a, scope));
            std::vector<std::pair<std::string, JValue>> kwargs;
            kwargs.reserve(e.kwargs.size());
            for (const auto& [k, v] : e.kwargs) kwargs.emplace_back(k, eval_expr(*v, scope));
            return call_value(fn, std::move(args), std::move(kwargs), scope);
        }
        case Expr::K::Filter: {
            const JValue value = eval_expr(*e.a, scope);
            std::vector<JValue> args;
            for (const auto& a : e.args) args.push_back(eval_expr(*a, scope));
            std::vector<std::pair<std::string, JValue>> kwargs;
            for (const auto& [k, v] : e.kwargs) kwargs.emplace_back(k, eval_expr(*v, scope));
            return apply_filter(e.name, value, std::move(args), kwargs);
        }
        case Expr::K::Test: {
            const JValue value = eval_expr(*e.a, scope);
            std::vector<JValue> args;
            for (const auto& a : e.args) args.push_back(eval_expr(*a, scope));
            const bool result = apply_test(e.name, value, args);
            return JValue::of_bool(e.negated ? !result : result);
        }
        case Expr::K::Unary: {
            if (e.op == "not") {
                return JValue::of_bool(!eval_expr(*e.a, scope).truthy());
            }
            const JValue v = eval_expr(*e.a, scope);
            if (e.op == "-") {
                if (v.type == JValue::T::Int) return JValue::of_int(-v.integer);
                if (v.type == JValue::T::Double) return JValue::of_double(-v.real);
                if (v.type == JValue::T::Bool) return JValue::of_int(v.boolean ? -1 : 0);
                eval_error("unary - on non-numeric value");
            }
            if (e.op == "+") return v;
            eval_error("unknown unary operator '" + e.op + "'");
        }
        case Expr::K::Binary: {
            if (e.op == "and") {
                const JValue l = eval_expr(*e.a, scope);
                if (!l.truthy()) return l;
                return eval_expr(*e.b, scope);
            }
            if (e.op == "or") {
                const JValue l = eval_expr(*e.a, scope);
                if (l.truthy()) return l;
                return eval_expr(*e.b, scope);
            }
            return binary_op(e.op, eval_expr(*e.a, scope), eval_expr(*e.b, scope));
        }
        case Expr::K::Cond: {
            if (eval_expr(*e.b, scope).truthy()) return eval_expr(*e.a, scope);
            return eval_expr(*e.c, scope);
        }
        case Expr::K::ListLit:
        case Expr::K::TupleLit: {
            std::vector<JValue> items;
            items.reserve(e.args.size());
            for (const auto& a : e.args) items.push_back(eval_expr(*a, scope));
            return JValue::of_arr(std::move(items));
        }
        case Expr::K::DictLit: {
            std::vector<std::pair<std::string, JValue>> members;
            for (const auto& [k, v] : e.dict_items) {
                const JValue key = eval_expr(*k, scope);
                if (key.type != JValue::T::Str) eval_error("dict keys must be strings");
                members.emplace_back(key.str.text, eval_expr(*v, scope));
            }
            return JValue::of_obj(std::move(members));
        }
    }
    eval_error("unknown expression kind");
}

// ----- builtins -----

JValue Eval::call_value(const JValue& fn, std::vector<JValue> args,
                        std::vector<std::pair<std::string, JValue>> kwargs,
                        const std::shared_ptr<Scope>& scope) {
    // bare names resolved to undefined reach here when calling a builtin not yet bound:
    // builtins are injected into the root scope, so a missing call target is an error
    if (fn.type == JValue::T::Macro) {
        if (++depth > 100) eval_error("macro recursion too deep");
        auto child = std::make_shared<Scope>();
        child->parent = fn.mac->closure;
        // bind positional then keyword parameters, then defaults
        std::size_t pos = 0;
        for (const auto& [pname, def] : fn.mac->params) {
            bool bound = false;
            if (pos < args.size()) {
                child->set(pname, args[pos++]);
                bound = true;
            } else {
                for (const auto& [k, v] : kwargs) {
                    if (k == pname) {
                        child->set(pname, v);
                        bound = true;
                        break;
                    }
                }
            }
            if (!bound) {
                if (def) {
                    child->set(pname, eval_expr(*def, fn.mac->closure));
                } else {
                    child->set(pname, JValue::undefined());
                }
            }
        }
        // the macro body's output becomes the call's return string
        OutBuf buffer;
        exec_block(*fn.mac->body, child, buffer);
        --depth;
        JStr result;
        result.text = std::move(buffer.text);
        const bool any_input =
            std::any_of(buffer.mask.begin(), buffer.mask.end(), [](std::uint8_t b) { return b != 0; });
        if (any_input && !buffer.text.empty()) {
            if (buffer.mask.size() == buffer.text.size()) {
                result.input = std::move(buffer.mask);
            } else {
                result.input.assign(result.text.size(), 1);
            }
        }
        return JValue::of_str(std::move(result));
    }
    if (fn.type == JValue::T::Builtin) {
        if (fn.builtin == 0) {  // namespace(**kwargs)
            auto state = std::make_shared<NamespaceState>();
            for (auto& [k, v] : kwargs) state->members.emplace_back(k, std::move(v));
            JValue v;
            v.type = JValue::T::Ns;
            v.ns = std::move(state);
            return v;
        }
        if (fn.builtin == 1) {  // raise_exception(message)
            std::string msg;
            if (!args.empty()) msg = value_to_str(args[0]).text;
            throw TemplateError("Exception: " + msg);
        }
        if (fn.builtin == 2) {  // range(stop) | range(start, stop[, step])
            std::int64_t start = 0, stop = 0, step = 1;
            if (args.size() == 1) {
                stop = args[0].integer;
            } else if (args.size() >= 2) {
                start = args[0].integer;
                stop = args[1].integer;
                if (args.size() >= 3) step = args[2].integer;
            }
            if (step == 0) eval_error("range() step cannot be zero");
            std::vector<JValue> seq;
            if (step > 0) {
                for (std::int64_t i = start; i < stop; i += step) seq.push_back(JValue::of_int(i));
            } else {
                for (std::int64_t i = start; i > stop; i += step) seq.push_back(JValue::of_int(i));
            }
            return JValue::of_arr(std::move(seq));
        }
        eval_error("unknown builtin");
    }
    if (fn.type == JValue::T::Undefined) {
        eval_error("call target is undefined (unknown function or filter misuse)");
    }
    eval_error("value is not callable");
    (void)scope;
}

// ----- statement execution -----

void assign_target(Eval& ev, const std::shared_ptr<Scope>& scope, const std::string& target,
                   bool is_attr, const std::string& attr, JValue value) {
    if (is_attr) {
        const JValue* base = scope->lookup(target);
        if (!base || base->type != JValue::T::Ns) {
            eval_error("cannot assign attribute on non-namespace '" + target + "'");
        }
        for (auto& [k, v] : base->ns->members) {
            if (k == attr) {
                v = std::move(value);
                return;
            }
        }
        base->ns->members.emplace_back(attr, std::move(value));
        return;
    }
    scope->set(target, std::move(value));
    (void)ev;
}

void Eval::exec_block(const std::vector<std::unique_ptr<Stmt>>& body, const std::shared_ptr<Scope>& scope,
                      OutBuf& sink) {
    for (const auto& stmt : body) {
        switch (stmt->kind) {
            case Stmt::K::Text: {
                sink.write(JStr::literal(stmt->text));
                break;
            }
            case Stmt::K::Output: {
                const JValue v = eval_expr(*stmt->expr, scope);
                if (stmt->text == "\x01do") break;  // {% do %}: evaluate, discard
                sink.write(value_to_str(v));
                break;
            }
            case Stmt::K::If: {
                bool taken = false;
                for (const auto& [cond, branch_body] : stmt->branches) {
                    if (eval_expr(*cond, scope).truthy()) {
                        // if does not introduce a scope in Jinja2
                        exec_block(branch_body, scope, sink);
                        taken = true;
                        break;
                    }
                }
                if (!taken && !stmt->else_body.empty()) {
                    exec_block(stmt->else_body, scope, sink);
                }
                break;
            }
            case Stmt::K::For: {
                const JValue iterable = eval_expr(*stmt->expr, scope);
                std::vector<JValue> items;
                if (iterable.type == JValue::T::Arr) {
                    items = iterable.arr;
                } else if (iterable.type == JValue::T::Obj) {
                    // Python Jinja iterates a mapping's keys
                    for (const auto& [k, v] : iterable.obj) {
                        items.push_back(JValue::of_str(JStr::literal(k)));
                    }
                } else if (iterable.type == JValue::T::Str) {
                    for (std::size_t i = 0; i < iterable.str.text.size();) {
                        std::size_t len = 1;
                        const unsigned char c = static_cast<unsigned char>(iterable.str.text[i]);
                        if ((c & 0xE0) == 0xC0) len = 2;
                        else if ((c & 0xF0) == 0xE0) len = 3;
                        else if ((c & 0xF8) == 0xF0) len = 4;
                        items.push_back(JValue::of_str(slice_bytes(iterable.str, i, i + len)));
                        i += len;
                    }
                } else if (iterable.type != JValue::T::Undefined && iterable.type != JValue::T::None) {
                    eval_error("value is not iterable in for loop");
                }
                if (items.empty() && !stmt->else_body.empty()) {
                    exec_block(stmt->else_body, scope, sink);
                    break;
                }
                const std::size_t n = items.size();
                for (std::size_t i = 0; i < n; ++i) {
                    auto child = std::make_shared<Scope>();
                    child->parent = scope;
                    if (stmt->targets.size() == 1) {
                        child->set(stmt->targets[0], items[i]);
                    } else {
                        if (items[i].type != JValue::T::Arr ||
                            items[i].arr.size() < stmt->targets.size()) {
                            eval_error("cannot unpack loop item in for loop");
                        }
                        for (std::size_t t = 0; t < stmt->targets.size(); ++t) {
                            child->set(stmt->targets[t], items[i].arr[t]);
                        }
                    }
                    // loop control object
                    auto loop_ns = std::make_shared<NamespaceState>();
                    const auto setm = [&](const char* k, JValue v) { loop_ns->members.emplace_back(k, std::move(v)); };
                    setm("index", JValue::of_int(static_cast<std::int64_t>(i + 1)));
                    setm("index0", JValue::of_int(static_cast<std::int64_t>(i)));
                    setm("revindex", JValue::of_int(static_cast<std::int64_t>(n - i)));
                    setm("revindex0", JValue::of_int(static_cast<std::int64_t>(n - i - 1)));
                    setm("first", JValue::of_bool(i == 0));
                    setm("last", JValue::of_bool(i + 1 == n));
                    setm("length", JValue::of_int(static_cast<std::int64_t>(n)));
                    JValue loop_v;
                    loop_v.type = JValue::T::Ns;
                    loop_v.ns = loop_ns;
                    child->set("loop", loop_v);
                    exec_block(stmt->body, child, sink);
                }
                break;
            }
            case Stmt::K::Set: {
                JValue v = eval_expr(*stmt->expr, scope);
                assign_target(*this, scope, stmt->target, stmt->target_is_attr, stmt->target_attr,
                              std::move(v));
                break;
            }
            case Stmt::K::SetBlock: {
                OutBuf buffer;
                exec_block(stmt->body, scope, buffer);
                JStr s;
                s.text = std::move(buffer.text);
                const bool any_input =
                    std::any_of(buffer.mask.begin(), buffer.mask.end(), [](std::uint8_t b) { return b != 0; });
                if (any_input && !s.text.empty()) {
                    if (buffer.mask.size() == s.text.size()) s.input = std::move(buffer.mask);
                    else s.input.assign(s.text.size(), 1);
                }
                assign_target(*this, scope, stmt->target, stmt->target_is_attr, stmt->target_attr,
                              JValue::of_str(std::move(s)));
                break;
            }
            case Stmt::K::MacroDef: {
                auto def = std::make_shared<MacroDef>();
                for (const auto& [pname, pdef] : stmt->params) {
                    def->params.emplace_back(pname, pdef.get());
                }
                def->body = &stmt->body;
                def->closure = scope;
                JValue v;
                v.type = JValue::T::Macro;
                v.mac = std::move(def);
                scope->set(stmt->target, std::move(v));
                break;
            }
            case Stmt::K::Generation: {
                // {% generation %} is a pass-through marker block for assistant prefill
                exec_block(stmt->body, scope, sink);
                break;
            }
        }
    }
}

} // namespace

// =====================================================================================
// public template object
// =====================================================================================

struct JinjaTemplate::Impl {
    ParsedTemplate ast;
};

JinjaTemplate::JinjaTemplate() : impl_(std::make_shared<Impl>()) {}

JinjaTemplate::JinjaTemplate(std::string source) : source_(std::move(source)), impl_(std::make_shared<Impl>()) {
    std::vector<Piece> pieces = split_pieces(source_);
    TemplateParser parser(std::move(pieces));
    impl_->ast = parser.parse();
}

RenderedPrompt JinjaTemplate::render(const Value& context, const std::vector<std::string>& input_keys) const {
    auto root = std::make_shared<Scope>();

    const auto is_input_key = [&](std::string_view key) {
        for (const auto& k : input_keys) {
            if (k == key) return true;
        }
        return false;
    };

    if (context.type == Value::Type::Object) {
        for (const auto& [k, v] : context.object) {
            root->set(k, from_json(v, is_input_key(k)));
        }
    }

    // builtins
    const auto bind_builtin = [&](const char* name, int id) {
        JValue v;
        v.type = JValue::T::Builtin;
        v.builtin = id;
        root->set(name, std::move(v));
    };
    bind_builtin("namespace", 0);
    bind_builtin("raise_exception", 1);
    bind_builtin("range", 2);

    Eval ev;
    try {
        ev.exec_block(impl_->ast.body, root, ev.out);
    } catch (const TemplateError&) {
        throw;
    } catch (const std::exception& e) {
        throw TemplateError(std::string("template error: ") + e.what());
    }

    RenderedPrompt out;
    out.text = std::move(ev.out.text);
    const std::vector<std::uint8_t>& mask = ev.out.mask;
    std::size_t pos = 0;
    while (pos < out.text.size()) {
        const bool inp = pos < mask.size() && mask[pos] != 0;
        std::size_t end = pos + 1;
        while (end < out.text.size() && (end < mask.size() && mask[end] != 0) == inp) ++end;
        out.segments.push_back({out.text.substr(pos, end - pos), inp});
        pos = end;
    }
    return out;
}

} // namespace ember::text
