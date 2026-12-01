"""SERSEM-style continuous character-level weight mask builder.

关键性质：该模块只作用于【输入代码本身】（AST / lint / 拼写），与目标 LLM 结构完全解耦
——天然满足 Poisoned Chalice Stage 2 的「不假设模型形状」约束（提交契约规则 02）。

权重表（Table 1, SERSEM / arXiv 2604.01147）：
  Boilerplate Noise & Syntax (标点/操作符/关键字/短变量) ... 0.1
  Standard Identifiers (<10 chars) ...................... 1.0
  Long Identifiers (>=10 chars) ........................ 3.0
  Literal Strings ..................................... 5.0
  Linter Formatting Errors (flake8 / regex) ........... 5.0
  Comments & Multilingual Slippage (PyEnchant 拼写失败)  10.0
  Psychological Tags (TODO / FIXME) ................... 10.0

实现优先级：
  1. tree-sitter AST（精确节点类型 → 注释/字符串/标识符判定）  ← 默认，需 tree_sitter + tree_sitter_languages
  2. 以上缺失或非 ASCII 时回退到 regex 启发式（保证本地可跑、可验证逻辑）
（flake8 lint / PyEnchant 拼写为可选增强，见 build_weight_mask 末尾的 hook 位。）
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---- 权重常量（与 SERSEM Table 1 一致）----
W_BOILERPLATE = 0.1
W_STD_IDENT = 1.0
W_LONG_IDENT = 3.0
W_STRING = 5.0
W_LINT = 5.0
W_COMMENT = 10.0
W_TAG = 10.0

LONG_IDENT_THRESHOLD = 10  # 标识符长度 >= 此值视为 long

# 各语言关键字（视为 boilerplate，权重 0.1）
KEYWORDS = {
    "python": {"def", "class", "return", "if", "else", "elif", "for", "while", "import",
               "from", "as", "with", "try", "except", "finally", "raise", "yield", "lambda",
               "in", "is", "not", "and", "or", "None", "True", "False", "async", "await",
               "global", "nonlocal", "pass", "break", "continue", "assert", "del"},
    "java": {"public", "private", "protected", "static", "final", "class", "interface",
             "void", "int", "long", "double", "float", "boolean", "char", "String", "return",
             "if", "else", "for", "while", "new", "import", "package", "extends", "implements",
             "throws", "try", "catch", "finally", "throw", "this", "super", "null", "true",
             "false", "enum", "abstract", "synchronized"},
    "go": {"func", "package", "import", "var", "const", "type", "struct", "interface",
           "return", "if", "else", "for", "range", "defer", "go", "chan", "map", "nil",
           "true", "false", "switch", "case", "default", "break", "continue", "select"},
    "rust": {"fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "use", "mod",
             "match", "if", "else", "for", "while", "loop", "return", "self", "Self", "crate",
             "true", "false", "Some", "None", "Ok", "Err", "async", "await", "move", "ref"},
    "ruby": {"def", "class", "module", "end", "if", "else", "elsif", "unless", "while",
             "for", "do", "return", "require", "include", "attr_accessor", "nil", "true",
             "false", "self", "begin", "rescue", "ensure", "yield", "then", "case", "when"},
}

# 行注释前缀
LINE_COMMENT = {
    "python": "#", "java": "//", "go": "//", "rust": "//", "ruby": "#",
}
# 块注释
BLOCK_COMMENT = {
    "python": [('"""', '"""'), ("'''", "'''")],
    "java": [("/*", "*/")], "go": [("/*", "*/")], "rust": [("/*", "*/")], "ruby": [("=begin", "=end")],
}

_TAG_RE = re.compile(r"\b(TODO|FIXME|XXX|HACK|NOTE)\b")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRING_RE = re.compile(r"\"[^\"]*\"|'[^']*'|`[^`]*`")


@dataclass
class MaskResult:
    code: str
    weights: list[float]          # 与 code 每个字符对齐
    char_classes: list[str]       # 调试用：每个字符的类别
    used_tree_sitter: bool


# ----------------------------------------------------------------------------
# 1) tree-sitter 精确掩码（优先）
# ----------------------------------------------------------------------------
# 用 tree_sitter_languages（统一打包 5 语言 grammar + 匹配 binding）解析。
# 版本锁定（已验证可用）：tree_sitter_languages==1.10.2 + tree-sitter==0.21.3。
#   - binding >=0.22 的 Language/Parser API 与该 wheel 的 capsule 不兼容（抛 TypeError）；
#   - 拆开装官方 per-language 包（tree_sitter_python 0.25.0 等）其 language() 返回
#     PyCapsule，任何独立 binding 都不接受 -> 同样失败。故必须用 tree_sitter_languages 整套。
_LANG_CACHE = {}
_PARSER = None


def _get_language(lang: str):
    if lang in _LANG_CACHE:
        return _LANG_CACHE[lang]
    import tree_sitter_languages
    _LANG_CACHE[lang] = tree_sitter_languages.get_language(lang)
    return _LANG_CACHE[lang]


def _tree_sitter_mask(code: str, lang: str):
    """用 AST 节点类型精确判定注释/字符串/标识符/关键字。返回 MaskResult 或 None（不可用）。"""
    if not code.isascii():
        return None  # 多字节偏移对齐复杂，退回 regex
    try:
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        import tree_sitter
        import tree_sitter_languages  # 确保 binding 可用
        L = _get_language(lang)
        global _PARSER
        if _PARSER is None:
            _PARSER = tree_sitter.Parser()
        _PARSER.set_language(L)
    except Exception:
        return None

    data = code.encode("utf-8")
    tree = _PARSER.parse(data)
    n = len(code)
    weights = [W_BOILERPLATE] * n
    classes = ["boilerplate"] * n
    kw = KEYWORDS.get(lang, set())

    def fill(s, e, w, cl):
        for i in range(s, min(e, n)):
            weights[i] = w
            classes[i] = cl

    def visit(node):
        t = node.type
        s, e = node.start_byte, node.end_byte
        if node.child_count == 0:                     # 叶子节点
            text = data[s:e].decode("utf-8", "ignore")
            if "comment" in t:
                fill(s, e, W_COMMENT, "comment")
            elif "string" in t or t.endswith("_string") or t == "string_literal":
                fill(s, e, W_STRING, "string")
            elif text in kw or t.endswith("_keyword"):
                # 关键字优先于 identifier 判定（python 的 def/return 等是 identifier 节点）
                fill(s, e, W_BOILERPLATE, "keyword")
            elif t == "identifier" or t.endswith("_identifier"):
                Ln = len(text)
                if Ln >= LONG_IDENT_THRESHOLD:
                    fill(s, e, W_LONG_IDENT, "long_ident")
                elif Ln <= 2:
                    fill(s, e, W_BOILERPLATE, "short_ident")
                else:
                    fill(s, e, W_STD_IDENT, "std_ident")
            else:
                fill(s, e, W_BOILERPLATE, "boilerplate")
        else:
            for c in node.children:
                visit(c)

    visit(tree.root_node)
    # 心理标签 TODO/FIXME（可能在注释外单独成行）
    for m in _TAG_RE.finditer(code):
        for i in range(m.start(), min(m.end(), n)):
            weights[i] = W_TAG
            classes[i] = "tag"
    # 叠加 regex 字符串检测：补全 AST 在 go/rust 漏掉的字符串区域。
    # （tree_sitter_languages 1.10.2 的 go/rust grammar 与 binding 0.21.3 存在 ABI 漂移，
    #  会把字符串解析成退化的匿名 '"' token、丢失 string 节点；python/java/ruby 正常。
    #  仅对 AST 仍标为 boilerplate/identifier 的字符升级，避免覆盖已正确的 AST 判定。）
    for m in _STRING_RE.finditer(code):
        for i in range(m.start(), min(m.end(), n)):
            if classes[i] in ("boilerplate", "std_ident", "short_ident"):
                weights[i] = W_STRING
                classes[i] = "string"
    return MaskResult(code, weights, classes, used_tree_sitter=True)


# ----------------------------------------------------------------------------
# 2) regex 回退（无 tree-sitter / 非 ASCII 时）
# ----------------------------------------------------------------------------
def _regex_mask(code: str, lang: str) -> MaskResult:
    """回退：基于 regex 的启发式掩码，覆盖 Table 1 的主要类别。"""
    n = len(code)
    weights = [W_BOILERPLATE] * n
    classes = ["boilerplate"] * n
    kw = KEYWORDS.get(lang, set())

    # 1) 注释区间（行 + 块）
    comment_spans = []
    lc = LINE_COMMENT.get(lang)
    if lc:
        for m in re.finditer(re.escape(lc) + r".*", code):
            comment_spans.append((m.start(), m.end()))
    for a, b in BLOCK_COMMENT.get(lang, []):
        for m in re.finditer(re.escape(a) + r".*?" + re.escape(b), code, re.DOTALL):
            comment_spans.append((m.start(), m.end()))
    for s, e in comment_spans:
        for i in range(s, min(e, n)):
            weights[i] = W_COMMENT
            classes[i] = "comment"

    # 2) 字符串字面量
    for m in _STRING_RE.finditer(code):
        for i in range(m.start(), min(m.end(), n)):
            if classes[i] == "boilerplate":  # 注释优先
                weights[i] = W_STRING
                classes[i] = "string"

    # 3) 标识符（长/标准）+ 关键字
    for m in _IDENT_RE.finditer(code):
        s, e = m.start(), m.end()
        if classes[s] != "boilerplate":
            continue  # 已被注释/字符串覆盖
        tok = m.group(0)
        if tok in kw:
            weights[s] = W_BOILERPLATE
            classes[s] = "keyword"
        elif len(tok) >= LONG_IDENT_THRESHOLD:
            for i in range(s, e):
                weights[i] = W_LONG_IDENT
                classes[i] = "long_ident"
        else:
            if len(tok) <= 2:
                for i in range(s, e):
                    weights[i] = W_BOILERPLATE
                    classes[i] = "short_ident"
            else:
                for i in range(s, e):
                    weights[i] = W_STD_IDENT
                    classes[i] = "std_ident"

    # 4) 心理标签 TODO/FIXME
    for m in _TAG_RE.finditer(code):
        for i in range(m.start(), min(m.end(), n)):
            weights[i] = W_TAG
            classes[i] = "tag"

    # 5) lint 近似：行尾空白 / tab 与 space 混用 -> 该字符标 5.0
    for line in code.splitlines(keepends=True):
        start = code.find(line)
        if start < 0:
            continue
        if re.search(r"[ \t]+$", line):
            for i in range(start, start + len(line)):
                if i < n and classes[i] == "boilerplate":
                    weights[i] = W_LINT
                    classes[i] = "lint"
        if "\t" in line and "    " in line:
            for i in range(start, start + len(line)):
                if i < n and classes[i] == "boilerplate":
                    weights[i] = W_LINT
                    classes[i] = "lint"

    return MaskResult(code, weights, classes, used_tree_sitter=False)


def build_weight_mask(code: str, lang: str) -> MaskResult:
    """构建字符级权重掩码。优先 tree-sitter 精确实现，缺失/非 ASCII 则 regex 回退。

    返回的 weights 与 code 逐字符对齐，可直接用于：
      - 加权池化 hidden states（SERSEM 信号 B）
      - 乘以 logit Z-score（SERSEM 信号 C）
    """
    ts = _tree_sitter_mask(code, lang)
    if ts is not None:
        return ts
    return _regex_mask(code, lang)


def summarize(mask: MaskResult) -> dict:
    """统计各权重类别的字符数（用于本地验证掩码是否合理）。"""
    from collections import Counter
    c = Counter(mask.char_classes)
    total = len(mask.weights)
    mean_w = sum(mask.weights) / total if total else 0.0
    return {
        "lang": None,
        "n_chars": total,
        "class_counts": dict(c),
        "mean_weight": round(mean_w, 4),
        "used_tree_sitter": mask.used_tree_sitter,
    }


if __name__ == "__main__":
    sample = '''# compute the fibonacci sequence lazily
def compute_fibonacci_sequence(max_count):
    """Return a list of fibonacci numbers up to max_count."""
    result_list = []
    a, b = 0, 1
    while len(result_list) < max_count:
        result_list.append(b)
        a, b = b, a + b  # TODO: add overflow guard for very large max_count
    return result_list

def main():
    print(compute_fibonacci_sequence(10))
'''
    m = build_weight_mask(sample, "python")
    s = summarize(m)
    print("=== Weight mask summary ===")
    print(s)
    high = [(i, m.code[i], m.weights[i], m.char_classes[i])
            for i in range(len(m.weights)) if m.weights[i] >= W_LONG_IDENT][:12]
    print("\nSample high-weight chars (>=3.0):")
    for i, ch, w, cl in high:
        print(f"  pos={i:3d} char={ch!r:6} w={w:5.1f} {cl}")
