"""Multi-language symbol, import, and entry-point extraction."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from archguide.scanner import ScannedFile

MAX_IMPORTS_PER_FILE = 20
MAX_DOC_LEN = 90
MAX_SYMBOLS_PER_FILE = 60


@dataclass(frozen=True)
class SymbolInfo:
    """Extracted symbol definition (class, function, interface, method, etc.)."""

    kind: str
    name: str
    signature: str = ""
    line: int = 0
    doc: str = ""
    decorators: tuple[str, ...] = ()
    children: tuple[SymbolInfo, ...] = ()


@dataclass
class FileSymbols:
    """Structured summary of a single source or manifest file."""

    rel_path: str
    language: str
    line_count: int
    module_doc: str = ""
    entry_points: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    symbols: list[SymbolInfo] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.module_doc or self.entry_points or self.imports or self.symbols)


def _clean_doc_line(raw: str | None) -> str:
    """Return a compact single-line summary from a docstring or comment."""
    if not raw:
        return ""
    for line in raw.splitlines():
        stripped = line.strip().lstrip("*#/ ").strip()
        if stripped and not stripped.startswith("@"):
            if len(stripped) > MAX_DOC_LEN:
                return stripped[: MAX_DOC_LEN - 3].rstrip() + "..."
            return stripped
    return ""


def _dedup_preserve(items: list[str], limit: int = MAX_IMPORTS_PER_FILE) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= limit:
                break
    return out


def _strip_c_comments_and_strings(text: str) -> tuple[str, dict[int, str]]:
    """Strip C-style comments/string bodies while preserving line numbers and JSDoc summaries.

    Returns (masked_code, doc_by_end_line) where `doc_by_end_line` maps the 1-based line
    immediately following a `/** ... */` or `///` block to its first summary line.
    """
    out: list[str] = []
    doc_by_end_line: dict[int, str] = {}
    i = 0
    n = len(text)
    line = 1
    pending_doc = ""
    pending_doc_line = 0

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if ch == "\n":
            out.append("\n")
            line += 1
            i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            if end == -1:
                end = n
            else:
                end += 2
            block = text[i:end]
            if block.startswith("/**"):
                pending_doc = _clean_doc_line(block[3:-2] if block.endswith("*/") else block[3:])
                pending_doc_line = line + block.count("\n")
            for c in block:
                if c == "\n":
                    out.append("\n")
                    line += 1
                else:
                    out.append(" ")
            if pending_doc:
                doc_by_end_line[pending_doc_line + 1] = pending_doc
                doc_by_end_line[pending_doc_line] = pending_doc
            i = end
            continue

        # Line comment // ...
        if ch == "/" and nxt == "/":
            end = text.find("\n", i)
            if end == -1:
                end = n
            comment_body = text[i + 2 : end]
            if comment_body.startswith("/"):
                doc_line = _clean_doc_line(comment_body[1:])
                if doc_line:
                    doc_by_end_line[line + 1] = doc_line
            out.append(" " * (end - i))
            i = end
            continue

        # String / template literal
        if ch in ('"', "'", "`"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                sc = text[i]
                if sc == "\\" and i + 1 < n:
                    if text[i + 1] == "\n":
                        out.append("\n")
                        line += 1
                    else:
                        out.append("  ")
                    i += 2
                    continue
                if sc == quote:
                    out.append(quote)
                    i += 1
                    break
                if sc == "\n":
                    out.append("\n")
                    line += 1
                    if quote != "`":
                        i += 1
                        break
                else:
                    out.append(" ")
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out), doc_by_end_line


def _format_py_args(args: ast.arguments) -> str:
    parts: list[str] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(pos_args) - len(args.defaults)
    for idx, arg in enumerate(pos_args):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {ast.unparse(arg.annotation)}"
        d_idx = idx - defaults_offset
        if d_idx >= 0:
            default_src = ast.unparse(args.defaults[d_idx])
            if len(default_src) > 20:
                default_src = "..."
            piece += f"={default_src}"
        parts.append(piece)
        if idx + 1 == len(args.posonlyargs) and args.posonlyargs:
            parts.append("/")
    if args.vararg:
        piece = f"*{args.vararg.arg}"
        if args.vararg.annotation:
            piece += f": {ast.unparse(args.vararg.annotation)}"
        parts.append(piece)
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            default_src = ast.unparse(default)
            if len(default_src) > 20:
                default_src = "..."
            piece += f"={default_src}"
        parts.append(piece)
    if args.kwarg:
        piece = f"**{args.kwarg.arg}"
        if args.kwarg.annotation:
            piece += f": {ast.unparse(args.kwarg.annotation)}"
        parts.append(piece)
    return ", ".join(parts)


def _format_py_func(node: ast.FunctionDef | ast.AsyncFunctionDef, kind: str) -> SymbolInfo:
    decorators = tuple(f"@{ast.unparse(d)}" for d in node.decorator_list[:4])
    sig = f"({_format_py_args(node.args)})"
    if node.returns is not None:
        sig += f" -> {ast.unparse(node.returns)}"
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return SymbolInfo(
        kind=f"{prefix}{kind}",
        name=node.name,
        signature=sig,
        line=node.lineno,
        doc=_clean_doc_line(ast.get_docstring(node, clean=True)),
        decorators=decorators,
    )


def _is_entry_decorator(dec: str) -> bool:
    lowered = dec.lower()
    return any(
        kw in lowered
        for kw in (".route(", ".get(", ".post(", ".put(", ".delete(", ".patch(", ".command", "entrypoint")
    )


def _extract_python(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    try:
        tree = ast.parse(sf.content)
    except SyntaxError:
        return _extract_regex_fallback(sf, fs)

    fs.module_doc = _clean_doc_line(ast.get_docstring(tree, clean=True))
    imports: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            dots = "." * node.level
            mod = node.module or ""
            imports.append(f"{dots}{mod}" if (dots or mod) else ".")
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            decorators = tuple(f"@{ast.unparse(d)}" for d in node.decorator_list[:4])
            methods: list[SymbolInfo] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("_") and item.name not in {"__init__", "__call__", "__aenter__", "__enter__"}:
                        continue
                    methods.append(_format_py_func(item, "method"))
            fs.symbols.append(
                SymbolInfo(
                    kind="class",
                    name=node.name,
                    signature=f"({bases})" if bases else "",
                    line=node.lineno,
                    doc=_clean_doc_line(ast.get_docstring(node, clean=True)),
                    decorators=decorators,
                    children=tuple(methods[:20]),
                )
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sym = _format_py_func(node, "def")
            fs.symbols.append(sym)
            for dec in sym.decorators:
                if _is_entry_decorator(dec):
                    fs.entry_points.append(f"{dec} {node.name}")
            if node.name == "main":
                fs.entry_points.append("def main()")
        elif isinstance(node, ast.If):
            try:
                test_src = ast.unparse(node.test)
            except Exception:
                test_src = ""
            if "__name__" in test_src and "__main__" in test_src:
                fs.entry_points.append('if __name__ == "__main__"')
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and (
                    (target.id.isupper() and not target.id.startswith("_"))
                    or target.id in {"app", "router", "cli", "__all__"}
                ):
                    fs.symbols.append(SymbolInfo(kind="const", name=target.id, line=node.lineno))

        if len(fs.symbols) >= MAX_SYMBOLS_PER_FILE:
            break

    fs.imports = _dedup_preserve(imports)
    fs.entry_points = _dedup_preserve(fs.entry_points, limit=10)
    return fs


_TS_IMPORT_RE = re.compile(r"""(?:^|\n)\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]""", re.MULTILINE)
_TS_REQUIRE_RE = re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)""")
_TS_CLASS_RE = re.compile(
    r"""^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)(?:\s*<[^>]+>)?(?:\s+extends\s+([^\s{]+))?(?:\s+implements\s+([^{]+))?""",
    re.MULTILINE,
)
_TS_IFACE_RE = re.compile(
    r"""^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)(?:\s*<[^>]+>)?(?:\s+extends\s+([^{]+))?""",
    re.MULTILINE,
)
_TS_TYPE_ENUM_RE = re.compile(
    r"""^\s*(?:export\s+)?(type|enum)\s+([A-Za-z_$][\w$]*)(?:\s*<[^>]+>)?""",
    re.MULTILINE,
)
_TS_FUNC_RE = re.compile(
    r"""^\s*(?:export\s+(?:default\s+)?)?(?:(async)\s+)?function\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]+>)?\(([^)]*)\)(?:\s*:\s*([^\n{;]+))?""",
    re.MULTILINE,
)
_TS_ARROW_RE = re.compile(
    r"""^\s*export\s+(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::\s*[^=]+)?=\s*(?:(async)\s+)?\(([^)]*)\)(?:\s*:\s*([^\n{]+?))?\s*=>""",
    re.MULTILINE,
)
_TS_ENTRY_RE = re.compile(
    r"""\b(app\.(?:get|post|put|delete|patch|use|listen)|router\.(?:get|post|put|delete|patch)|createServer|createRoot|hydrateRoot)\s*\(""",
)


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _extract_ts_js(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    imports = _TS_IMPORT_RE.findall(sf.content) + _TS_REQUIRE_RE.findall(sf.content)
    fs.imports = _dedup_preserve(imports)

    masked, docs = _strip_c_comments_and_strings(sf.content)
    collected: list[SymbolInfo] = []

    for m in _TS_CLASS_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        sig_parts = []
        if m.group(2):
            sig_parts.append(f"extends {m.group(2).strip()}")
        if m.group(3):
            sig_parts.append(f"implements {m.group(3).strip()}")
        collected.append(
            SymbolInfo(
                kind="class",
                name=m.group(1),
                signature=(" " + " ".join(sig_parts)) if sig_parts else "",
                line=ln,
                doc=docs.get(ln, ""),
            )
        )

    for m in _TS_IFACE_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        ext = f" extends {m.group(2).strip()}" if m.group(2) else ""
        collected.append(SymbolInfo(kind="interface", name=m.group(1), signature=ext, line=ln, doc=docs.get(ln, "")))

    for m in _TS_TYPE_ENUM_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind=m.group(1), name=m.group(2), line=ln, doc=docs.get(ln, "")))

    for m in _TS_FUNC_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        kind = "async function" if m.group(1) else "function"
        ret = f": {m.group(4).strip()}" if m.group(4) else ""
        sig = f"({m.group(3).strip()}){ret}"
        collected.append(SymbolInfo(kind=kind, name=m.group(2), signature=sig, line=ln, doc=docs.get(ln, "")))

    for m in _TS_ARROW_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        kind = "async const" if m.group(2) else "const"
        ret = f": {m.group(4).strip()}" if m.group(4) else ""
        sig = f"({m.group(3).strip()}){ret} => ..."
        collected.append(SymbolInfo(kind=kind, name=m.group(1), signature=sig, line=ln, doc=docs.get(ln, "")))

    for m in _TS_ENTRY_RE.finditer(masked):
        fs.entry_points.append(m.group(1))
    if re.search(r"\bexport\s+default\s+", masked):
        fs.entry_points.append("export default")

    collected.sort(key=lambda s: s.line)
    fs.symbols = collected[:MAX_SYMBOLS_PER_FILE]
    fs.entry_points = _dedup_preserve(fs.entry_points, limit=10)
    return fs


_GO_IMPORT_RE = re.compile(r'^\s*"([^"]+)"', re.MULTILINE)
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(struct|interface)\b", re.MULTILINE)
_GO_FUNC_RE = re.compile(
    r"^\s*func\s*(?:\(([^)]*)\)\s*)?([A-Za-z_]\w*)\s*\(([^)]*)\)\s*([^\n{]*)",
    re.MULTILINE,
)


def _extract_go(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    masked, docs = _strip_c_comments_and_strings(sf.content)
    fs.imports = _dedup_preserve(_GO_IMPORT_RE.findall(sf.content))

    collected: list[SymbolInfo] = []
    for m in _GO_TYPE_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind=m.group(2), name=m.group(1), line=ln, doc=docs.get(ln, "")))

    for m in _GO_FUNC_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        recv = f" ({m.group(1).strip()})" if m.group(1) else ""
        ret = f" {m.group(4).strip()}" if m.group(4).strip() else ""
        sig = f"{recv}({m.group(3).strip()}){ret}"
        name = m.group(2)
        collected.append(SymbolInfo(kind="func", name=name, signature=sig, line=ln, doc=docs.get(ln, "")))
        if name == "main" and not m.group(1):
            fs.entry_points.append("func main()")

    collected.sort(key=lambda s: s.line)
    fs.symbols = collected[:MAX_SYMBOLS_PER_FILE]
    return fs


_RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([^;]+);", re.MULTILINE)
_RUST_MOD_RE = re.compile(r"^\s*(?:pub\s+)?mod\s+([A-Za-z_]\w*)\s*[;{]", re.MULTILINE)
_RUST_TYPE_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_]\w*)",
    re.MULTILINE,
)
_RUST_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(async)\s+)?fn\s+([A-Za-z_]\w*)\s*(?:<[^>]+>)?\(([^)]*)\)(?:\s*->\s*([^\n{]+))?",
    re.MULTILINE,
)


def _extract_rust(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    masked, docs = _strip_c_comments_and_strings(sf.content)
    fs.imports = _dedup_preserve(_RUST_USE_RE.findall(masked))

    collected: list[SymbolInfo] = []
    for m in _RUST_MOD_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind="mod", name=m.group(1), line=ln))
    for m in _RUST_TYPE_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind=m.group(1), name=m.group(2), line=ln, doc=docs.get(ln, "")))
    for m in _RUST_FN_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        kind = "async fn" if m.group(1) else "fn"
        ret = f" -> {m.group(4).strip()}" if m.group(4) else ""
        sig = f"({m.group(3).strip()}){ret}"
        name = m.group(2)
        collected.append(SymbolInfo(kind=kind, name=name, signature=sig, line=ln, doc=docs.get(ln, "")))
        if name == "main":
            fs.entry_points.append("fn main()")

    collected.sort(key=lambda s: s.line)
    fs.symbols = collected[:MAX_SYMBOLS_PER_FILE]
    return fs


_JVM_IMPORT_RE = re.compile(r"^\s*(?:import|using)\s+([^;\n]+);?", re.MULTILINE)
_JVM_TYPE_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|abstract|final|sealed|static|data|open)\s+)*(class|interface|enum|record|struct|object)\s+([A-Za-z_]\w*)",
    re.MULTILINE,
)
_JVM_FUN_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|static|override|suspend|async|final|virtual)\s+)+([A-Za-z_][\w<>, ?\[\]]*\s+)?([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:\{|=>|;|:)",
    re.MULTILINE,
)


def _extract_jvm_cs(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    masked, docs = _strip_c_comments_and_strings(sf.content)
    fs.imports = _dedup_preserve(_JVM_IMPORT_RE.findall(masked))

    collected: list[SymbolInfo] = []
    for m in _JVM_TYPE_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind=m.group(1), name=m.group(2), line=ln, doc=docs.get(ln, "")))

    for m in _JVM_FUN_RE.finditer(masked):
        name = m.group(2)
        if name in {"if", "for", "while", "switch", "catch"}:
            continue
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind="fn", name=name, signature=f"({m.group(3).strip()})", line=ln))
        if name.lower() == "main":
            fs.entry_points.append(f"{name}()")

    collected.sort(key=lambda s: s.line)
    fs.symbols = collected[:MAX_SYMBOLS_PER_FILE]
    return fs


_C_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]', re.MULTILINE)
_C_TYPE_RE = re.compile(r"^\s*(?:typedef\s+)?(class|struct|enum|namespace)\s+([A-Za-z_]\w*)", re.MULTILINE)
_C_FUNC_RE = re.compile(
    r"^[A-Za-z_][\w:*&<>\s]*?\b([A-Za-z_]\w*)\s*\(([^;{}()]*)\)\s*(?:const\s*)?\{",
    re.MULTILINE,
)


def _extract_c_cpp(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    masked, docs = _strip_c_comments_and_strings(sf.content)
    fs.imports = _dedup_preserve(_C_INCLUDE_RE.findall(sf.content))

    collected: list[SymbolInfo] = []
    for m in _C_TYPE_RE.finditer(masked):
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind=m.group(1), name=m.group(2), line=ln, doc=docs.get(ln, "")))
    for m in _C_FUNC_RE.finditer(masked):
        name = m.group(1)
        if name in {"if", "for", "while", "switch", "catch"}:
            continue
        ln = _line_of_offset(masked, m.start())
        collected.append(SymbolInfo(kind="fn", name=name, signature=f"({m.group(2).strip()})", line=ln))
        if name == "main":
            fs.entry_points.append("main()")

    collected.sort(key=lambda s: s.line)
    fs.symbols = collected[:MAX_SYMBOLS_PER_FILE]
    return fs


def _extract_regex_fallback(sf: ScannedFile, fs: FileSymbols | None = None) -> FileSymbols:
    target = fs or FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    for idx, line in enumerate(sf.content.splitlines(), start=1):
        m = re.match(r"^\s*(?:export\s+)?(?:class|def|function|fn|func|sub)\s+([A-Za-z_]\w*)", line)
        if m:
            target.symbols.append(SymbolInfo(kind="symbol", name=m.group(1), line=idx))
            if len(target.symbols) >= MAX_SYMBOLS_PER_FILE:
                break
    return target


def _extract_markdown(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    in_fence = False
    for idx, line in enumerate(sf.content.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("# ") or stripped.startswith("## "):
            heading = stripped.lstrip("#").strip()
            fs.symbols.append(SymbolInfo(kind="heading", name=heading, line=idx))
            if len(fs.symbols) >= 15:
                break
    return fs


def _extract_manifest(sf: ScannedFile) -> FileSymbols:
    fs = FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)
    lower = Path(sf.rel_path).name.lower()

    if lower == "package.json":
        try:
            data = json.loads(sf.content)
        except json.JSONDecodeError:
            return fs
        if isinstance(data, dict):
            name = data.get("name")
            if name:
                fs.module_doc = f"npm package `{name}`"
            if data.get("main"):
                fs.entry_points.append(f"main: {data['main']}")
            bin_field = data.get("bin")
            if isinstance(bin_field, str):
                fs.entry_points.append(f"bin: {bin_field}")
            elif isinstance(bin_field, dict):
                for cmd, target in list(bin_field.items())[:8]:
                    fs.entry_points.append(f"bin `{cmd}` -> {target}")
            scripts = data.get("scripts")
            if isinstance(scripts, dict):
                for sname, scmd in list(scripts.items())[:12]:
                    fs.symbols.append(SymbolInfo(kind="script", name=sname, signature=f": {str(scmd)[:60]}"))
            deps = list((data.get("dependencies") or {}).keys())[:MAX_IMPORTS_PER_FILE]
            fs.imports = [str(d) for d in deps]
        return fs

    if lower == "pyproject.toml":
        try:
            data = tomllib.loads(sf.content)
        except tomllib.TOMLDecodeError:
            return fs
        project = data.get("project") if isinstance(data, dict) else None
        if isinstance(project, dict):
            if project.get("name"):
                fs.module_doc = f"Python package `{project['name']}`"
            scripts = project.get("scripts")
            if isinstance(scripts, dict):
                for cmd, target in list(scripts.items())[:10]:
                    fs.entry_points.append(f"script `{cmd}` -> {target}")
                    fs.symbols.append(SymbolInfo(kind="script", name=cmd, signature=f" = {target}"))
            deps = project.get("dependencies")
            if isinstance(deps, list):
                fs.imports = [str(d).split()[0] for d in deps[:MAX_IMPORTS_PER_FILE]]
        return fs

    if lower == "cargo.toml":
        try:
            data = tomllib.loads(sf.content)
        except tomllib.TOMLDecodeError:
            return fs
        pkg = data.get("package") if isinstance(data, dict) else None
        if isinstance(pkg, dict) and pkg.get("name"):
            fs.module_doc = f"Rust crate `{pkg['name']}`"
        bins = data.get("bin") if isinstance(data, dict) else None
        if isinstance(bins, list):
            for entry in bins[:8]:
                if isinstance(entry, dict) and entry.get("name"):
                    fs.entry_points.append(f"bin `{entry['name']}`")
        deps = data.get("dependencies") if isinstance(data, dict) else None
        if isinstance(deps, dict):
            fs.imports = list(deps.keys())[:MAX_IMPORTS_PER_FILE]
        return fs

    if lower == "go.mod":
        for line in sf.content.splitlines():
            stripped = line.strip()
            if stripped.startswith("module "):
                fs.module_doc = f"Go module `{stripped[7:].strip()}`"
            elif stripped and not stripped.startswith(("go ", "require", ")", "//")):
                fs.imports.append(stripped.split()[0])
        fs.imports = _dedup_preserve(fs.imports)
        return fs

    if lower.startswith("dockerfile"):
        for idx, line in enumerate(sf.content.splitlines(), start=1):
            upper = line.strip().upper()
            if upper.startswith(("ENTRYPOINT ", "CMD ")):
                fs.entry_points.append(line.strip())
                fs.symbols.append(SymbolInfo(kind="directive", name=upper.split()[0], signature=f": {line.strip()}", line=idx))
        return fs

    if lower == "makefile":
        for idx, line in enumerate(sf.content.splitlines(), start=1):
            m = re.match(r"^([A-Za-z0-9_.-]+)\s*:(?!=)", line)
            if m and not m.group(1).startswith("."):
                fs.symbols.append(SymbolInfo(kind="target", name=m.group(1), line=idx))
                if len(fs.symbols) >= 20:
                    break
        return fs

    return fs


def extract_file_symbols(sf: ScannedFile) -> FileSymbols:
    """Extract language-aware symbols, imports, and entry-point markers for a file."""
    if sf.is_manifest:
        return _extract_manifest(sf)

    lang = sf.language
    if lang == "python":
        return _extract_python(sf)
    if lang in {"typescript", "tsx", "javascript", "jsx"}:
        return _extract_ts_js(sf)
    if lang == "go":
        return _extract_go(sf)
    if lang == "rust":
        return _extract_rust(sf)
    if lang in {"java", "kotlin", "csharp"}:
        return _extract_jvm_cs(sf)
    if lang in {"c", "cpp"}:
        return _extract_c_cpp(sf)
    if lang == "markdown":
        return _extract_markdown(sf)
    if lang in {"ruby", "php", "shell", "powershell", "swift"}:
        return _extract_regex_fallback(sf)
    return FileSymbols(rel_path=sf.rel_path, language=sf.language, line_count=sf.line_count)


def format_file_symbols(fs: FileSymbols) -> str:
    """Render a compact, token-efficient symbol summary block for one file."""
    badges = [f"{fs.line_count}L", fs.language]
    if fs.entry_points:
        badges.append("ENTRY POINT")
    lines = [f"### {fs.rel_path} ({', '.join(badges)})"]

    if fs.module_doc:
        lines.append(f"summary: {fs.module_doc}")
    if fs.entry_points:
        lines.append(f"entry_points: {', '.join(fs.entry_points)}")
    if fs.imports:
        lines.append(f"imports: {', '.join(fs.imports)}")

    for sym in fs.symbols:
        dec_prefix = f"{' '.join(sym.decorators)} " if sym.decorators else ""
        doc_suffix = f"  # {sym.doc}" if sym.doc else ""
        lines.append(f"- {dec_prefix}{sym.kind} {sym.name}{sym.signature}{doc_suffix}")
        for child in sym.children:
            c_dec = f"{' '.join(child.decorators)} " if child.decorators else ""
            c_doc = f"  # {child.doc}" if child.doc else ""
            lines.append(f"  - {c_dec}{child.kind} {child.name}{child.signature}{c_doc}")

    return "\n".join(lines)
