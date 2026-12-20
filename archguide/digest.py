"""Builds the compact file-tree, symbol summary, and LLM prompt digest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from archguide.scanner import ScanResult, ScannedFile, SkippedFile
from archguide.symbols import FileSymbols, extract_file_symbols, format_file_symbols
from archguide.tokens import TokenCounter, estimate_tokens_local

ContextMode = Literal["full", "symbols"]

SYSTEM_PROMPT = """You are an expert software architect writing a crisp, accurate `ARCHITECTURE.md` onboarding guide for engineers joining this repository.

Produce well-structured Markdown covering these sections:
1. **Overview & Tech Stack**: High-level purpose, runtime/language stack, and key external dependencies.
2. **Entry Points**: Every concrete entry point (CLI commands, HTTP/API routes, servers, workers, scripts, build targets) with exact file paths and symbol names.
3. **Key Modules & Responsibilities**: Clear breakdown of the core directories, modules, classes/functions, and public interfaces.
4. **End-to-End Data Flow**: Trace how inputs/requests flow through modules, state/storage, external services, and outputs. Include a concise Mermaid flowchart (`flowchart TD` or `sequenceDiagram`) if helpful.
5. **Configuration & External Integrations**: Environment variables, config files, schemas, and external APIs/services.
6. **Development & Testing Layout**: How tests, builds, and local runs are structured.

Grounding rules:
- Cite ONLY file paths, symbol names, endpoints, config keys, and behavior directly observed in the repository context below.
- Do NOT invent files, classes, functions, or commands not present in the context.
- If specific directories were excluded during scanning, note any resulting visibility gaps honestly."""


@dataclass(frozen=True)
class FileDigestMetrics:
    """Tracks token contribution per scanned file for directory breakdown."""

    rel_path: str
    top_dir: str
    all_dirs: tuple[str, ...]
    symbol_tokens: int
    source_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.symbol_tokens + self.source_tokens


@dataclass
class RepoDigest:
    """Complete repository digest and chat payload ready for preflight & generation."""

    repo_name: str
    context_mode: ContextMode
    compact_tree: str
    symbol_summary: str
    source_context: str
    system_prompt: str
    user_prompt: str
    messages: list[dict[str, str]]
    file_metrics: list[FileDigestMetrics]
    entry_point_highlights: list[str]
    section_tokens: dict[str, int]
    scanned_file_count: int
    skipped_file_count: int
    excluded_dirs: list[str]


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes}B"
    return f"{size_bytes / 1024:.1f}KB"


def build_compact_tree(scan: ScanResult) -> str:
    """Render a deterministic ASCII/box-drawing tree for scanned and skipped files."""
    # Tree dict maps segment -> dict (subdir) or leaf annotation string.
    root_node: dict[str, object] = {}

    def insert(rel_path: str, label: str) -> None:
        parts = rel_path.split("/")
        curr = root_node
        for part in parts[:-1]:
            nxt = curr.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                curr[part] = nxt
            curr = nxt
        curr[parts[-1]] = label

    for sf in scan.files:
        insert(sf.rel_path, f"{sf.rel_path.rsplit('/', 1)[-1]} ({sf.line_count}L)")
    for sk in scan.skipped_files:
        insert(sk.rel_path, f"{sk.rel_path.rsplit('/', 1)[-1]} [{sk.reason}, {_format_size(sk.size_bytes)}]")

    lines: list[str] = [f"{scan.root.name}/"]

    def render(node: dict[str, object], prefix: str) -> None:
        # Sort directories before files, alphabetically within each group.
        keys = sorted(node.keys(), key=lambda k: (0 if isinstance(node[k], dict) else 1, k.lower()))
        for idx, key in enumerate(keys):
            is_last = idx == len(keys) - 1
            connector = "└── " if is_last else "├── "
            child = node[key]
            if isinstance(child, dict):
                lines.append(f"{prefix}{connector}{key}/")
                next_prefix = f"{prefix}{'    ' if is_last else '│   '}"
                render(child, next_prefix)
            else:
                lines.append(f"{prefix}{connector}{child}")

    render(root_node, "")
    return "\n".join(lines)


def _ancestor_dirs(rel_path: str) -> tuple[str, ...]:
    parts = rel_path.split("/")
    if len(parts) <= 1:
        return (".",)
    dirs: list[str] = []
    for i in range(1, len(parts)):
        dirs.append("/".join(parts[:i]))
    return tuple(dirs)


def build_repo_digest(
    scan: ScanResult,
    context_mode: ContextMode = "full",
    counter: TokenCounter | None = None,
) -> RepoDigest:
    """Build compact tree, symbol summary, optional source context, and LLM messages."""
    count_fn = counter.count if counter is not None else estimate_tokens_local
    compact_tree = build_compact_tree(scan)

    extracted: list[tuple[ScannedFile, FileSymbols, str]] = []
    entry_highlights: list[str] = []

    for sf in scan.files:
        fs = extract_file_symbols(sf)
        if fs.entry_points:
            entry_highlights.append(f"- `{sf.rel_path}`: {', '.join(fs.entry_points)}")
        block = "" if fs.is_empty else format_file_symbols(fs)
        extracted.append((sf, fs, block))

    summary_blocks = [block for _, _, block in extracted if block]
    if entry_highlights:
        highlights_header = "### Detected Entry Points & Manifests\n" + "\n".join(entry_highlights)
        symbol_summary = highlights_header + ("\n\n" + "\n\n".join(summary_blocks) if summary_blocks else "")
    else:
        symbol_summary = "\n\n".join(summary_blocks) if summary_blocks else "(no extractable symbols)"

    source_chunks: list[str] = []
    file_metrics: list[FileDigestMetrics] = []

    for sf, _, block in extracted:
        sym_toks = count_fn(block) if block else 0
        src_block = ""
        src_toks = 0
        if context_mode == "full":
            src_block = f"--- FILE: {sf.rel_path} ({sf.language}, {sf.line_count} lines) ---\n{sf.content}"
            src_toks = count_fn(src_block)
            source_chunks.append(src_block)

        top_dir = sf.rel_path.split("/", 1)[0] if "/" in sf.rel_path else "."
        file_metrics.append(
            FileDigestMetrics(
                rel_path=sf.rel_path,
                top_dir=top_dir,
                all_dirs=_ancestor_dirs(sf.rel_path),
                symbol_tokens=sym_toks,
                source_tokens=src_toks,
            )
        )

    source_context = "\n\n".join(source_chunks)

    meta_lines = [
        f"Repository: `{scan.root.name}`",
        f"Scanned text files: {len(scan.files)}",
        f"Skipped files (binary/lockfile/sensitive/oversized): {len(scan.skipped_files)}",
        f"Gitignored entries skipped: {scan.ignored_count}",
        f"Context mode: {context_mode}",
    ]
    if scan.excluded_dirs:
        meta_lines.append(f"Excluded directories: {', '.join(scan.excluded_dirs)}")

    prompt_parts = [
        "\n".join(meta_lines),
        "## Compact File Tree\n```text\n" + compact_tree + "\n```",
        "## Symbol & Dependency Summary\n" + symbol_summary,
    ]
    if context_mode == "full" and source_context:
        prompt_parts.append("## Source Files\n" + source_context)

    user_prompt = "\n\n".join(prompt_parts)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    section_tokens = {
        "system_prompt": count_fn(SYSTEM_PROMPT),
        "file_tree": count_fn(compact_tree),
        "symbol_summary": count_fn(symbol_summary),
        "source_files": count_fn(source_context) if source_context else 0,
    }

    return RepoDigest(
        repo_name=scan.root.name,
        context_mode=context_mode,
        compact_tree=compact_tree,
        symbol_summary=symbol_summary,
        source_context=source_context,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        messages=messages,
        file_metrics=file_metrics,
        entry_point_highlights=entry_highlights,
        section_tokens=section_tokens,
        scanned_file_count=len(scan.files),
        skipped_file_count=len(scan.skipped_files),
        excluded_dirs=list(scan.excluded_dirs),
    )
