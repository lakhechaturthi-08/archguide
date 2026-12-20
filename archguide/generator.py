"""End-to-end orchestration for scanning, token preflight, and ARCHITECTURE.md generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TextIO

from archguide.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    LONG_CONTEXT_THRESHOLD,
)
from archguide.digest import ContextMode, RepoDigest, build_repo_digest
from archguide.scanner import ScanResult, scan_repository
from archguide.tokens import (
    PreflightReport,
    PreflightStatus,
    evaluate_preflight,
    format_preflight_report,
)
from archguide.xai_client import ChatCompletionResult, EndpointKind, XAIClient


@dataclass
class RunOptions:
    """Configuration options for running the architecture guide generator."""

    repo_path: Path
    output_path: Path | None = None
    exclude_dirs: list[str] = field(default_factory=list)
    respect_gitignore: bool = True
    context_mode: ContextMode = "full"
    include_lockfiles: bool = False
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    endpoint: EndpointKind = "chat"
    api_key: str | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float = 0.2
    threshold: int = LONG_CONTEXT_THRESHOLD
    exact_tokens: bool = False
    dry_run: bool = False
    yes: bool = False
    show_tree: bool = False
    show_symbols: bool = False
    save_digest: Path | None = None
    write_stdout: bool = False


@dataclass
class RunResult:
    """Structured outcome returned by `run_generation`."""

    exit_code: int
    scan: ScanResult
    digest: RepoDigest
    preflight: PreflightReport
    completion: ChatCompletionResult | None = None
    output_path: Path | None = None
    aborted: bool = False


def _prompt_interactive_preflight(
    report: PreflightReport,
    context_mode: ContextMode,
    input_fn: Callable[[str], str],
    err: TextIO,
) -> tuple[str, list[str]]:
    """Ask the user how to proceed when the 200K pricing threshold or context limit is hit."""
    can_continue = report.status != PreflightStatus.EXCEEDS_MODEL_LIMIT
    while True:
        err.write("\nChoose an action:\n")
        err.write("  [e] Exclude directories (e.g. docs, tests/fixtures)\n")
        if context_mode == "full":
            err.write("  [s] Switch to symbols-only mode (drop raw file bodies)\n")
        if can_continue:
            err.write("  [c] Continue with xAI API call anyway\n")
        err.write("  [a] Abort\n")
        choice = input_fn("Selection [e/s/c/a]: ").strip().lower()

        if choice == "e":
            raw = input_fn("Directories to exclude (comma-separated): ").strip()
            additions = [part.strip() for part in raw.split(",") if part.strip()]
            if additions:
                return "exclude", additions
            err.write("No directories entered. Please try again.\n")
        elif choice == "s" and context_mode == "full":
            return "symbols", []
        elif choice == "c" and can_continue:
            return "continue", []
        elif choice == "a":
            return "abort", []
        else:
            err.write("Invalid selection.\n")


def _compute_exact_tokens(
    client: XAIClient,
    digest: RepoDigest,
    model: str,
) -> int:
    combined = "\n".join(msg["content"] for msg in digest.messages)
    return client.tokenize_text(combined, model=model)


def run_generation(
    options: RunOptions,
    out: TextIO,
    err: TextIO,
    is_interactive: bool = False,
    input_fn: Callable[[str], str] = input,
    client_factory: Callable[[str, str], XAIClient] | None = None,
) -> RunResult:
    """Execute scan -> digest -> 200K preflight (with optional interactive exclusions) -> xAI generation."""
    excludes = list(options.exclude_dirs)
    context_mode: ContextMode = options.context_mode

    make_client = client_factory or (lambda key, url: XAIClient(api_key=key, base_url=url))
    client: XAIClient | None = None
    if options.api_key:
        client = make_client(options.api_key, options.base_url)

    while True:
        scan = scan_repository(
            repo_root=options.repo_path,
            exclude_dirs=excludes,
            respect_gitignore=options.respect_gitignore,
            include_lockfiles=options.include_lockfiles,
            max_file_bytes=options.max_file_bytes,
        )
        digest = build_repo_digest(scan, context_mode=context_mode)

        exact_tokens: int | None = None
        if options.exact_tokens:
            if client is None:
                raise ValueError("--exact-tokens requires an xAI API key (set XAI_API_KEY or pass --api-key).")
            exact_tokens = _compute_exact_tokens(client, digest, options.model)

        preflight = evaluate_preflight(
            model=options.model,
            messages=digest.messages,
            file_metrics=digest.file_metrics,
            section_tokens=digest.section_tokens,
            threshold=options.threshold,
            max_output_tokens=options.max_output_tokens,
            exact_prompt_tokens=exact_tokens,
        )

        err.write(format_preflight_report(preflight) + "\n")

        if options.show_tree:
            out.write("\n## Compact File Tree\n" + digest.compact_tree + "\n")
        if options.show_symbols:
            out.write("\n## Symbol Summary\n" + digest.symbol_summary + "\n")
        if options.save_digest is not None:
            options.save_digest.parent.mkdir(parents=True, exist_ok=True)
            options.save_digest.write_text(digest.user_prompt + "\n", encoding="utf-8")
            err.write(f"Saved prompt digest to {options.save_digest}\n")

        if options.dry_run:
            return RunResult(
                exit_code=0,
                scan=scan,
                digest=digest,
                preflight=preflight,
            )

        needs_gate = preflight.status in {
            PreflightStatus.EXCEEDS_THRESHOLD,
            PreflightStatus.EXCEEDS_MODEL_LIMIT,
        }
        if not needs_gate:
            break

        if options.yes:
            if preflight.status == PreflightStatus.EXCEEDS_MODEL_LIMIT:
                err.write("Cannot proceed with --yes because prompt exceeds the model context window.\n")
                return RunResult(
                    exit_code=2,
                    scan=scan,
                    digest=digest,
                    preflight=preflight,
                    aborted=True,
                )
            break

        if not is_interactive:
            err.write(
                "Aborted before crossing threshold/limit in non-interactive mode. "
                "Pass --exclude <dir>, --symbols-only, or --yes to proceed.\n"
            )
            return RunResult(
                exit_code=2,
                scan=scan,
                digest=digest,
                preflight=preflight,
                aborted=True,
            )

        action, new_excludes = _prompt_interactive_preflight(preflight, context_mode, input_fn, err)
        if action == "exclude":
            excludes.extend(new_excludes)
            err.write(f"Re-scanning with excluded directories: {', '.join(excludes)}\n\n")
            continue
        if action == "symbols":
            context_mode = "symbols"
            err.write("Re-building digest in symbols-only mode...\n\n")
            continue
        if action == "continue":
            break
        return RunResult(
            exit_code=2,
            scan=scan,
            digest=digest,
            preflight=preflight,
            aborted=True,
        )

    if client is None:
        raise ValueError("Missing xAI API key. Set XAI_API_KEY or pass --api-key.")

    err.write(f"Generating onboarding guide via {options.base_url} ({options.model}, endpoint={options.endpoint})...\n")
    completion = client.generate_architecture(
        messages=digest.messages,
        model=options.model,
        endpoint=options.endpoint,
        max_output_tokens=options.max_output_tokens,
        temperature=options.temperature,
    )

    rendered = completion.content.rstrip() + "\n"
    written_path: Path | None = None

    if options.write_stdout:
        out.write(rendered)
    if not options.write_stdout or options.output_path is not None:
        target_path = options.output_path or (scan.root / "ARCHITECTURE.md")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(rendered, encoding="utf-8")
        written_path = target_path
        err.write(f"Wrote {target_path}\n")

    if completion.prompt_tokens is not None or completion.completion_tokens is not None:
        err.write(
            f"API usage: prompt={completion.prompt_tokens}, "
            f"completion={completion.completion_tokens}, "
            f"total={completion.total_tokens}, "
            f"cached={completion.cached_tokens}\n"
        )

    return RunResult(
        exit_code=0,
        scan=scan,
        digest=digest,
        preflight=preflight,
        completion=completion,
        output_path=written_path,
    )
