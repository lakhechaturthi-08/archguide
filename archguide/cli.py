"""Command-line interface for archguide."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from archguide import __version__
from archguide.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    LONG_CONTEXT_THRESHOLD,
    MODEL_PRICING,
)
from archguide.generator import RunOptions, run_generation
from archguide.xai_client import XAIAPIError


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    known_models = ", ".join(MODEL_PRICING.keys())
    parser = argparse.ArgumentParser(
        prog="archguide",
        description=(
            "Scan a local repository (respecting .gitignore), summarize its file tree "
            "and symbols, warn before crossing xAI's 200K long-context pricing threshold, "
            "and generate an ARCHITECTURE.md onboarding guide via https://api.x.ai/v1."
        ),
    )
    parser.add_argument(
        "repo_path",
        nargs="?",
        default=".",
        help="Path to the local repository to analyze (default: current directory).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output Markdown path (default: <repo_path>/ARCHITECTURE.md).",
    )
    parser.add_argument(
        "-x",
        "--exclude",
        action="append",
        default=[],
        metavar="DIR",
        help="Directory name, relative path, or glob to exclude (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--no-gitignore",
        action="store_true",
        help="Do not filter files using .gitignore or .git/info/exclude (still skips .git/).",
    )
    parser.add_argument(
        "--context-mode",
        choices=["full", "symbols"],
        default="full",
        help=(
            "Context included in prompt: 'full' (tree + symbol summary + source files, default) "
            "or 'symbols' (compact tree + symbol summary only)."
        ),
    )
    parser.add_argument(
        "--symbols-only",
        action="store_true",
        help="Shortcut for --context-mode symbols.",
    )
    parser.add_argument(
        "--include-lockfiles",
        action="store_true",
        help="Include dependency lockfiles in the repository context.",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help=f"Skip individual files larger than this byte limit (default: {DEFAULT_MAX_FILE_BYTES}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"xAI model ID (default: {DEFAULT_MODEL}; known: {known_models}).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("XAI_BASE_URL", DEFAULT_BASE_URL),
        help=f"xAI API base URL (default: {DEFAULT_BASE_URL} or $XAI_BASE_URL).",
    )
    parser.add_argument(
        "--endpoint",
        choices=["chat", "responses"],
        default="chat",
        help="xAI endpoint: 'chat' (/v1/chat/completions, default) or 'responses' (/v1/responses).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="xAI API key (defaults to $XAI_API_KEY).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help=f"Maximum completion tokens to request (default: {DEFAULT_MAX_OUTPUT_TOKENS}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=LONG_CONTEXT_THRESHOLD,
        help=f"Prompt token threshold for long-context pricing warning (default: {LONG_CONTEXT_THRESHOLD}).",
    )
    parser.add_argument(
        "--exact-tokens",
        action="store_true",
        help="Verify prompt token count via xAI POST /v1/tokenize-text during preflight.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run scan, digest build, and 200K token preflight check without calling xAI generation.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Proceed automatically even if the 200K pricing threshold is crossed.",
    )
    parser.add_argument(
        "--show-tree",
        action="store_true",
        help="Print the compact repository file tree.",
    )
    parser.add_argument(
        "--show-symbols",
        action="store_true",
        help="Print the extracted symbol and dependency summary.",
    )
    parser.add_argument(
        "--save-digest",
        type=Path,
        default=None,
        help="Save the assembled user prompt digest to a file for inspection.",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print generated ARCHITECTURE.md to stdout (skips writing file unless -o is also passed).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    context_mode = "symbols" if args.symbols_only else args.context_mode
    api_key = args.api_key or os.environ.get("XAI_API_KEY")

    options = RunOptions(
        repo_path=Path(args.repo_path),
        output_path=args.output,
        exclude_dirs=args.exclude,
        respect_gitignore=not args.no_gitignore,
        context_mode=context_mode,
        include_lockfiles=args.include_lockfiles,
        max_file_bytes=args.max_file_bytes,
        model=args.model,
        base_url=args.base_url,
        endpoint=args.endpoint,
        api_key=api_key,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        threshold=args.threshold,
        exact_tokens=args.exact_tokens,
        dry_run=args.dry_run,
        yes=args.yes,
        show_tree=args.show_tree,
        show_symbols=args.show_symbols,
        save_digest=args.save_digest,
        write_stdout=args.stdout,
    )

    is_interactive = sys.stdin.isatty() and sys.stderr.isatty()
    try:
        result = run_generation(
            options=options,
            out=sys.stdout,
            err=sys.stderr,
            is_interactive=is_interactive,
        )
        return result.exit_code
    except KeyboardInterrupt:
        sys.stderr.write("\nAborted by user.\n")
        return 130
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1
    except XAIAPIError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1
