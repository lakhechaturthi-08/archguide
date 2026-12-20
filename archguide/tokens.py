"""Token estimation, directory attribution, and 200K long-context preflight checks."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from archguide.config import (
    APPROACHING_THRESHOLD_RATIO,
    DEFAULT_MAX_OUTPUT_TOKENS,
    LONG_CONTEXT_THRESHOLD,
    get_model_pricing,
)

# Pre-tokenizer regex inspired by BPE splits: words, numbers, punctuation runs, indentation/newlines.
_TOKEN_CHUNK_RE = re.compile(
    r"\r?\n[ \t]*|[ \t]{2,}| ?[A-Za-z_][A-Za-z0-9_]*| ?\d+| ?[^\s\w]+|\s"
)

# Small framing overhead added by chat/responses API message envelopes.
CHAT_FRAMING_TOKENS = 16


class TokenCounter(Protocol):
    """Protocol for counting tokens in text."""

    def count(self, text: str) -> int:
        ...


class PreflightStatus(str, Enum):
    """Outcome severity of the 200K long-context preflight check."""

    OK = "ok"
    APPROACHING = "approaching"
    EXCEEDS_THRESHOLD = "exceeds_threshold"
    EXCEEDS_MODEL_LIMIT = "exceeds_model_limit"


@dataclass(frozen=True)
class DirectoryTokenStat:
    """Token contribution of a directory within the scanned repository."""

    directory: str
    tokens: int
    share_pct: float
    file_count: int


class FileMetricLike(Protocol):
    """Structural type matching `FileDigestMetrics` to keep module imports acyclic."""

    rel_path: str
    top_dir: str
    all_dirs: tuple[str, ...]

    @property
    def total_tokens(self) -> int:
        ...


@dataclass(frozen=True)
class PreflightReport:
    """Summary of token counts, 200K pricing threshold status, and heavy directories."""

    model: str
    threshold: int
    context_window: int
    prompt_tokens: int
    max_output_tokens: int
    total_projected_tokens: int
    token_source: str
    status: PreflightStatus
    long_context_active: bool
    estimated_input_cost_usd: float
    estimated_max_output_cost_usd: float
    standard_input_cost_usd: float
    pricing_known: bool
    section_tokens: dict[str, int]
    top_directories: list[DirectoryTokenStat]
    suggested_excludes: list[str]


def estimate_tokens_local(text: str) -> int:
    """Estimate BPE token count for code and prose without external dependencies."""
    if not text:
        return 0
    total = 0
    for match in _TOKEN_CHUNK_RE.finditer(text):
        chunk = match.group(0)
        if chunk.startswith("\n") or chunk.startswith("\r\n"):
            indent = len(chunk) - (2 if chunk.startswith("\r\n") else 1)
            total += 1 + (math.ceil(indent / 4) if indent > 0 else 0)
        elif chunk[0] in (" ", "\t") and len(chunk) >= 2 and chunk.strip() == "":
            total += max(1, math.ceil(len(chunk) / 4))
        else:
            stripped = chunk.lstrip(" ")
            if not stripped:
                total += 1
            elif stripped[0].isalpha() or stripped[0] == "_":
                total += max(1, math.ceil(len(stripped) / 5))
            elif stripped[0].isdigit():
                total += max(1, math.ceil(len(stripped) / 3))
            else:
                total += max(1, math.ceil(len(stripped) / 2))
    return total


class LocalTokenCounter:
    """Fast local BPE-style token estimator."""

    def count(self, text: str) -> int:
        return estimate_tokens_local(text)


def compute_directory_stats(
    file_metrics: list[FileMetricLike],
    total_prompt_tokens: int,
    scale_factor: float = 1.0,
    limit: int = 12,
) -> list[DirectoryTokenStat]:
    """Aggregate token counts per top-level and nested directory."""
    if not file_metrics:
        return []

    dir_tokens: dict[str, int] = defaultdict(int)
    dir_files: dict[str, int] = defaultdict(int)

    for metric in file_metrics:
        toks = round(metric.total_tokens * scale_factor)
        dirs_for_file = metric.all_dirs if metric.all_dirs else (metric.top_dir,)
        for d in dirs_for_file:
            dir_tokens[d] += toks
            dir_files[d] += 1

    denom = max(total_prompt_tokens, sum(round(m.total_tokens * scale_factor) for m in file_metrics), 1)

    # Prioritize top-level directories plus heavy deeper directories that add clear specificity.
    top_dirs = {m.top_dir for m in file_metrics}
    candidates: list[DirectoryTokenStat] = []
    for directory, toks in dir_tokens.items():
        if toks <= 0:
            continue
        share = (toks / denom) * 100.0
        is_top = directory in top_dirs
        if is_top or (share >= 5.0 and directory != "."):
            candidates.append(
                DirectoryTokenStat(
                    directory=directory,
                    tokens=toks,
                    share_pct=share,
                    file_count=dir_files[directory],
                )
            )

    candidates.sort(key=lambda item: (-item.tokens, item.directory.count("/"), item.directory))
    return candidates[:limit]


def evaluate_preflight(
    model: str,
    messages: list[dict[str, str]],
    file_metrics: list[FileMetricLike],
    section_tokens: dict[str, int],
    threshold: int = LONG_CONTEXT_THRESHOLD,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    exact_prompt_tokens: int | None = None,
) -> PreflightReport:
    """Evaluate token counts against xAI's 200K pricing threshold and model context window."""
    local_prompt_tokens = sum(estimate_tokens_local(m["content"]) for m in messages) + CHAT_FRAMING_TOKENS
    if exact_prompt_tokens is not None:
        prompt_tokens = exact_prompt_tokens + CHAT_FRAMING_TOKENS
        token_source = "xai-tokenize-text"
        scale_factor = (prompt_tokens / local_prompt_tokens) if local_prompt_tokens > 0 else 1.0
    else:
        prompt_tokens = local_prompt_tokens
        token_source = "local-estimate"
        scale_factor = 1.0

    pricing = get_model_pricing(model)
    total_projected = prompt_tokens + max_output_tokens
    long_context_active = prompt_tokens >= threshold

    if total_projected > pricing.context_window:
        status = PreflightStatus.EXCEEDS_MODEL_LIMIT
    elif prompt_tokens >= threshold:
        status = PreflightStatus.EXCEEDS_THRESHOLD
    elif prompt_tokens >= int(threshold * APPROACHING_THRESHOLD_RATIO):
        status = PreflightStatus.APPROACHING
    else:
        status = PreflightStatus.OK

    input_rate = pricing.long_input_per_m if long_context_active else pricing.input_per_m
    output_rate = pricing.long_output_per_m if long_context_active else pricing.output_per_m
    estimated_input_cost = (prompt_tokens / 1_000_000) * input_rate
    estimated_max_output_cost = (max_output_tokens / 1_000_000) * output_rate
    standard_input_cost = (prompt_tokens / 1_000_000) * pricing.input_per_m

    top_dirs = compute_directory_stats(
        file_metrics=file_metrics,
        total_prompt_tokens=prompt_tokens,
        scale_factor=scale_factor,
    )
    suggested = [d.directory for d in top_dirs if d.directory != "."][:5]

    return PreflightReport(
        model=model,
        threshold=threshold,
        context_window=pricing.context_window,
        prompt_tokens=prompt_tokens,
        max_output_tokens=max_output_tokens,
        total_projected_tokens=total_projected,
        token_source=token_source,
        status=status,
        long_context_active=long_context_active,
        estimated_input_cost_usd=estimated_input_cost,
        estimated_max_output_cost_usd=estimated_max_output_cost,
        standard_input_cost_usd=standard_input_cost,
        pricing_known=pricing.known,
        section_tokens=dict(section_tokens),
        top_directories=top_dirs,
        suggested_excludes=suggested,
    )


def format_preflight_report(report: PreflightReport) -> str:
    """Format a human-readable preflight check summary for stderr/console display."""
    pct_of_threshold = (report.prompt_tokens / report.threshold * 100.0) if report.threshold > 0 else 0.0
    pct_of_window = (report.prompt_tokens / report.context_window * 100.0) if report.context_window > 0 else 0.0

    lines: list[str] = [
        "=== Token Preflight Check ===",
        f"Model            : {report.model} (context window: {report.context_window:,} tokens)",
        f"Prompt tokens    : {report.prompt_tokens:,} ({report.token_source})",
        f"Threshold (200K) : {report.threshold:,} tokens ({pct_of_threshold:.1f}% of threshold, {pct_of_window:.1f}% of context window)",
        (
            f"Sections         : system={report.section_tokens.get('system_prompt', 0):,}, "
            f"tree={report.section_tokens.get('file_tree', 0):,}, "
            f"symbols={report.section_tokens.get('symbol_summary', 0):,}, "
            f"source={report.section_tokens.get('source_files', 0):,}"
        ),
    ]

    tier_label = "LONG-CONTEXT (2x tier)" if report.long_context_active else "STANDARD (<200K tier)"
    pricing_note = "" if report.pricing_known else " [estimated fallback rates]"
    lines.append(
        f"Pricing tier     : {tier_label}{pricing_note} | "
        f"est. input cost=${report.estimated_input_cost_usd:.4f}, "
        f"max output cost=${report.estimated_max_output_cost_usd:.4f}"
    )

    if report.status == PreflightStatus.EXCEEDS_MODEL_LIMIT:
        lines.append(
            f"ERROR            : Prompt + max output ({report.total_projected_tokens:,}) exceeds "
            f"{report.model} context window ({report.context_window:,}). Exclude directories or switch to --symbols-only."
        )
    elif report.status == PreflightStatus.EXCEEDS_THRESHOLD:
        extra_input = report.estimated_input_cost_usd - report.standard_input_cost_usd
        lines.append(
            f"WARNING          : Prompt crosses the {report.threshold:,}-token long-context pricing threshold! "
            f"Rates double (+${extra_input:.4f} on input alone vs standard tier). "
            f"Consider excluding heavy directories (--exclude) or using --symbols-only."
        )
    elif report.status == PreflightStatus.APPROACHING:
        lines.append(
            f"CAUTION          : Prompt is within 10% of the {report.threshold:,}-token threshold "
            f"({pct_of_threshold:.1f}%). Exact tokenization may cross into 2x long-context pricing."
        )
    else:
        lines.append("Status           : OK (within standard pricing threshold).")

    if report.top_directories:
        lines.append("Top directories by token share:")
        for stat in report.top_directories[:8]:
            label = "(root files)" if stat.directory == "." else f"{stat.directory}/"
            lines.append(
                f"  - {label:<28} {stat.tokens:>9,} tokens ({stat.share_pct:5.1f}%, {stat.file_count} files)"
            )

    if report.status in {PreflightStatus.EXCEEDS_THRESHOLD, PreflightStatus.EXCEEDS_MODEL_LIMIT} and report.suggested_excludes:
        example_flags = " ".join(f"--exclude {d}" for d in report.suggested_excludes[:2])
        lines.append(f"Tip              : Re-run with `{example_flags}` or `--symbols-only`.")

    return "\n".join(lines)
