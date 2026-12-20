"""Repository scanner that respects .gitignore and directory exclusions."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path

from archguide.config import (
    ALWAYS_IGNORED_DIRS,
    BINARY_EXTENSIONS,
    DEFAULT_MAX_FILE_BYTES,
    LANGUAGE_BY_EXTENSION,
    MANIFEST_FILENAMES,
    NOISY_LOCKFILES,
    SENSITIVE_BASENAMES,
    SENSITIVE_EXTENSIONS,
)
from archguide.gitignore import GitIgnoreMatcher


@dataclass(frozen=True)
class ScannedFile:
    """A text source or config file included in repository analysis."""

    rel_path: str
    abs_path: Path
    size_bytes: int
    line_count: int
    language: str
    content: str
    is_manifest: bool = False


@dataclass(frozen=True)
class SkippedFile:
    """A non-ignored file whose body was skipped (binary, lockfile, sensitive, oversized)."""

    rel_path: str
    reason: str
    size_bytes: int


@dataclass
class ScanResult:
    """Full result of scanning a local repository."""

    root: Path
    files: list[ScannedFile] = field(default_factory=list)
    skipped_files: list[SkippedFile] = field(default_factory=list)
    excluded_dirs: list[str] = field(default_factory=list)
    ignored_count: int = 0
    directories: list[str] = field(default_factory=list)


class ExcludeMatcher:
    """Matches user-supplied directory or path exclusion patterns."""

    def __init__(self, patterns: list[str] | None = None) -> None:
        self.patterns: list[str] = []
        for raw in patterns or []:
            # Allow comma-separated values as well as repeated flags.
            for part in raw.split(","):
                cleaned = part.strip().replace("\\", "/").lstrip("./").rstrip("/")
                if cleaned:
                    self.patterns.append(cleaned)

    def matches_dir(self, rel_posix: str, name: str) -> bool:
        """Return True if a directory matches any exclusion pattern."""
        clean = rel_posix.strip("/")
        for pat in self.patterns:
            if "/" in pat:
                if clean == pat or clean.startswith(f"{pat}/") or fnmatch.fnmatch(clean, pat):
                    return True
            else:
                if name == pat or fnmatch.fnmatch(name, pat):
                    return True
        return False


def detect_language(path: Path) -> str:
    """Detect a file's language identifier from its filename or extension."""
    lower_name = path.name.lower()
    if lower_name == "dockerfile" or lower_name.startswith("dockerfile."):
        return "dockerfile"
    if lower_name == "makefile":
        return "makefile"
    return LANGUAGE_BY_EXTENSION.get(path.suffix.lower(), "text")


def is_sensitive_file(path: Path) -> bool:
    """Return True for credential/secret files that should never be uploaded."""
    lower_name = path.name.lower()
    if lower_name in {".env.example", ".env.template", ".env.sample"}:
        return False
    if lower_name in SENSITIVE_BASENAMES or lower_name.startswith(".env."):
        return True
    return path.suffix.lower() in SENSITIVE_EXTENSIONS


def is_binary_bytes(sample: bytes) -> bool:
    """Heuristic binary check using NUL bytes and control-character ratio."""
    if b"\x00" in sample:
        return True
    if not sample:
        return False
    # High concentration of non-text control characters indicates binary data.
    text_chars = bytearray({7, 8, 9, 10, 12, 13, 27} | set(range(0x20, 0x100)))
    non_text = sample.translate(None, text_chars)
    return (len(non_text) / len(sample)) > 0.30


def scan_repository(
    repo_root: str | Path,
    exclude_dirs: list[str] | None = None,
    respect_gitignore: bool = True,
    include_lockfiles: bool = False,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ScanResult:
    """Walk `repo_root` respecting .gitignore and directory exclusions."""
    root = Path(repo_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {root}")

    gitignore = GitIgnoreMatcher(root, respect_gitignore=respect_gitignore)
    excludes = ExcludeMatcher(exclude_dirs)
    result = ScanResult(root=root)
    seen_dirs: set[str] = set()

    for current_dir, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current_dir)
        rel_dir = "" if current_path == root else current_path.relative_to(root).as_posix()

        if rel_dir:
            gitignore.load_dir(rel_dir)

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in ALWAYS_IGNORED_DIRS:
                continue
            child_rel = f"{rel_dir}/{dname}" if rel_dir else dname
            if excludes.matches_dir(child_rel, dname):
                result.excluded_dirs.append(child_rel)
                continue
            if gitignore.is_entry_ignored(child_rel, is_dir=True):
                result.ignored_count += 1
                continue
            kept_dirs.append(dname)
            seen_dirs.add(child_rel)

        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_rel = f"{rel_dir}/{fname}" if rel_dir else fname
            if gitignore.is_entry_ignored(file_rel, is_dir=False):
                result.ignored_count += 1
                continue

            abs_file = current_path / fname
            try:
                stat_res = abs_file.stat()
            except OSError:
                result.skipped_files.append(SkippedFile(file_rel, "unreadable", 0))
                continue

            size_bytes = stat_res.st_size
            lower_name = fname.lower()
            suffix = abs_file.suffix.lower()

            if is_sensitive_file(abs_file):
                result.skipped_files.append(SkippedFile(file_rel, "sensitive", size_bytes))
                continue

            if not include_lockfiles and lower_name in NOISY_LOCKFILES:
                result.skipped_files.append(SkippedFile(file_rel, "lockfile", size_bytes))
                continue

            if suffix in BINARY_EXTENSIONS:
                result.skipped_files.append(SkippedFile(file_rel, "binary", size_bytes))
                continue

            if size_bytes > max_file_bytes:
                result.skipped_files.append(
                    SkippedFile(file_rel, f"oversized (>{max_file_bytes}B)", size_bytes)
                )
                continue

            try:
                raw_bytes = abs_file.read_bytes()
            except OSError:
                result.skipped_files.append(SkippedFile(file_rel, "unreadable", size_bytes))
                continue

            if is_binary_bytes(raw_bytes[:8192]):
                result.skipped_files.append(SkippedFile(file_rel, "binary", size_bytes))
                continue

            content = raw_bytes.decode("utf-8", errors="replace")
            line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            result.files.append(
                ScannedFile(
                    rel_path=file_rel,
                    abs_path=abs_file,
                    size_bytes=size_bytes,
                    line_count=line_count,
                    language=detect_language(abs_file),
                    content=content,
                    is_manifest=lower_name in MANIFEST_FILENAMES,
                )
            )

    result.files.sort(key=lambda item: item.rel_path)
    result.skipped_files.sort(key=lambda item: item.rel_path)
    result.excluded_dirs.sort()
    result.directories = sorted(seen_dirs)
    return result
