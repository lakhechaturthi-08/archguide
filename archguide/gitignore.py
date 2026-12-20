"""Pure-Python .gitignore parser and hierarchical path matcher."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitIgnoreRule:
    """Single compiled rule from a .gitignore or .git/info/exclude file."""

    pattern: str
    base_dir: str  # POSIX relative directory of the .gitignore file ("" for root)
    negated: bool
    dir_only: bool
    anchored: bool
    regex: re.Pattern[str]

    def matches(self, rel_posix: str, is_dir: bool) -> bool:
        """Return True if this rule matches the repo-relative POSIX path."""
        if self.dir_only and not is_dir:
            return False

        if self.base_dir:
            prefix = f"{self.base_dir}/"
            if not rel_posix.startswith(prefix):
                return False
            sub_path = rel_posix[len(prefix) :]
        else:
            sub_path = rel_posix

        if not sub_path:
            return False

        target = sub_path if self.anchored else sub_path.rsplit("/", 1)[-1]
        return self.regex.match(target) is not None


def _strip_unescaped_trailing_spaces(line: str) -> str:
    """Trim trailing spaces unless escaped with a backslash."""
    end = len(line)
    while end > 0 and line[end - 1] == " ":
        # Count preceding backslashes to distinguish "\\ " (escaped) vs "\\\\ " (literal backslash + space)
        backslashes = 0
        idx = end - 2
        while idx >= 0 and line[idx] == "\\":
            backslashes += 1
            idx -= 1
        if backslashes % 2 == 1:
            break
        end -= 1
    return line[:end]


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a gitignore glob pattern (without trailing slash) into a compiled regex."""
    out: list[str] = ["^"]
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]

        if ch == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue

        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                # Handle ** segments according to gitignore semantics.
                prev_is_slash_or_start = i == 0 or pattern[i - 1] == "/"
                after = i + 2
                next_is_slash_or_end = after == n or pattern[after] == "/"
                if prev_is_slash_or_start and next_is_slash_or_end:
                    if after < n and pattern[after] == "/":
                        out.append("(?:.+/)?")
                        i = after + 1
                        continue
                    out.append(".*")
                    i = after
                    continue
                out.append(".*")
                i = after
                continue
            out.append("[^/]*")
            i += 1
            continue

        if ch == "?":
            out.append("[^/]")
            i += 1
            continue

        if ch == "[":
            close = pattern.find("]", i + 1)
            if close != -1:
                inner = pattern[i + 1 : close]
                if inner.startswith("!") or inner.startswith("^"):
                    inner = "^" + inner[1:]
                # Prevent matching '/' inside character classes.
                out.append(f"[{inner}]")
                i = close + 1
                continue
            out.append(r"\[")
            i += 1
            continue

        out.append(re.escape(ch))
        i += 1

    out.append("$")
    return re.compile("".join(out))


def parse_gitignore_lines(lines: list[str], base_dir: str = "") -> list[GitIgnoreRule]:
    """Parse lines from a .gitignore file scoped to `base_dir` (POSIX relative path)."""
    rules: list[GitIgnoreRule] = []
    clean_base = base_dir.strip("/")

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if line.startswith("#"):
            continue

        line = _strip_unescaped_trailing_spaces(line)
        if not line:
            continue

        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        elif line.startswith(r"\#") or line.startswith(r"\!"):
            line = line[1:]

        if not line:
            continue

        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue

        anchored = False
        if line.startswith("/"):
            anchored = True
            line = line.lstrip("/")
        if "/" in line:
            anchored = True

        if not line:
            continue

        rules.append(
            GitIgnoreRule(
                pattern=line,
                base_dir=clean_base,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
                regex=_glob_to_regex(line),
            )
        )

    return rules


def parse_gitignore_file(path: Path, base_dir: str = "") -> list[GitIgnoreRule]:
    """Read and parse a .gitignore file; returns [] if missing or unreadable."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_gitignore_lines(text.splitlines(), base_dir=base_dir)


class GitIgnoreMatcher:
    """Evaluates hierarchical .gitignore rules across a repository tree."""

    def __init__(self, root: Path, respect_gitignore: bool = True) -> None:
        self.root = root.resolve()
        self.respect_gitignore = respect_gitignore
        self._dir_rules: dict[str, list[GitIgnoreRule]] = {}
        if self.respect_gitignore:
            self._load_root_rules()

    def _load_root_rules(self) -> None:
        root_rules: list[GitIgnoreRule] = []
        info_exclude = self.root / ".git" / "info" / "exclude"
        if info_exclude.is_file():
            root_rules.extend(parse_gitignore_file(info_exclude, base_dir=""))
        root_gitignore = self.root / ".gitignore"
        if root_gitignore.is_file():
            root_rules.extend(parse_gitignore_file(root_gitignore, base_dir=""))
        self._dir_rules[""] = root_rules

    def load_dir(self, rel_dir: str) -> None:
        """Load a nested .gitignore for `rel_dir` if present and not yet loaded."""
        if not self.respect_gitignore:
            return
        clean = rel_dir.strip("/")
        if clean in self._dir_rules:
            return
        gitignore_path = (self.root / clean / ".gitignore") if clean else (self.root / ".gitignore")
        if gitignore_path.is_file():
            self._dir_rules[clean] = parse_gitignore_file(gitignore_path, base_dir=clean)
        else:
            self._dir_rules[clean] = []

    def _rules_for_path(self, rel_posix: str) -> list[GitIgnoreRule]:
        """Collect applicable rules from root down to the path's parent directory."""
        if not self.respect_gitignore:
            return []
        parts = rel_posix.split("/")
        applicable: list[GitIgnoreRule] = []
        applicable.extend(self._dir_rules.get("", ()))

        # Load and collect rules for every ancestor directory of this entry.
        curr = ""
        for part in parts[:-1]:
            curr = f"{curr}/{part}" if curr else part
            if curr not in self._dir_rules:
                self.load_dir(curr)
            applicable.extend(self._dir_rules.get(curr, ()))
        return applicable

    def is_entry_ignored(self, rel_posix: str, is_dir: bool) -> bool:
        """Evaluate rules directly against `rel_posix` (assuming ancestors are not ignored)."""
        if not self.respect_gitignore:
            return False
        ignored = False
        for rule in self._rules_for_path(rel_posix):
            if rule.matches(rel_posix, is_dir=is_dir):
                ignored = not rule.negated
        return ignored

    def is_ignored(self, rel_posix: str, is_dir: bool = False) -> bool:
        """Check whether `rel_posix` or any of its ancestor directories is ignored."""
        if not self.respect_gitignore:
            return False
        clean = rel_posix.strip("/")
        if not clean:
            return False
        parts = clean.split("/")
        # If any parent directory is ignored, git does not descend into it.
        for idx in range(1, len(parts)):
            ancestor = "/".join(parts[:idx])
            if self.is_entry_ignored(ancestor, is_dir=True):
                return True
        return self.is_entry_ignored(clean, is_dir=is_dir)
