"""Tests for .gitignore parsing and hierarchical matching."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from archguide.gitignore import GitIgnoreMatcher, parse_gitignore_lines


class GitIgnoreTests(unittest.TestCase):
    def test_basic_patterns_comments_and_negation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text(
                "\n".join(
                    [
                        "# Comment line",
                        "",
                        "*.log",
                        "!important.log",
                        "\\#literal_hash.txt",
                        "build/",
                        "/root_only.txt",
                        "docs/**/draft.md",
                        "trailing\\ ",
                    ]
                ),
                encoding="utf-8",
            )
            matcher = GitIgnoreMatcher(root)

            self.assertTrue(matcher.is_ignored("debug.log"))
            self.assertTrue(matcher.is_ignored("src/app.log"))
            self.assertFalse(matcher.is_ignored("important.log"))
            self.assertTrue(matcher.is_ignored("#literal_hash.txt"))

            # build/ ignores directories named build anywhere, not files named build
            self.assertTrue(matcher.is_ignored("build", is_dir=True))
            self.assertTrue(matcher.is_ignored("packages/web/build", is_dir=True))
            self.assertTrue(matcher.is_ignored("build/bundle.js", is_dir=False))
            self.assertFalse(matcher.is_ignored("build", is_dir=False))

            # /root_only.txt only matches at repo root
            self.assertTrue(matcher.is_ignored("root_only.txt"))
            self.assertFalse(matcher.is_ignored("sub/root_only.txt"))

            # ** glob inside path
            self.assertTrue(matcher.is_ignored("docs/draft.md"))
            self.assertTrue(matcher.is_ignored("docs/v1/api/draft.md"))
            self.assertFalse(matcher.is_ignored("docs/v1/final.md"))

            # Escaped trailing space
            self.assertTrue(matcher.is_ignored("trailing "))
            self.assertFalse(matcher.is_ignored("trailing"))

    def test_nested_gitignore_and_info_exclude(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git" / "info").mkdir(parents=True)
            (root / ".git" / "info" / "exclude").write_text("*.secret\n", encoding="utf-8")
            (root / ".gitignore").write_text("*.tmp\n", encoding="utf-8")

            sub = root / "services" / "api"
            sub.mkdir(parents=True)
            (sub / ".gitignore").write_text("!keep.tmp\ngenerated/*\n!generated/README.md\n", encoding="utf-8")

            matcher = GitIgnoreMatcher(root)
            self.assertTrue(matcher.is_ignored("creds.secret"))
            self.assertTrue(matcher.is_ignored("scratch.tmp"))
            self.assertFalse(matcher.is_ignored("services/api/keep.tmp"))
            self.assertTrue(matcher.is_ignored("services/api/generated/schema.json"))
            self.assertFalse(matcher.is_ignored("services/api/generated/README.md"))

    def test_ignored_parent_directory_prevents_negation_inside(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text("logs/\n!logs/keep.txt\n", encoding="utf-8")
            matcher = GitIgnoreMatcher(root)
            self.assertTrue(matcher.is_ignored("logs", is_dir=True))
            self.assertTrue(matcher.is_ignored("logs/keep.txt", is_dir=False))

    def test_parse_trailing_spaces(self) -> None:
        rules = parse_gitignore_lines(["foo   ", "bar\\   "])
        self.assertEqual([r.pattern for r in rules], ["foo", r"bar\ "])
        self.assertTrue(rules[1].matches("bar ", is_dir=False))
        self.assertFalse(rules[1].matches("bar", is_dir=False))

    @unittest.skipUnless(shutil.which("git"), "git binary not available")
    def test_matches_real_git_ls_files_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / ".gitignore").write_text(
                "*.pyc\n__pycache__/\ndist/\n/local.cfg\nlogs/*\n!logs/keep.log\n",
                encoding="utf-8",
            )
            (root / "src" / "__pycache__").mkdir(parents=True)
            (root / "src" / "__pycache__" / "a.pyc").write_text("x", encoding="utf-8")
            (root / "src" / "main.py").write_text("print(1)\n", encoding="utf-8")
            (root / "src" / "local.cfg").write_text("ok\n", encoding="utf-8")
            (root / "local.cfg").write_text("ignored\n", encoding="utf-8")
            (root / "dist").mkdir()
            (root / "dist" / "out.js").write_text("x", encoding="utf-8")
            (root / "logs").mkdir()
            (root / "logs" / "app.log").write_text("x", encoding="utf-8")
            (root / "logs" / "keep.log").write_text("keep\n", encoding="utf-8")

            git_out = subprocess.check_output(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=root,
                text=True,
            )
            git_kept = sorted(line.strip() for line in git_out.splitlines() if line.strip())

            matcher = GitIgnoreMatcher(root)
            all_files = [
                p.relative_to(root).as_posix()
                for p in root.rglob("*")
                if p.is_file() and ".git/" not in p.relative_to(root).as_posix()
            ]
            our_kept = sorted(p for p in all_files if not matcher.is_ignored(p, is_dir=False))
            self.assertEqual(our_kept, git_kept)


if __name__ == "__main__":
    unittest.main()
