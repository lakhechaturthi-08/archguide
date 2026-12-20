"""Tests for repository scanning, exclusions, and safety filters."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from archguide.scanner import scan_repository


class ScannerTests(unittest.TestCase):
    def test_scan_respects_gitignore_excludes_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (root / ".gitignore").write_text("ignored_dir/\n*.tmp\n", encoding="utf-8")

            (root / "ignored_dir").mkdir()
            (root / "ignored_dir" / "secret.py").write_text("x = 1\n", encoding="utf-8")
            (root / "temp.tmp").write_text("trash", encoding="utf-8")

            (root / "src").mkdir()
            (root / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")

            (root / "tests" / "fixtures").mkdir(parents=True)
            (root / "tests" / "fixtures" / "big.json").write_text('{"a": 1}\n', encoding="utf-8")
            (root / "tests" / "test_app.py").write_text("def test_run(): pass\n", encoding="utf-8")

            # Sensitive, lockfile, binary, and oversized files
            (root / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
            (root / ".env.example").write_text("API_KEY=\n", encoding="utf-8")
            (root / "package-lock.json").write_text("{}", encoding="utf-8")
            (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
            (root / "raw_blob").write_bytes(b"abc\x00def")
            (root / "huge.txt").write_text("a" * 500, encoding="utf-8")

            res = scan_repository(
                root,
                exclude_dirs=["tests/fixtures"],
                max_file_bytes=200,
            )

            rel_paths = [f.rel_path for f in res.files]
            self.assertIn("src/app.py", rel_paths)
            self.assertIn("tests/test_app.py", rel_paths)
            self.assertIn(".env.example", rel_paths)
            self.assertNotIn("tests/fixtures/big.json", rel_paths)
            self.assertNotIn("ignored_dir/secret.py", rel_paths)
            self.assertNotIn("temp.tmp", rel_paths)
            self.assertNotIn(".env", rel_paths)
            self.assertNotIn("package-lock.json", rel_paths)
            self.assertNotIn(".git/HEAD", rel_paths)

            skipped_map = {s.rel_path: s.reason for s in res.skipped_files}
            self.assertEqual(skipped_map[".env"], "sensitive")
            self.assertEqual(skipped_map["package-lock.json"], "lockfile")
            self.assertEqual(skipped_map["logo.png"], "binary")
            self.assertEqual(skipped_map["raw_blob"], "binary")
            self.assertIn("oversized", skipped_map["huge.txt"])
            self.assertEqual(res.excluded_dirs, ["tests/fixtures"])

    def test_missing_or_file_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "file.txt"
            f.write_text("hi", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                scan_repository(root / "does_not_exist")
            with self.assertRaises(NotADirectoryError):
                scan_repository(f)


if __name__ == "__main__":
    unittest.main()
