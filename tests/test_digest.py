"""Tests for compact file-tree, symbol summary, and prompt digest building."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from archguide.digest import build_repo_digest
from archguide.scanner import scan_repository


class DigestTests(unittest.TestCase):
    def test_full_vs_symbols_digest_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "main.py").write_text(
                "def main() -> None:\n    secret_impl_marker = 42\n",
                encoding="utf-8",
            )
            (root / "docs").mkdir()
            (root / "docs" / "guide.md").write_text("# Architecture\n## Flow\n", encoding="utf-8")

            scan = scan_repository(root)
            full_digest = build_repo_digest(scan, context_mode="full")
            sym_digest = build_repo_digest(scan, context_mode="symbols")

            self.assertIn("main.py (2L)", full_digest.compact_tree)
            self.assertIn("def main() -> None", full_digest.symbol_summary)
            self.assertIn("secret_impl_marker", full_digest.user_prompt)

            self.assertNotIn("secret_impl_marker", sym_digest.user_prompt)
            self.assertIn("def main() -> None", sym_digest.user_prompt)
            self.assertEqual(sym_digest.section_tokens["source_files"], 0)
            self.assertGreater(full_digest.section_tokens["source_files"], 0)
            self.assertEqual(len(full_digest.messages), 2)


if __name__ == "__main__":
    unittest.main()
