"""End-to-end tests for CLI, generator preflight gate, and directory exclusions."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from archguide.cli import main
from archguide.generator import RunOptions, run_generation
from archguide.xai_client import XAIClient


def _create_sample_repo(root: Path, heavy_words: int = 800) -> None:
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text(
        '"""App entry point."""\n\ndef main() -> None:\n    print("running")\n\nif __name__ == "__main__":\n    main()\n',
        encoding="utf-8",
    )
    (root / "heavy_docs").mkdir()
    # Repeat distinct tokens so heavy_docs crosses small test thresholds easily.
    chunk = "architecture module pipeline handler storage " * (heavy_words // 5)
    (root / "heavy_docs" / "dump.md").write_text(chunk, encoding="utf-8")


class CLIGeneratorTests(unittest.TestCase):
    def test_non_interactive_aborts_above_threshold_without_yes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root, heavy_words=600)

            called = {"count": 0}

            def fake_transport(req, timeout):
                called["count"] += 1
                return 200, {}, b"{}"

            out, err = io.StringIO(), io.StringIO()
            res = run_generation(
                options=RunOptions(
                    repo_path=root,
                    api_key="test-key",
                    threshold=200,
                ),
                out=out,
                err=err,
                is_interactive=False,
                client_factory=lambda k, u: XAIClient(k, u, transport=fake_transport),
            )
            self.assertEqual(res.exit_code, 2)
            self.assertTrue(res.aborted)
            self.assertEqual(called["count"], 0)
            self.assertIn("WARNING", err.getvalue())
            self.assertIn("heavy_docs/", err.getvalue())

    def test_interactive_exclude_directory_drops_below_threshold_and_generates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root, heavy_words=800)

            seen_prompts: list[str] = []

            def fake_transport(req, timeout):
                payload = json.loads(req.data.decode("utf-8"))
                seen_prompts.append(payload["messages"][1]["content"])
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "model": "grok-4.7",
                            "choices": [{"message": {"content": "# ARCHITECTURE\n\nGenerated guide."}}],
                            "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
                        }
                    ).encode(),
                )

            answers = iter(["e", "heavy_docs"])
            out, err = io.StringIO(), io.StringIO()
            res = run_generation(
                options=RunOptions(
                    repo_path=root,
                    api_key="test-key",
                    threshold=800,
                ),
                out=out,
                err=err,
                is_interactive=True,
                input_fn=lambda _prompt: next(answers),
                client_factory=lambda k, u: XAIClient(k, u, transport=fake_transport),
            )
            self.assertEqual(res.exit_code, 0)
            self.assertFalse(res.aborted)
            self.assertEqual(len(seen_prompts), 1)
            self.assertNotIn("pipeline handler storage", seen_prompts[0])
            self.assertIn("Excluded directories: heavy_docs", seen_prompts[0])

            arch_file = root / "ARCHITECTURE.md"
            self.assertTrue(arch_file.is_file())
            self.assertEqual(arch_file.read_text(encoding="utf-8"), "# ARCHITECTURE\n\nGenerated guide.\n")

    def test_interactive_switch_to_symbols_only_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root, heavy_words=800)

            def fake_transport(req, timeout):
                return (
                    200,
                    {},
                    json.dumps({"choices": [{"message": {"content": "# ARCHITECTURE\nSymbols mode."}}]}).encode(),
                )

            answers = iter(["s"])
            out, err = io.StringIO(), io.StringIO()
            res = run_generation(
                options=RunOptions(
                    repo_path=root,
                    api_key="test-key",
                    threshold=800,
                ),
                out=out,
                err=err,
                is_interactive=True,
                input_fn=lambda _prompt: next(answers),
                client_factory=lambda k, u: XAIClient(k, u, transport=fake_transport),
            )
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(res.digest.context_mode, "symbols")

    def test_dry_run_cli_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_sample_repo(root, heavy_words=100)
            digest_out = root / "out" / "digest.md"

            code = main(
                [
                    str(root),
                    "--dry-run",
                    "--exclude",
                    "heavy_docs",
                    "--save-digest",
                    str(digest_out),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(digest_out.is_file())
            digest_text = digest_out.read_text(encoding="utf-8")
            self.assertIn("src/app.py", digest_text)
            self.assertNotIn("heavy_docs/dump.md", digest_text)

    def test_subprocess_module_dry_run_on_current_repo(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-m", "archguide", str(repo_root), "--dry-run", "--show-tree"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Token Preflight Check", proc.stderr)
        self.assertIn("archguide/", proc.stdout)
        self.assertIn("cli.py", proc.stdout)


if __name__ == "__main__":
    unittest.main()
