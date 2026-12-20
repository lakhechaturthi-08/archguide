"""Tests for token estimation, 200K pricing threshold preflight, and directory stats."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from archguide.tokens import (
    PreflightStatus,
    estimate_tokens_local,
    evaluate_preflight,
    format_preflight_report,
)


@dataclass(frozen=True)
class _Metric:
    rel_path: str
    top_dir: str
    all_dirs: tuple[str, ...]
    total_tokens: int


class TokenPreflightTests(unittest.TestCase):
    def test_local_estimator_scales_with_content(self) -> None:
        short = estimate_tokens_local("def hello():\n    return 1\n")
        longer = estimate_tokens_local("def hello():\n    return 1\n" * 20)
        self.assertEqual(estimate_tokens_local(""), 0)
        self.assertGreater(short, 3)
        self.assertGreater(longer, short * 10)

    def test_preflight_thresholds_and_pricing_doubling(self) -> None:
        metrics = [
            _Metric("docs/manual.md", "docs", ("docs",), 150_000),
            _Metric("src/app.py", "src", ("src",), 60_000),
        ]
        # Build synthetic message slightly above 200K threshold
        big_text = "word " * 210_000
        report_over = evaluate_preflight(
            model="grok-4.7",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": big_text}],
            file_metrics=metrics,
            section_tokens={"system_prompt": 10, "file_tree": 20, "symbol_summary": 50, "source_files": 210_000},
            threshold=200_000,
        )
        self.assertEqual(report_over.status, PreflightStatus.EXCEEDS_THRESHOLD)
        self.assertTrue(report_over.long_context_active)
        # Long-context rate ($4/1M) should be double standard rate ($2/1M) for grok-4.7
        self.assertAlmostEqual(report_over.estimated_input_cost_usd, report_over.standard_input_cost_usd * 2.0)
        self.assertEqual(report_over.top_directories[0].directory, "docs")

        rendered = format_preflight_report(report_over)
        self.assertIn("WARNING", rendered)
        self.assertIn("LONG-CONTEXT (2x tier)", rendered)
        self.assertIn("docs/", rendered)

    def test_preflight_approaching_and_model_limit(self) -> None:
        metrics = [_Metric("src/app.py", "src", ("src",), 100)]
        # Approaching 90% of a 1,000-token custom threshold
        near = evaluate_preflight(
            model="grok-4.20-0309-reasoning",
            messages=[{"role": "user", "content": "x"}],
            file_metrics=metrics,
            section_tokens={},
            threshold=1_000,
            exact_prompt_tokens=930,
        )
        self.assertEqual(near.status, PreflightStatus.APPROACHING)
        self.assertFalse(near.long_context_active)
        self.assertEqual(near.token_source, "xai-tokenize-text")

        # Exceeds grok-4-0709 256K window
        too_big = evaluate_preflight(
            model="grok-4-0709",
            messages=[{"role": "user", "content": "x"}],
            file_metrics=metrics,
            section_tokens={},
            threshold=200_000,
            max_output_tokens=10_000,
            exact_prompt_tokens=250_000,
        )
        self.assertEqual(too_big.status, PreflightStatus.EXCEEDS_MODEL_LIMIT)


if __name__ == "__main__":
    unittest.main()
