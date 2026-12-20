"""Tests for the xAI HTTPS client (/chat/completions, /responses, /tokenize-text)."""

from __future__ import annotations

import json
import unittest
import urllib.request

from archguide.xai_client import XAIAPIError, XAIClient


class XAIClientTests(unittest.TestCase):
    def test_chat_completions_request_and_response(self) -> None:
        captured: list[tuple[str, dict, dict]] = []

        def fake_transport(req: urllib.request.Request, timeout: float):
            payload = json.loads(req.data.decode("utf-8"))
            captured.append((req.full_url, dict(req.header_items()), payload))
            resp_body = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "model": "grok-4.7",
                    "choices": [{"message": {"role": "assistant", "content": "# Architecture\nHello"}}],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 300,
                        "total_tokens": 1500,
                        "prompt_tokens_details": {"cached_tokens": 200},
                    },
                }
            ).encode("utf-8")
            return 200, {}, resp_body

        client = XAIClient(api_key="test-key", base_url="https://api.x.ai/v1/", transport=fake_transport)
        res = client.generate_architecture(
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
            model="grok-4.7",
            endpoint="chat",
            max_output_tokens=4096,
        )

        self.assertEqual(captured[0][0], "https://api.x.ai/v1/chat/completions")
        self.assertEqual(captured[0][2]["max_completion_tokens"], 4096)
        self.assertNotIn("max_tokens", captured[0][2])
        self.assertIn("Architecture", res.content)
        self.assertEqual(res.prompt_tokens, 1200)
        self.assertEqual(res.cached_tokens, 200)

    def test_responses_endpoint_and_tokenize_text(self) -> None:
        calls: list[str] = []

        def fake_transport(req: urllib.request.Request, timeout: float):
            calls.append(req.full_url)
            if req.full_url.endswith("/tokenize-text"):
                return 200, {}, json.dumps({"token_ids": [{"token_id": 1}, {"token_id": 2}, {"token_id": 3}]}).encode()
            return (
                200,
                {},
                json.dumps(
                    {
                        "id": "resp-1",
                        "model": "grok-4.20-0309-reasoning",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "# Guide\nContent"}],
                            }
                        ],
                        "usage": {"input_tokens": 500, "output_tokens": 50, "total_tokens": 550},
                    }
                ).encode(),
            )

        client = XAIClient(api_key="key", transport=fake_transport)
        tok_count = client.tokenize_text("hello world", model="grok-4.20-0309-reasoning")
        self.assertEqual(tok_count, 3)

        res = client.generate_architecture(
            messages=[{"role": "user", "content": "hi"}],
            model="grok-4.20-0309-reasoning",
            endpoint="responses",
            max_output_tokens=2048,
        )
        self.assertEqual(calls, ["https://api.x.ai/v1/tokenize-text", "https://api.x.ai/v1/responses"])
        self.assertEqual(res.content, "# Guide\nContent")
        self.assertEqual(res.prompt_tokens, 500)

    def test_retries_429_and_raises_on_401(self) -> None:
        attempts = {"count": 0}
        sleeps: list[float] = []

        def retry_then_ok(req: urllib.request.Request, timeout: float):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return 429, {}, json.dumps({"error": {"message": "rate limited"}}).encode()
            return 200, {}, json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

        client = XAIClient(api_key="key", max_retries=2, transport=retry_then_ok, sleep_fn=sleeps.append)
        res = client.generate_architecture([{"role": "user", "content": "hi"}], model="grok-4.7")
        self.assertEqual(res.content, "ok")
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(sleeps, [1.0])

        def unauth(req: urllib.request.Request, timeout: float):
            return 401, {}, json.dumps({"error": {"message": "invalid api key"}}).encode()

        bad_client = XAIClient(api_key="bad", max_retries=2, transport=unauth, sleep_fn=sleeps.append)
        with self.assertRaises(XAIAPIError) as ctx:
            bad_client.generate_architecture([{"role": "user", "content": "hi"}], model="grok-4.7")
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertIn("invalid api key", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()
