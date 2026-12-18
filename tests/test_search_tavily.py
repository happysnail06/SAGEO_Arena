import csv
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from src.scripts import search_tavily as tavily


class TavilySearchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "results"
        self.prompts = tavily.load_prompts(tavily.ROOT_DIR / "assets" / "prompt_bank_hk_en.csv")

    def run_with_transport(self, prompts, handler, **kwargs):
        client_class = httpx.Client
        with (
            patch.object(
                tavily.httpx, "Client",
                side_effect=lambda **settings: client_class(
                    transport=httpx.MockTransport(handler), **settings
                ),
            ),
            patch.dict("os.environ", {"TAVILY_API_KEY": "test-key"}),
        ):
            tavily.run_searches(prompts, self.output, **kwargs)

    def response(self, count=20):
        return {
            "results": [
                {"url": f"https://example.hk/page/{i}", "title": f"Page {i}",
                 "content": "English snippet", "score": 1 - i / 100}
                for i in range(count)
            ],
            "request_id": "test-request",
        }

    def test_full_bank_exports_twenty_ranked_urls_per_prompt(self):
        requests = []

        def handler(request):
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            payload = json.loads(request.content)
            self.assertEqual(payload["max_results"], 20)
            self.assertEqual(payload["language"], "en")
            self.assertTrue(payload["filter_by_language"])
            self.assertFalse(payload["auto_parameters"])
            self.assertNotIn("country", payload)
            requests.append(payload)
            return httpx.Response(200, json=self.response())

        self.run_with_transport(self.prompts, handler)
        self.assertEqual([request["query"] for request in requests],
                         [prompt.prompt for prompt in self.prompts])
        records = [json.loads(line) for line in
                   (self.output / "tavily_search_results.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 600)
        for index, prompt in enumerate(self.prompts):
            group = records[index * 20:(index + 1) * 20]
            self.assertEqual([row["search_rank"] for row in group], list(range(1, 21)))
            self.assertTrue(all(row["query_id"] == prompt.id for row in group))
            self.assertTrue(all(row["query"] == prompt.prompt for row in group))
            self.assertTrue(all(row["link"] and row["dataset"] == "hk_insurance" for row in group))
        with (self.output / "tavily_search_urls.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 600)
        checkpoint = (self.output / "responses" / f"{self.prompts[0].id}.json").read_text()
        self.assertNotIn("test-key", checkpoint)
        self.assertEqual(json.loads(checkpoint)["response"], self.response())

    def test_resume_needs_no_key_and_rejects_changed_prompt_or_settings(self):
        prompt = self.prompts[0]
        self.run_with_transport([prompt], lambda request: httpx.Response(200, json=self.response()))
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(tavily.httpx.Client, "post", side_effect=AssertionError("network used")),
        ):
            tavily.run_searches([prompt], self.output)
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                tavily.run_searches([replace(prompt, prompt=prompt.prompt + " More detail?")], self.output)
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                tavily.run_searches([prompt], self.output, search_depth="advanced")

    def test_short_and_empty_results_are_saved_without_padding(self):
        for count in (3, 0):
            with self.assertLogs(tavily.LOGGER, level="WARNING") as logs:
                self.run_with_transport(
                    self.prompts[:1],
                    lambda request: httpx.Response(200, json=self.response(count)),
                    force=True,
                )
            self.assertIn(f"returned {count}/20", logs.output[0])
            lines = (self.output / "tavily_search_results.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), count)
            self.assertTrue((self.output / "responses" / f"{self.prompts[0].id}.json").exists())

    def test_failure_keeps_successful_checkpoint_and_resume_searches_only_pending(self):
        queries = []

        def handler(request):
            queries.append(json.loads(request.content)["query"])
            return httpx.Response(200, json=self.response()) if len(queries) == 1 else httpx.Response(401)

        with self.assertRaisesRegex(RuntimeError, f"{self.prompts[1].id}: Tavily HTTP 401"):
            self.run_with_transport(self.prompts[:2], handler)
        self.assertFalse((self.output / "responses" / f"{self.prompts[1].id}.json").exists())
        self.assertEqual(len((self.output / "tavily_search_results.jsonl").read_text().splitlines()), 20)
        queries.clear()

        def resume(request):
            queries.append(json.loads(request.content)["query"])
            return httpx.Response(200, json=self.response())

        self.run_with_transport(self.prompts[:2], resume)
        self.assertEqual(queries, [self.prompts[1].prompt])
        self.assertEqual(len((self.output / "tavily_search_results.jsonl").read_text().splitlines()), 40)

    def test_transient_errors_retry_but_auth_errors_do_not(self):
        for status, expected_calls in ((429, 3), (503, 3), (401, 1)):
            calls = []

            def handler(request):
                calls.append(request)
                return httpx.Response(status, headers={"Retry-After": "0"})

            with patch.object(tavily.time, "sleep"), self.assertRaisesRegex(RuntimeError, str(status)):
                self.run_with_transport(self.prompts[:1], handler)
            self.assertEqual(len(calls), expected_calls)
            self.assertFalse((self.output / "responses").exists())

    def test_invalid_response_is_not_checkpointed(self):
        for response in ({}, {"results": [{"url": "file:///private"}]}, {"results": [None]}):
            with self.assertRaises(ValueError):
                self.run_with_transport(
                    self.prompts[:1], lambda request: httpx.Response(200, json=response)
                )
            self.assertFalse((self.output / "responses").exists())

    def test_missing_key_fails_before_network(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
            tavily.run_searches(self.prompts[:1], self.output)

    def test_cli_loads_env_with_local_and_environment_precedence(self):
        root = Path(self.temporary.name)
        (root / ".env").write_text("TAVILY_API_KEY=test-env-value\n")
        for local, inherited, expected in (
            (False, None, "test-env-value"),
            (True, None, "test-local-value"),
            (True, "test-inherited-value", "test-inherited-value"),
        ):
            with self.subTest(local=local, inherited=inherited):
                if local:
                    (root / ".env.local").write_text("TAVILY_API_KEY=test-local-value\n")
                observed = []
                with (
                    patch.object(tavily, "ROOT_DIR", root),
                    patch.object(tavily, "load_prompts", return_value=self.prompts),
                    patch.object(
                        tavily, "run_searches",
                        side_effect=lambda *args: observed.append(os.environ["TAVILY_API_KEY"]),
                    ),
                    patch.dict("os.environ", {"TAVILY_API_KEY": inherited} if inherited else {}, clear=True),
                    patch("sys.argv", ["search_tavily", "--limit", "1"]),
                ):
                    tavily.main()
                self.assertEqual(observed, [expected])

    def test_csv_rejects_duplicate_ids_missing_cells_and_wrong_market(self):
        original = (tavily.ROOT_DIR / "assets" / "prompt_bank_hk_en.csv").read_text().splitlines()
        path = Path(self.temporary.name) / "prompts.csv"
        for rows, error in (
            ([original[0], original[1], original[1]], "duplicate prompt ID"),
            ([original[0], "HK-EN-D1-001,Hong Kong"], "missing values"),
            ([original[0], original[1].replace(",Hong Kong,", ",Singapore,")], "only Hong Kong"),
            ([original[0], original[1].replace("HK-EN-D1-001", "../unsafe")], "invalid prompt ID"),
        ):
            path.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, error):
                tavily.load_prompts(path)


if __name__ == "__main__":
    unittest.main()
