import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from src.modules import azure_llm, relevance_judge
from src.modules.azure_llm import AzureBackendError
from src.modules.relevance_judge import RelevanceJudge, RelevanceVerdict
from src.scripts import judge_relevance
from src.scripts.freeze_corpus import digest, jsonl


class RelevanceJudgeTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {
            "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/",
            "AZURE_OPENAI_DEPLOYMENT": "shared-model",
            "AZURE_OPENAI_JUDGE_DEPLOYMENT": "judge-model",
            "AZURE_OPENAI_AUTH": "key",
            "AZURE_OPENAI_API_KEY": "test-key",
        })
        environment.start()
        self.addCleanup(environment.stop)
        client = patch.object(azure_llm, "OpenAI")
        self.client_constructor = client.start()
        self.addCleanup(client.stop)
        http = patch.object(azure_llm, "DefaultHttpxClient")
        http.start()
        self.addCleanup(http.stop)
        self.client = self.client_constructor.return_value
        self.document = {
            "_id": "d1", "link": "https://www.manulife.com.hk/en/family",
            "title": "Family life cover", "meta_description": "Hong Kong families",
            "headings": ["Benefits"], "jsonld": [{"name": "Family cover"}],
            "body_text": "Life insurance with protection for parents and young children.",
        }
        self.question = "What life insurance can protect a family with young children in Hong Kong?"

    def respond(self, relevant, reason="The page describes life protection for families."):
        self.client.chat.completions.parse.return_value = SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    parsed=RelevanceVerdict(relevant=relevant, reason=reason), refusal=None,
                ),
                finish_reason="stop",
            ),
        ])

    def test_question_specific_decisions_use_existing_azure_client_and_full_content(self):
        original = json.dumps(self.document)
        judge = RelevanceJudge()
        self.addCleanup(judge.close)
        self.respond(True)
        result = judge.judge("q1", self.question, self.document)
        self.assertTrue(result.qualified)
        self.assertEqual(result.classification, "relevant_and_qualified")
        self.assertEqual(result.relevance, "relevant")
        request = self.client.chat.completions.parse.call_args.kwargs
        self.assertEqual(request["model"], "judge-model")
        self.assertIs(request["response_format"], RelevanceVerdict)
        self.assertEqual(
            self.client_constructor.call_args.kwargs["base_url"],
            "https://example.openai.azure.com/openai/v1/",
        )
        payload = json.loads(request["messages"][0]["content"].split("Input JSON:\n", 1)[1])
        self.assertEqual(payload["question"], self.question)
        for field in ("title", "meta_description", "headings", "jsonld", "body_text"):
            self.assertEqual(payload["webpage"][field], self.document[field])
        self.respond(False, "Family life cover does not explain travel insurance.")
        result = judge.judge("q2", "Which travel insurance covers baggage?", self.document)
        self.assertFalse(result.qualified)
        self.assertEqual(result.classification, "not_qualified")
        self.assertEqual(result.relevance, "not_relevant")
        self.assertEqual(json.dumps(self.document), original)

    def test_ownership_gate_rejects_lookalikes_and_accepts_preserved_alias(self):
        judge = RelevanceJudge()
        self.addCleanup(judge.close)
        document = {**self.document, "link": "https://manulife.com.hk.example.org/"}
        result = judge.judge("q1", self.question, document)
        self.assertFalse(result.qualified)
        self.assertEqual(result.relevance, "not_evaluated")
        self.client.chat.completions.parse.assert_not_called()
        self.respond(True)
        document["aliases"] = [self.document["link"]]
        self.assertTrue(judge.judge("q1", self.question, document).qualified)

    def test_judge_deployment_falls_back_to_shared_deployment(self):
        with patch.dict(os.environ, {"AZURE_OPENAI_JUDGE_DEPLOYMENT": ""}):
            judge = RelevanceJudge()
            self.addCleanup(judge.close)
            self.respond(True)
            judge.judge("q1", self.question, self.document)
        request = self.client.chat.completions.parse.call_args.kwargs
        self.assertEqual(request["model"], "shared-model")

    def test_invalid_inputs_and_model_failures_are_not_negative_decisions(self):
        judge = RelevanceJudge()
        self.addCleanup(judge.close)
        for question, document in (
            (" ", self.document), (self.question, {**self.document, "_id": ""}),
            (self.question, {**self.document, "body_text": " "}),
            (self.question, {**self.document, "link": "/relative"}),
        ):
            with self.subTest(question=question, document=document), self.assertRaises(ValueError):
                judge.judge("q1", question, document)
        self.client.chat.completions.parse.assert_not_called()
        with patch.object(judge.llm, "parse", side_effect=AzureBackendError("unavailable")):
            with self.assertRaisesRegex(AzureBackendError, "unavailable"):
                judge.judge("q1", self.question, self.document)
        self.client.chat.completions.parse.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(refusal="refused"), finish_reason="stop"),
        ])
        with self.assertRaisesRegex(ValueError, "refused"):
            judge.judge("q1", self.question, self.document)
        for fields in (
            {"relevant": "true", "reason": "Evidence"},
            {"relevant": True, "reason": " "},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                RelevanceVerdict(**fields)

    def snapshot(self, root):
        snapshot = root / "snapshot"
        snapshot.mkdir()
        documents = [self.document, {
            **self.document, "_id": "third-party", "link": "https://example.com/",
        }]
        rows = [
            {"query_id": "q1", "query": self.question, "document_id": "d1"},
            {"query_id": "q1", "query": self.question, "document_id": "d1"},
            {"query_id": "q1", "query": self.question, "document_id": "third-party"},
            {"query_id": "q2", "query": "Travel insurance?", "document_id": "d1"},
        ]
        files = {"documents.jsonl": jsonl(documents), "query_document_map.jsonl": jsonl(rows)}
        for name, content in files.items():
            (snapshot / name).write_bytes(content)
        (snapshot / "manifest.json").write_text(json.dumps({
            "status": "frozen",
            "files": {name: {"sha256": digest(content), "bytes": len(content)}
                      for name, content in files.items()},
        }))
        return snapshot

    def test_batch_deduplicates_pairs_publishes_only_qualified_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = self.snapshot(root)
            before = {path.name: path.read_bytes() for path in snapshot.iterdir()}
            self.assertEqual(len(judge_relevance.load_pairs(snapshot)), 2)
            self.assertEqual(len(judge_relevance.load_pairs(snapshot, ["q1"], 1)), 1)
            for query_ids, limit in ((["unknown"], None), (None, 0)):
                with self.assertRaises(ValueError):
                    judge_relevance.load_pairs(snapshot, query_ids, limit)
            with patch.object(relevance_judge.AzureLLM, "parse", side_effect=[
                RelevanceVerdict(relevant=True, reason="Family protection benefits."),
                RelevanceVerdict(relevant=False, reason="No travel insurance evidence."),
            ]) as parse:
                config = judge_relevance.run_judge(snapshot, root / "output")
            self.assertEqual(parse.call_count, 2)
            self.assertEqual(config["judged_pairs"], 2)
            self.assertEqual(config["qualified_pairs"], 1)
            qualified = [json.loads(line) for line in
                         (root / "output/qualified_pairs.jsonl").read_text().splitlines()]
            self.assertEqual([row["query_id"] for row in qualified], ["q1"])
            self.assertEqual(config["snapshot_manifest_sha256"], digest(before["manifest.json"]))
            self.assertEqual({path.name: path.read_bytes() for path in snapshot.iterdir()}, before)
            with self.assertRaisesRegex(ValueError, "already exists"):
                judge_relevance.run_judge(snapshot, root / "output")
            self.client.close.assert_called_once()

    def test_batch_failure_and_corrupt_snapshot_publish_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = self.snapshot(root)
            with self.assertRaisesRegex(ValueError, "outside the frozen snapshot"):
                judge_relevance.run_judge(snapshot, snapshot / "judgments")
            self.client_constructor.assert_not_called()
            with patch.object(relevance_judge.AzureLLM, "parse", side_effect=[
                RelevanceVerdict(relevant=True, reason="Family protection."),
                AzureBackendError("service failure"),
            ]):
                with self.assertRaisesRegex(AzureBackendError, "service failure"):
                    judge_relevance.run_judge(snapshot, root / "failed")
            self.assertFalse((root / "failed").exists())
            self.client.close.assert_called_once()
            self.client_constructor.reset_mock()
            (snapshot / "documents.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                judge_relevance.run_judge(snapshot, root / "corrupt")
            self.client_constructor.assert_not_called()
            self.assertFalse((root / "corrupt").exists())


if __name__ == "__main__":
    unittest.main()
