import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.web.app import create_app


class AnalystApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.snapshot = root / "snapshot"
        self.run = root / "experiments/trial"
        self.baseline = self.run / "baseline"
        self.snapshot.mkdir()
        self.baseline.mkdir(parents=True)
        self.docs = [
            {
                "_id": "doc-a", "title": "Manulife source", "link": "https://www.manulife.com.hk/a",
                "meta_description": "Description", "headings": ["Heading"], "jsonld": [],
                "body_text": "Full captured body, not a passage.", "aliases": [],
            },
            {
                "_id": "doc-b", "title": "Other source", "link": "https://other.hk/b",
                "meta_description": "", "headings": [], "jsonld": [], "body_text": "Other body.",
                "aliases": [],
            },
        ]
        self.write_records("documents.jsonl", self.docs)
        self.write_records("query_document_map.jsonl", [
            {"query_id": "q1", "document_id": "doc-a", "link": self.docs[0]["link"]},
            {"query_id": "q2", "document_id": "doc-b", "link": self.docs[1]["link"]},
        ])
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=["id", "market", "language", "dimension_name", "prompt"])
        writer.writeheader()
        for query_id in ("q1", "q2"):
            writer.writerow({
                "id": query_id, "market": "Hong Kong", "language": "English",
                "dimension_name": "Recommendation", "prompt": f"Question {query_id}?",
            })
        self.write(self.snapshot / "sources/prompt_bank.csv", stream.getvalue())
        self.update_manifest()
        self.write_config()
        self.write_json(self.run / "model_config.json", {
            "reranker_provider": "azure", "azure_endpoint": "private endpoint not returned",
        })
        self.write_json(self.run / "run_summary.json", {"status": "complete"})
        self.write_json(self.baseline / "1_retrieval_results.json", {
            "q1": [["doc-a_chunk_0", .9], ["doc-a_chunk_1", .8], ["doc-b_chunk_0", .7]],
        })
        self.write_json(self.baseline / "2_rerank_results.json", {
            "q1": [["doc-b_chunk_0", .75], ["doc-a_chunk_1", .5], ["doc-a_chunk_0", .25]],
        })
        self.write_json(self.baseline / "2_rerank_passage_texts.json", {
            "doc-a_chunk_0": "Saved input zero", "doc-a_chunk_1": "Saved input one",
            "doc-b_chunk_0": "Saved input other",
        })
        self.generation = {
            "q1": {
                "query": "Question q1?", "response": "Invalid [9]. Other [1] then Manulife [2], again [1].",
                "context_passages": [
                    {"passage_id": "doc-b_chunk_0", "doc_id": "doc-b", "text": "<body>Saved B</body>", "score": .75},
                    {"passage_id": "doc-a_chunk_1", "doc_id": "doc-a", "text": "<body>Saved A</body>", "score": .5},
                ],
            },
        }
        self.write_json(self.baseline / "3_generation_results.json", self.generation)
        self.client = TestClient(create_app(self.snapshot, root / "experiments"))
        self.addCleanup(self.client.close)
        self.run_id = self.client.get("/api/runs").json()[0]["id"]

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_json(self, path, value):
        self.write(path, json.dumps(value))

    def write_records(self, name, items):
        self.write(self.snapshot / name, "".join(json.dumps(item) + "\n" for item in items))

    def update_manifest(self):
        files = {}
        for name in ("documents.jsonl", "query_document_map.jsonl", "sources/prompt_bank.csv"):
            data = (self.snapshot / name).read_bytes()
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        self.write_json(self.snapshot / "manifest.json", {
            "status": "frozen", "snapshot": "snapshot", "market": "Hong Kong", "language": "English",
            "counts": {"prompts": 2, "frozen_documents": 2, "failed_crawl_records": 0},
            "relevance_validation": {"english": "unverified", "hong_kong": "unverified"},
            "files": files,
        })

    def write_config(self):
        self.write_json(self.run / "study_config.json", {
            "snapshot": "snapshot",
            "snapshot_manifest_sha256": hashlib.sha256((self.snapshot / "manifest.json").read_bytes()).hexdigest(),
            "queries": [{"query_id": "q1"}],
        })

    def result(self):
        return self.client.get(f"/api/runs/{self.run_id}/prompts/q1")

    def test_keeps_passage_ranks_context_and_unique_citation_order_distinct(self):
        response = self.result()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["citation_order"], [1, 2])
        self.assertEqual(result["invalid_citations"], [9])
        passages = result["passages"]
        self.assertEqual(len(passages), 3)
        self.assertEqual([row["retrieval_rank"] for row in passages], [1, 2, 3])
        self.assertEqual([row["rerank_rank"] for row in passages], [3, 2, 1])
        self.assertIsNone(passages[0]["context_position"])
        self.assertIsNone(passages[0]["citation_rank"])
        self.assertEqual(passages[1]["context_position"], 2)
        self.assertEqual(passages[1]["citation_rank"], 2)
        self.assertEqual(passages[1]["reranker_text"], "Saved input one")
        self.assertEqual(passages[1]["generation_text"], "<body>Saved A</body>")
        self.assertIsNone(result["model_prompt"])

    def test_unprocessed_prompt_and_failed_generation_are_not_success(self):
        prompts = self.client.get(f"/api/runs/{self.run_id}/prompts").json()
        self.assertEqual(prompts[1]["generation_status"], "not_run")
        self.assertEqual(prompts[1]["retrieval_status"], "not_run")
        self.generation["q1"] = {"query": "Question q1?", "error": "Model request failed"}
        self.write_json(self.baseline / "3_generation_results.json", self.generation)
        result = self.result().json()
        self.assertEqual(result["prompt"]["generation_status"], "failed")
        self.assertEqual(result["generation"]["error"], "Model request failed")

    def test_missing_saved_passage_input_is_not_reconstructed_from_body(self):
        (self.baseline / "2_rerank_passage_texts.json").unlink()
        result = self.result().json()
        self.assertIsNone(result["passages"][0]["reranker_text"])
        self.assertIsNone(result["passages"][0]["generation_text"])

    def test_missing_corpus_allows_saved_results_and_explicit_mapping_only_browsing(self):
        (self.snapshot / "documents.jsonl").unlink()
        study = self.client.get("/api/study").json()
        self.assertEqual(study["integrity"], "unavailable")
        self.assertFalse(study["corpus_available"])
        documents = self.client.get("/api/documents").json()
        self.assertTrue(all(not row["captured"] for row in documents))
        self.assertEqual(self.client.get("/api/documents/doc-a").status_code, 404)
        self.assertEqual(self.result().status_code, 200)

    def test_changed_capture_is_rejected_even_if_other_snapshot_inputs_are_missing(self):
        (self.snapshot / "sources/prompt_bank.csv").unlink()
        self.write(self.snapshot / "documents.jsonl", "altered")
        response = self.client.get("/api/study")
        self.assertEqual(response.status_code, 422)
        self.assertIn("integrity check failed", response.json()["detail"])

    def test_malformed_and_duplicate_rankings_are_explicit_errors(self):
        for pairs in (
            [["doc-a_chunk_0", .9], ["doc-a_chunk_0", .8]],
            [["doc-a_chunk_0", float("nan")]],
            [["doc-a_chunk_0", "not a score"]],
        ):
            with self.subTest(pairs=pairs):
                self.write_json(self.baseline / "1_retrieval_results.json", {"q1": pairs})
                self.assertEqual(self.result().status_code, 422)

    def test_rejects_unknown_ids_and_mutation_routes(self):
        self.assertEqual(self.client.get("/api/runs/unknown/prompts").status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/prompts/unknown").status_code, 404)
        self.assertEqual(self.client.post("/api/documents/doc-a", json={}).status_code, 405)

    def test_snapshot_mismatch_blocks_linking_run_to_current_corpus(self):
        self.write_json(self.run / "study_config.json", {
            "snapshot": "snapshot", "snapshot_manifest_sha256": "different snapshot",
        })
        self.assertEqual(self.client.get("/api/runs").json()[0]["snapshot_match"], "mismatch")
        self.assertEqual(self.result().status_code, 422)

    def test_manulife_filter_uses_all_approved_domains_and_preserved_aliases(self):
        self.docs[0]["link"] = "https://www.manulife.com/a"
        self.docs[1]["aliases"] = ["https://www.manulife.com.mo/alias"]
        self.write_records("documents.jsonl", self.docs)
        self.update_manifest()
        self.write_config()
        summaries = self.client.get("/api/documents").json()
        self.assertTrue(all(row["is_manulife"] for row in summaries))
        self.assertTrue(all(row["is_manulife"] for row in self.result().json()["passages"]))

    def test_run_progress_refreshes_from_checkpoints_without_trusting_stale_summary(self):
        config_path = self.run / "study_config.json"
        config = json.loads(config_path.read_text())
        config["queries"].append({"query_id": "q2"})
        self.write_json(config_path, config)
        self.write_json(self.run / "run_summary.json", {"status": "complete", "query_count": 1})
        run = self.client.get("/api/runs").json()[0]
        self.assertEqual(run["status"], "incomplete")
        self.assertEqual(run["progress"], {"retrieval": 1, "rerank": 1, "generation": 1, "failed": 0})
        for name in ("1_retrieval_results.json", "2_rerank_results.json"):
            path = self.baseline / name
            value = json.loads(path.read_text())
            value["q2"] = [["doc-b_chunk_0", .75]]
            self.write_json(path, value)
        self.generation["q2"] = {"query": "Question q2?", "response": "Answer.[1]"}
        self.write_json(self.baseline / "3_generation_results.json", self.generation)
        self.assertEqual(self.client.get("/api/runs").json()[0]["status"], "awaiting_validation")
        self.write_json(self.run / "run_summary.json", {"status": "complete", "query_count": 2})
        run = self.client.get("/api/runs").json()[0]
        self.assertEqual(run["status"], "complete")
        self.assertEqual(run["progress"]["generation"], 2)

    def test_document_fields_and_relevance_are_returned_without_exposing_configuration(self):
        before = (self.snapshot / "documents.jsonl").read_bytes()
        self.assertEqual(self.client.get("/api/study").json()["integrity"], "verified")
        summaries = self.client.get("/api/documents").json()
        self.assertEqual({row["id"]: row["query_ids"] for row in summaries}, {"doc-a": ["q1"], "doc-b": ["q2"]})
        self.assertEqual(self.client.get("/api/documents/doc-a").json()["body_text"], self.docs[0]["body_text"])
        self.assertNotIn("private endpoint", self.client.get("/api/runs").text)
        self.assertEqual((self.snapshot / "documents.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
