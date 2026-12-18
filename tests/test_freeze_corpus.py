import csv
import json
import stat
import tempfile
import unittest
from pathlib import Path

from src.scripts import freeze_corpus as freezer


class FreezeCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.output = self.root / "frozen"
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(self.restore_permissions)
        self.corpus = self.root / "corpus.jsonl"
        self.search = self.root / "search.jsonl"
        self.errors = self.root / "errors.jsonl"
        self.prompts = self.root / "prompts.csv"
        with self.prompts.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "id", "market", "dimension", "dimension_name", "language", "prompt",
            ])
            writer.writeheader()
            for query_id in ("HK-EN-D1-001", "HK-EN-D2-001"):
                writer.writerow({
                    "id": query_id, "market": "Hong Kong", "dimension": query_id[6:8],
                    "dimension_name": "Test dimension", "language": "English",
                    "prompt": f"Test question in Hong Kong {query_id}?",
                })

    def restore_permissions(self):
        if self.output.exists():
            self.output.chmod(0o755)
            for path in self.output.rglob("*"):
                path.chmod(0o755 if path.is_dir() else 0o644)

    def document(self, query_id, link, body="Same body", title="Same title"):
        return {
            "query_id": query_id, "query": f"Test question in Hong Kong {query_id}?",
            "link": link, "dataset": "hk_insurance", "domain": "example.hk",
            "title": title, "meta_description": "Description", "headings": ["Heading"],
            "jsonld": [{"b": 2, "a": 1}], "body_text": body, "metatags": [],
        }

    def write_inputs(self, docs, errors=None):
        errors = errors or []
        searches = [{
            "query_id": row["query_id"], "query": row["query"], "link": row["link"],
            "search_rank": index + 1, "searched_at": "2026-12-18T00:00:00+00:00",
        } for index, row in enumerate(docs + errors)]
        for path, records in ((self.corpus, docs), (self.search, searches), (self.errors, errors)):
            path.write_bytes(freezer.jsonl(records))

    def freeze(self):
        return freezer.freeze(self.corpus, self.search, self.errors, self.prompts, self.output)

    def read(self, name):
        return freezer.read_records((self.output / name).read_bytes(), name)

    def test_merges_url_and_full_content_duplicates_without_losing_associations(self):
        docs = [
            self.document("HK-EN-D1-001", "https://example.hk/a"),
            self.document("HK-EN-D2-001", "https://example.hk/a"),
            self.document("HK-EN-D2-001", "https://example.hk/alias"),
        ]
        self.write_inputs(docs)
        original = self.corpus.read_bytes()
        manifest = self.freeze()
        self.assertEqual(manifest["counts"]["frozen_documents"], 1)
        self.assertEqual(manifest["counts"]["successful_prompt_url_associations"], 3)
        document = self.read("documents.jsonl")[0]
        self.assertEqual(document["aliases"], ["https://example.hk/a", "https://example.hk/alias"])
        self.assertNotIn("query_id", document)
        associations = self.read("query_document_map.jsonl")
        self.assertEqual({row["document_id"] for row in associations}, {document["_id"]})
        self.assertEqual([row["source_record"] for row in associations], [1, 2, 3])
        self.assertEqual([row["search_rank"] for row in associations], [1, 2, 3])
        self.assertEqual(self.corpus.read_bytes(), original)
        self.assertEqual((self.output / "sources/crawl_documents.jsonl").read_bytes(), original)

    def test_same_body_with_different_structural_content_is_not_merged(self):
        self.write_inputs([
            self.document("HK-EN-D1-001", "https://example.hk/a", title="First title"),
            self.document("HK-EN-D2-001", "https://example.hk/b", title="Other title"),
        ])
        self.assertEqual(self.freeze()["counts"]["frozen_documents"], 2)

    def test_same_url_retains_first_capture_and_logs_later_versions(self):
        self.write_inputs([
            self.document("HK-EN-D1-001", "https://example.hk/a", body="First capture"),
            self.document("HK-EN-D2-001", "https://example.hk/a", body="Changed capture"),
        ])
        manifest = self.freeze()
        self.assertEqual(self.read("documents.jsonl")[0]["body_text"], "First capture")
        conflicts = self.read("capture_conflicts.jsonl")
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["source_record"], 2)
        self.assertEqual(conflicts[0]["retained_source_record"], 1)
        self.assertEqual(manifest["counts"]["conflicting_capture_records"], 1)

    def test_freeze_is_read_only_refuses_replacement_and_detects_changed_files(self):
        self.write_inputs([self.document("HK-EN-D1-001", "https://example.hk/a")])
        self.freeze()
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o555)
        corpus = self.output / "documents.jsonl"
        self.assertEqual(stat.S_IMODE(corpus.stat().st_mode), 0o444)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.freeze()
        corpus.chmod(0o644)
        corpus.write_bytes(b"altered\n")
        with self.assertRaisesRegex(ValueError, "integrity check failed"):
            freezer.verify_snapshot(self.output)

    def test_accounts_for_failures_and_marks_relevance_unverified(self):
        failure = {
            "query_id": "HK-EN-D2-001", "query": "Test question in Hong Kong HK-EN-D2-001?",
            "link": "https://example.hk/blocked", "reason": "HTTP 403",
        }
        self.write_inputs([self.document("HK-EN-D1-001", "https://example.hk/a")], [failure])
        manifest = self.freeze()
        self.assertEqual(manifest["counts"]["search_associations"], 2)
        self.assertEqual(manifest["per_prompt"]["HK-EN-D2-001"]["failed_url_associations"], 1)
        self.assertEqual(manifest["relevance_validation"]["english"], "unverified")
        self.assertEqual(manifest["relevance_validation"]["hong_kong"], "unverified")

    def test_missing_outcome_or_duplicate_association_fails_before_publication(self):
        self.write_inputs([self.document("HK-EN-D1-001", "https://example.hk/a")])
        self.corpus.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty corpus"):
            self.freeze()
        self.assertFalse(self.output.exists())
        self.write_inputs([
            self.document("HK-EN-D1-001", "https://example.hk/a"),
            self.document("HK-EN-D2-001", "https://example.hk/b"),
        ])
        first_record = self.corpus.read_bytes().splitlines(keepends=True)[0]
        self.corpus.write_bytes(first_record)
        with self.assertRaisesRegex(ValueError, "exactly one success or failure"):
            self.freeze()
        self.assertFalse(self.output.exists())
        duplicate = self.document("HK-EN-D1-001", "https://example.hk/a")
        self.write_inputs([duplicate, duplicate])
        with self.assertRaisesRegex(ValueError, "Duplicate search association"):
            self.freeze()
        self.assertFalse(self.output.exists())

    def test_document_id_is_independent_of_prompt_and_json_object_key_order(self):
        first = self.document("HK-EN-D1-001", "https://example.hk/a")
        other = self.document("HK-EN-D2-001", "https://example.hk/b")
        other["jsonld"] = [{"a": 1, "b": 2}]
        self.assertEqual(freezer.content_hash(first), freezer.content_hash(other))


if __name__ == "__main__":
    unittest.main()
