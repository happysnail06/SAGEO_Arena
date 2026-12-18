import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.modules.utils.editing_policy import (
    editable_manulife_urls, is_manulife_url, require_manulife_document,
)
from src.scripts.build_editing_inventory import build_inventory, publish_inventory
from src.scripts.freeze_corpus import digest, jsonl


class EditingPolicyTests(unittest.TestCase):
    def test_accepts_regional_hosts_and_real_subdomains(self):
        for url in (
            "https://manulife.com/about",
            "https://WWW.MANULIFE.COM.HK/en/",
            "https://scmpf.manulife.com.hk/",
            "https://www.manulife.com.mo/",
            "http://manulife.com.:80/about",
        ):
            with self.subTest(url=url):
                self.assertTrue(is_manulife_url(url))

    def test_rejects_url_text_mentions_and_lookalike_hosts(self):
        for url in (
            "https://aia.com.hk/about/manulife.com",
            "https://example.com/?url=https://manulife.com.hk",
            "https://notmanulife.com/",
            "https://manulife.com.example.org/",
            "https://manulife.com.hk.example.org/",
            "https://manulife.com@aia.com.hk/",
        ):
            with self.subTest(url=url):
                self.assertFalse(is_manulife_url(url))

    def test_invalid_urls_raise_instead_of_becoming_eligible(self):
        for url in ("", "/manulife.com", "file:///manulife.com", "https://"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                is_manulife_url(url)

    def test_preserved_alias_qualifies_document_and_guard_rejects_others(self):
        doc = {
            "_id": "doc1", "link": "https://example.com/article",
            "aliases": ["https://manulife.com.hk/article", "https://manulife.com.hk/article"],
        }
        self.assertEqual(editable_manulife_urls(doc), ["https://manulife.com.hk/article"])
        require_manulife_document(doc)
        with self.assertRaisesRegex(ValueError, "not eligible"):
            require_manulife_document({"_id": "doc2", "link": "https://aia.com.hk"})
        with self.assertRaises(ValueError):
            editable_manulife_urls({"link": "https://manulife.com", "aliases": [None]})

    def sample(self):
        docs = [{
            "_id": "doc1", "link": "https://manulife.com.hk/a",
            "aliases": ["https://manulife.com.hk/a", "https://manulife.com/a"],
            "title": "Example", "body_text": "Example content",
        }, {
            "_id": "doc2", "link": "https://aia.com.hk/a",
            "aliases": ["https://aia.com.hk/a"], "title": "Other", "body_text": "Other content",
        }]
        searches = [{"link": url} for url in (
            "https://manulife.com.hk/a", "https://manulife.com.hk/a",
            "https://manulife.com/a", "https://manulife.com.hk/failed", "https://aia.com.hk/a",
        )]
        failures = [{"link": "https://manulife.com.hk/failed"}]
        associations = [
            {"query_id": "q1", "document_id": "doc1", "link": "https://manulife.com.hk/a", "search_rank": 1},
            {"query_id": "q2", "document_id": "doc1", "link": "https://manulife.com.hk/a", "search_rank": 2},
            {"query_id": "q2", "document_id": "doc1", "link": "https://manulife.com/a", "search_rank": 3},
            {"query_id": "q2", "document_id": "doc2", "link": "https://aia.com.hk/a", "search_rank": 4},
        ]
        return docs, searches, failures, associations

    def test_inventory_distinguishes_urls_documents_and_prompt_associations(self):
        inputs = self.sample()
        original = json.dumps(inputs)
        policy, urls, associations = build_inventory(*inputs)
        self.assertEqual(policy["editable_document_ids"], ["doc1"])
        self.assertEqual(policy["counts"]["discovered_distinct_manulife_urls"], 3)
        self.assertEqual(policy["counts"]["discovered_manulife_search_associations"], 4)
        self.assertEqual(policy["counts"]["successful_distinct_manulife_urls"], 2)
        self.assertEqual(policy["counts"]["editable_frozen_documents"], 1)
        self.assertEqual(policy["counts"]["failed_distinct_manulife_urls"], 1)
        self.assertEqual(policy["counts"]["successful_manulife_url_associations"], 3)
        self.assertEqual([row["search_rank"] for row in associations], [1, 2, 3])
        self.assertEqual(urls[0]["query_ids"], "q1;q2")
        self.assertEqual(urls[0]["prompt_url_associations"], 2)
        self.assertFalse(policy["pipeline_enforced"])
        self.assertEqual(json.dumps(inputs), original)

    def test_publishes_policy_bound_to_snapshot_and_preserves_source_files(self):
        docs, searches, failures, associations = self.sample()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot, output = root / "snapshot", root / "editing"
            (snapshot / "sources").mkdir(parents=True)
            data = {
                "documents.jsonl": jsonl(docs), "sources/search_results.jsonl": jsonl(searches),
                "sources/crawl_errors.jsonl": jsonl(failures),
                "query_document_map.jsonl": jsonl(associations),
            }
            for name, content in data.items():
                (snapshot / name).write_bytes(content)
            manifest = {
                "status": "frozen", "snapshot": "snapshot",
                "relevance_validation": {"english": "unverified", "hong_kong": "unverified"},
                "files": {name: {"sha256": digest(content), "bytes": len(content)}
                          for name, content in data.items()},
            }
            (snapshot / "manifest.json").write_text(json.dumps(manifest))
            policy = publish_inventory(snapshot, output)
            self.assertEqual(policy["snapshot_manifest_sha256"], digest((snapshot / "manifest.json").read_bytes()))
            self.assertEqual(len(list(csv.DictReader(io.StringIO((output / "editable_urls.csv").read_text())))), 2)
            for name, content in data.items():
                self.assertEqual((snapshot / name).read_bytes(), content)
            with self.assertRaisesRegex(ValueError, "already exists"):
                publish_inventory(snapshot, output)
            (snapshot / "documents.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                publish_inventory(snapshot, root / "second")
            self.assertFalse((root / "second").exists())


if __name__ == "__main__":
    unittest.main()
