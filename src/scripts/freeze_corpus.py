"""Deduplicate successful crawls into a read-only, traceable corpus snapshot."""

import argparse
import csv
import hashlib
import io
import json
import logging
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.crawling import CORPUS_DIR, DATA_DIR, ROOT_DIR


LOGGER = logging.getLogger(__name__)
CONTENT_FIELDS = (
    "title", "meta_description", "headings", "jsonld", "body_text", "metatags",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_records(data: bytes, name: str) -> list[dict[str, Any]]:
    records = []
    for line, text in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        record = json.loads(text)
        if not isinstance(record, dict):
            raise ValueError(f"{name}:{line}: expected a JSON object")
        records.append(record)
    return records


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    query_id, link = record.get("query_id"), record.get("link")
    if not isinstance(query_id, str) or not query_id or not isinstance(link, str) or not link:
        raise ValueError("Every crawl/search record needs nonempty query_id and link strings")
    return query_id, link


def content_hash(record: dict[str, Any]) -> str:
    for field in CONTENT_FIELDS:
        value = record.get(field)
        expected = list if field in {"headings", "jsonld", "metatags"} else str
        if not isinstance(value, expected):
            raise ValueError(f"{record.get('link')}: invalid extracted field {field}")
    if not record["body_text"].strip():
        raise ValueError(f"{record['link']}: empty body text")
    content = {field: record[field] for field in CONTENT_FIELDS}
    return digest(json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def jsonl(records: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")


def deduplicate(
    records: list[dict[str, Any]],
    searches: dict[tuple[str, str], dict[str, Any]],
    prompts: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    first_by_url = {}
    hashes = []
    for index, record in enumerate(records):
        record_key(record)
        hashes.append(content_hash(record))
        first_by_url.setdefault(record["link"], index)

    by_hash = {}
    documents = []
    url_to_document = {}
    for url, index in first_by_url.items():
        fingerprint = hashes[index]
        if fingerprint not in by_hash:
            original = records[index]
            document = {
                key: value for key, value in original.items()
                if key not in {"query_id", "query", "_id"}
            }
            document.update({
                "_id": f"hkdoc_{fingerprint}",
                "content_sha256": fingerprint,
                "aliases": [],
            })
            by_hash[fingerprint] = document
            documents.append(document)
        document = by_hash[fingerprint]
        document["aliases"].append(url)
        url_to_document[url] = document

    associations = []
    conflicts = []
    for index, record in enumerate(records):
        key = record_key(record)
        search = searches[key]
        prompt = prompts[key[0]]
        document = url_to_document[key[1]]
        association = {
            "query_id": key[0],
            "query": prompt["prompt"],
            "market": prompt["market"],
            "dimension": prompt["dimension"],
            "dimension_name": prompt["dimension_name"],
            "language": prompt["language"],
            "document_id": document["_id"],
            "link": key[1],
            "search_rank": search["search_rank"],
            "searched_at": search["searched_at"],
            "source_record": index + 1,
            "captured_content_sha256": hashes[index],
        }
        associations.append(association)
        if hashes[index] != document["content_sha256"]:
            conflicts.append({
                **association,
                "retained_content_sha256": document["content_sha256"],
                "retained_source_record": first_by_url[key[1]] + 1,
                "resolution": "first_stored_capture",
            })
    return documents, associations, conflicts


def verify_snapshot(output_dir: Path) -> dict[str, Any]:
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen":
        raise ValueError("Snapshot manifest does not have frozen status")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Snapshot manifest has no file inventory")
    for name, metadata in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid snapshot file path: {name}")
        data = (output_dir / relative).read_bytes()
        if digest(data) != metadata["sha256"] or len(data) != metadata["bytes"]:
            raise ValueError(f"Snapshot integrity check failed: {name}")
    return manifest


def freeze(
    corpus_path: Path,
    search_path: Path,
    error_path: Path,
    prompt_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"{output_dir} already exists; verify it or choose a new snapshot directory")
    sources = {
        "sources/crawl_documents.jsonl": corpus_path.read_bytes(),
        "sources/search_results.jsonl": search_path.read_bytes(),
        "sources/crawl_errors.jsonl": error_path.read_bytes(),
        "sources/prompt_bank.csv": prompt_path.read_bytes(),
    }
    records = read_records(sources["sources/crawl_documents.jsonl"], str(corpus_path))
    search_records = read_records(sources["sources/search_results.jsonl"], str(search_path))
    errors = read_records(sources["sources/crawl_errors.jsonl"], str(error_path))
    if not records or not search_records:
        raise ValueError("Cannot freeze an empty corpus or search database")

    reader = csv.DictReader(io.StringIO(sources["sources/prompt_bank.csv"].decode("utf-8-sig")))
    fields = {"id", "prompt", "market", "dimension", "dimension_name", "language"}
    if reader.fieldnames is None or not fields.issubset(reader.fieldnames):
        raise ValueError("Prompt bank is missing required columns")
    prompts = {}
    for prompt in reader:
        if None in prompt or any(not prompt.get(field) for field in fields):
            raise ValueError("Prompt bank has missing values or malformed rows")
        if prompt["id"] in prompts:
            raise ValueError(f"Duplicate prompt ID: {prompt['id']}")
        if prompt["market"] != "Hong Kong" or prompt["language"] != "English":
            raise ValueError("Only Hong Kong / English prompt banks are supported")
        prompts[prompt["id"]] = prompt

    searches = {}
    for search in search_records:
        key = record_key(search)
        if key in searches:
            raise ValueError(f"Duplicate search association: {key}")
        if key[0] not in prompts or search.get("query") != prompts[key[0]]["prompt"]:
            raise ValueError(f"Search prompt mismatch: {key}")
        rank = search.get("search_rank")
        if type(rank) is not int or rank < 1 or not isinstance(search.get("searched_at"), str):
            raise ValueError(f"Missing or invalid search provenance: {key}")
        searches[key] = search
    outcomes = [record_key(row) for row in records + errors]
    if len(set(outcomes)) != len(outcomes) or set(outcomes) != set(searches):
        raise ValueError("Every search association must have exactly one success or failure")
    if any(row.get("query") != searches[record_key(row)]["query"] for row in records + errors):
        raise ValueError("Crawl query text does not match search provenance")
    if any(not isinstance(row.get("reason"), str) or not row["reason"] for row in errors):
        raise ValueError("Every crawl failure needs an explicit reason")

    documents, associations, conflicts = deduplicate(records, searches, prompts)
    files = {
        **sources,
        "documents.jsonl": jsonl(documents),
        "query_document_map.jsonl": jsonl(associations),
        "capture_conflicts.jsonl": jsonl(conflicts),
    }
    successful = Counter(row["query_id"] for row in associations)
    failed = Counter(row["query_id"] for row in errors)
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "snapshot": output_dir.name,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "market": "Hong Kong",
        "language": "English",
        "relevance_validation": {
            "english": "unverified",
            "hong_kong": "unverified",
            "policy": "retain_all_successful_crawls_without_relevance_filtering",
        },
        "deduplication": {
            "policy": "exact_url_then_identical_full_extracted_content",
            "url_normalization": "none",
            "content_fields": list(CONTENT_FIELDS),
            "content_normalization": "JSON object keys sorted; field values unchanged",
            "version_resolution": "first_stored_capture_in_source_file",
            "near_duplicate_merging": False,
            "document_id": "hkdoc_<SHA-256 of extracted content>",
        },
        "counts": {
            "prompts": len(prompts),
            "search_associations": len(search_records),
            "successful_crawl_records": len(records),
            "failed_crawl_records": len(errors),
            "unique_successful_urls": len({row["link"] for row in records}),
            "frozen_documents": len(documents),
            "successful_prompt_url_associations": len(associations),
            "duplicate_records_removed": len(records) - len(documents),
            "conflicting_capture_records": len(conflicts),
        },
        "per_prompt": {
            query_id: {
                "successful_url_associations": successful[query_id],
                "unique_documents": len({
                    row["document_id"] for row in associations if row["query_id"] == query_id
                }),
                "failed_url_associations": failed[query_id],
            }
            for query_id in prompts
        },
        "files": {
            name: {"sha256": digest(data), "bytes": len(data)}
            for name, data in files.items()
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".freeze-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for name, data in files.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        verify_snapshot(staging)
        if output_dir.exists():
            raise ValueError(f"{output_dir} appeared during freezing; refusing to replace it")
        staging.rename(output_dir)
    for path in output_dir.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    (output_dir / "sources").chmod(0o555)
    output_dir.chmod(0o555)
    return verify_snapshot(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", type=Path, default=CORPUS_DIR / "documents_filtered_hk_en_tavily_v1.jsonl",
    )
    parser.add_argument(
        "--search-results", type=Path,
        default=DATA_DIR / "google_search_results" / "hk_en_tavily_v1" / "tavily_search_results.jsonl",
    )
    parser.add_argument(
        "--crawl-errors", type=Path, default=CORPUS_DIR / "crawl_errors_hk_en_tavily_v1.jsonl",
    )
    parser.add_argument("--prompt-bank", type=Path, default=ROOT_DIR / "assets" / "prompt_bank_hk_en.csv")
    parser.add_argument("--output-dir", type=Path, default=CORPUS_DIR / "hk_en_tavily_v1_frozen")
    parser.add_argument("--verify", action="store_true", help="Verify an existing snapshot without changing it")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.verify:
            manifest = verify_snapshot(args.output_dir)
        else:
            manifest = freeze(
                args.corpus, args.search_results, args.crawl_errors, args.prompt_bank, args.output_dir,
            )
        LOGGER.info("Verified snapshot %s: %s", args.output_dir, manifest["counts"])
    except (OSError, ValueError, KeyError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
