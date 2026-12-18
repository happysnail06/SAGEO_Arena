"""Build Manulife editing candidates without modifying the frozen corpus."""

import argparse
import csv
import io
import json
import logging
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.crawling import CORPUS_DIR, DATA_DIR
from src.modules.utils.editing_policy import MANULIFE_DOMAINS, editable_manulife_urls, is_manulife_url
from src.scripts.freeze_corpus import digest, jsonl, read_records, verify_snapshot


LOGGER = logging.getLogger(__name__)


def build_inventory(
    documents: list[dict[str, Any]],
    searches: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    associations: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    eligible = []
    for document in documents:
        urls = editable_manulife_urls(document)
        if urls:
            if not isinstance(document.get("_id"), str) or not document["_id"]:
                raise ValueError("Eligible documents must have a stable _id")
            eligible.append((document, urls))
    ids = [document["_id"] for document, _ in eligible]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate eligible document IDs")
    eligible_ids = set(ids)
    eligible_associations = [row for row in associations if row["document_id"] in eligible_ids]
    by_url = {}
    for row in eligible_associations:
        by_url.setdefault(row["link"], []).append(row)
    inventory = []
    for document, urls in eligible:
        for url in urls:
            inventory.append({
                "document_id": document["_id"],
                "editable_url": url,
                "hostname": urlsplit(url).hostname,
                "primary_url": document["link"],
                "title": document["title"],
                "body_words": len(document["body_text"].split()),
                "query_ids": ";".join(sorted({row["query_id"] for row in by_url.get(url, [])})),
                "prompt_url_associations": len(by_url.get(url, [])),
            })
    discovered = [row for row in searches if is_manulife_url(row["link"])]
    failed = [row for row in failures if is_manulife_url(row["link"])]
    successful_urls = {row["editable_url"] for row in inventory}
    policy = {
        "schema_version": 1,
        "purpose": "editing_candidate_eligibility",
        "pipeline_enforced": False,
        "allowed_domains": list(MANULIFE_DOMAINS),
        "matching": "exact hostname or dot-delimited subdomain; HTTP(S) only; case insensitive",
        "document_eligibility": "primary URL or any preserved alias matches",
        "nonmatching_content": "retain for retrieval, reranking and answer generation",
        "editable_document_ids": ids,
        "counts": {
            "discovered_distinct_manulife_urls": len({row["link"] for row in discovered}),
            "discovered_manulife_search_associations": len(discovered),
            "successful_distinct_manulife_urls": len(successful_urls),
            "editable_frozen_documents": len(ids),
            "failed_distinct_manulife_urls": len({row["link"] for row in failed}),
            "failed_manulife_search_associations": len(failed),
            "successful_manulife_url_associations": sum(
                is_manulife_url(row["link"]) for row in eligible_associations
            ),
            "all_eligible_document_associations": len(eligible_associations),
        },
        "successful_url_hosts": dict(Counter(row["hostname"] for row in inventory)),
    }
    return policy, inventory, eligible_associations


def publish_inventory(snapshot: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"{output_dir} already exists; choose a new output directory")
    manifest = verify_snapshot(snapshot)

    def read(name: str) -> list[dict[str, Any]]:
        return read_records((snapshot / name).read_bytes(), name)

    policy, inventory, associations = build_inventory(
        read("documents.jsonl"), read("sources/search_results.jsonl"),
        read("sources/crawl_errors.jsonl"), read("query_document_map.jsonl"),
    )
    policy.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "snapshot": manifest["snapshot"],
        "snapshot_manifest_sha256": digest((snapshot / "manifest.json").read_bytes()),
        "relevance_validation": manifest["relevance_validation"],
    })
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[
        "document_id", "editable_url", "hostname", "primary_url",
        "title", "body_words", "query_ids", "prompt_url_associations",
    ])
    writer.writeheader()
    writer.writerows(inventory)
    files = {
        "editable_urls.csv": stream.getvalue().encode("utf-8"),
        "eligible_query_document_map.jsonl": jsonl(associations),
    }
    policy["files"] = {
        name: {"sha256": digest(data), "bytes": len(data)} for name, data in files.items()
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".editing-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for name, data in files.items():
            (staging / name).write_bytes(data)
        (staging / "editing_policy.json").write_text(
            json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        if output_dir.exists():
            raise ValueError(f"{output_dir} appeared during export; refusing to replace it")
        staging.rename(output_dir)
    verify_snapshot(snapshot)
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=CORPUS_DIR / "hk_en_tavily_v1_frozen")
    parser.add_argument(
        "--output-dir", type=Path, default=DATA_DIR / "editing" / "hk_en_tavily_v1_manulife",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        policy = publish_inventory(args.snapshot, args.output_dir)
        LOGGER.info("Saved editing inventory to %s: %s", args.output_dir, policy["counts"])
        if not policy["editable_document_ids"]:
            LOGGER.warning("No frozen documents qualify for Manulife editing")
    except (OSError, ValueError, KeyError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
