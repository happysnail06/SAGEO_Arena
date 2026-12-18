"""Judge unique Manulife question-document associations in a verified frozen snapshot."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.modules import ROOT_DIR
from src.modules.azure_llm import AzureBackendError, azure_deployment, azure_endpoint
from src.modules.relevance_judge import RUBRIC_VERSION, RelevanceJudge
from src.modules.utils.editing_policy import editable_manulife_urls
from src.scripts.freeze_corpus import digest, jsonl, read_records, verify_snapshot


LOGGER = logging.getLogger(__name__)


def load_pairs(
    snapshot: Path, query_ids: list[str] | None = None, limit: int | None = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    verify_snapshot(snapshot)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    documents = read_records((snapshot / "documents.jsonl").read_bytes(), "documents.jsonl")
    by_id = {}
    for document in documents:
        doc_id = document.get("_id")
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in by_id:
            raise ValueError("Snapshot documents require unique nonempty _id strings")
        by_id[doc_id] = document
    associations = read_records(
        (snapshot / "query_document_map.jsonl").read_bytes(), "query_document_map.jsonl",
    )
    questions = {}
    pairs = {}
    for row in associations:
        query_id, question, doc_id = row.get("query_id"), row.get("query"), row.get("document_id")
        if not all(isinstance(value, str) and value.strip()
                   for value in (query_id, question, doc_id)):
            raise ValueError("Associations require query_id, query, and document_id strings")
        if query_id in questions and questions[query_id] != question:
            raise ValueError(f"Conflicting question text for {query_id}")
        questions[query_id] = question
        if doc_id not in by_id:
            raise ValueError(f"Association references missing document {doc_id}")
        document = by_id[doc_id]
        if query_ids is not None and query_id not in query_ids:
            continue
        if editable_manulife_urls(document):
            body = document.get("body_text")
            if not isinstance(body, str) or not body.strip():
                raise ValueError(f"Document {doc_id!r} has no captured body text")
            pairs.setdefault((query_id, doc_id), (query_id, question, document))
    if query_ids is not None and set(query_ids) - questions.keys():
        raise ValueError(f"Unknown query IDs: {sorted(set(query_ids) - questions.keys())}")
    selected = list(pairs.values())
    if not selected:
        raise ValueError("No Manulife question-document pairs selected")
    return selected[:limit]


def run_judge(
    snapshot: Path, output_dir: Path,
    query_ids: list[str] | None = None, limit: int | None = None,
) -> dict[str, Any]:
    if output_dir.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("Judge output must be outside the frozen snapshot")
    if output_dir.exists():
        raise ValueError(f"{output_dir} already exists; choose a fresh output directory")
    pairs = load_pairs(snapshot, query_ids, limit)
    manifest_hash = digest((snapshot / "manifest.json").read_bytes())
    config = {
        "rubric_version": RUBRIC_VERSION,
        "azure_endpoint": azure_endpoint(),
        "judge_deployment": azure_deployment("judge"),
        "api": "chat_completions",
        "snapshot_manifest_sha256": manifest_hash,
        "selection": "unique Manulife-owned pairs in query_document_map.jsonl",
        "query_ids": query_ids,
        "limit": limit,
        "pipeline_enforced": False,
    }
    judge = RelevanceJudge()
    try:
        judge.llm.validate_auth()
        results = []
        for query_id, question, document in pairs:
            result = judge.judge(query_id, question, document).model_dump()
            results.append(result)
            LOGGER.info("%s / %s: %s", query_id, document["_id"], result["classification"])
    finally:
        judge.close()
    verify_snapshot(snapshot)
    if digest((snapshot / "manifest.json").read_bytes()) != manifest_hash:
        raise ValueError("Snapshot manifest changed during judging")
    qualified = [row for row in results if row["qualified"]]
    config.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judged_pairs": len(results), "qualified_pairs": len(qualified),
    })
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".judge-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        (staging / "judgments.jsonl").write_bytes(jsonl(results))
        (staging / "qualified_pairs.jsonl").write_bytes(jsonl(qualified))
        (staging / "judge_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        if output_dir.exists():
            raise ValueError(f"{output_dir} appeared during judging; refusing to replace it")
        staging.rename(output_dir)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT_DIR / "data/corpus/hk_en_tavily_v1_frozen",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--query-ids", nargs="+")
    parser.add_argument("--limit", type=int, help="Maximum unique question-document pairs")
    parser.add_argument("--check", action="store_true", help="Verify inputs without model calls")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.check and args.output_dir is None:
        parser.error("--output-dir is required unless --check is used")
    try:
        if args.check:
            pairs = load_pairs(args.snapshot, args.query_ids, args.limit)
            LOGGER.info("Verified inputs: %d Manulife pairs selected; no model calls", len(pairs))
        else:
            config = run_judge(args.snapshot, args.output_dir, args.query_ids, args.limit)
            LOGGER.info("Saved %d judgments (%d qualified) to %s",
                        config["judged_pairs"], config["qualified_pairs"], args.output_dir)
    except (OSError, ValueError, AzureBackendError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
