"""Read saved study artifacts without importing the execution pipeline."""

import csv
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, TypeAdapter

from src.evaluation.citation_parser import extract_citation_order
from src.modules.utils.editing_policy import editable_manulife_urls, is_manulife_url
from src.scripts.freeze_corpus import read_records, verify_snapshot


class ArtifactError(ValueError):
    """An existing artifact is invalid or inconsistent."""


class ContextPassage(BaseModel):
    passage_id: str
    doc_id: str
    text: str
    score: float
    title: str = ""
    link: str = ""


class Generation(BaseModel):
    query: str
    response: str | None = None
    reasoning: str | None = None
    error: str | None = None
    context_passages: list[ContextPassage] = Field(default_factory=list)


RANKINGS = TypeAdapter(dict[str, list[tuple[str, float]]])
GENERATIONS = TypeAdapter(dict[str, Generation])


@lru_cache(maxsize=64)
def _json(path: Path, modified: int, size: int) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ArtifactError(f"{path.name}: expected a JSON object")
    return value


def read_json(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return _json(path, stat.st_mtime_ns, stat.st_size)


def optional_json(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.exists() else None


@lru_cache(maxsize=8)
def _records(path: Path, modified: int, size: int) -> list[dict[str, Any]]:
    return read_records(path.read_bytes(), path.name)


def records(path: Path) -> list[dict[str, Any]]:
    stat = path.stat()
    return _records(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4)
def _verify(path: Path, fingerprint: tuple[tuple[str, int, int], ...]) -> None:
    inventory = read_json(path / "manifest.json")["files"]
    present = {name for name, _, _ in fingerprint if name != "manifest.json"}
    if present == set(inventory):
        verify_snapshot(path)
        return
    for name in present:
        data = (path / name).read_bytes()
        expected = inventory[name]
        if hashlib.sha256(data).hexdigest() != expected["sha256"] or len(data) != expected["bytes"]:
            raise ArtifactError(f"Snapshot integrity check failed: {name}")


def domain(link: str) -> str:
    return urlsplit(link).hostname or ""


class ArtifactStore:
    def __init__(self, snapshot: Path, experiments: Path):
        self.snapshot = snapshot.resolve()
        self.experiments = experiments.resolve()

    def manifest(self) -> dict[str, Any]:
        manifest = read_json(self.snapshot / "manifest.json")
        if manifest.get("status") != "frozen" or not isinstance(manifest.get("files"), dict):
            raise ArtifactError("Expected a frozen snapshot with a file inventory")
        return manifest

    def study(self) -> dict[str, Any]:
        manifest = self.manifest()
        fingerprint = []
        missing = []
        for name in ["manifest.json", *manifest["files"]]:
            path = (self.snapshot / name).resolve()
            if not path.is_relative_to(self.snapshot):
                raise ArtifactError(f"Invalid snapshot inventory path: {name}")
            if not path.is_file():
                missing.append(name)
            else:
                stat = path.stat()
                fingerprint.append((name, stat.st_mtime_ns, stat.st_size))
        _verify(self.snapshot, tuple(fingerprint))
        return {
            "snapshot": manifest["snapshot"],
            "market": manifest.get("market", ""),
            "language": manifest.get("language", ""),
            "frozen_at": manifest.get("frozen_at"),
            "counts": manifest["counts"],
            "relevance_validation": manifest.get("relevance_validation", {}),
            "integrity": "unavailable" if missing else "verified",
            "missing_files": missing,
            "corpus_available": (self.snapshot / "documents.jsonl").is_file(),
        }

    def documents(self) -> dict[str, dict[str, Any]]:
        self.study()
        captures = self.snapshot / "documents.jsonl"
        if captures.is_file():
            result = {}
            for item in records(captures):
                if not isinstance(item.get("_id"), str) or item["_id"] in result:
                    raise ArtifactError("Corpus documents need unique string _id values")
                result[item["_id"]] = item
            return result
        # URL mappings are evidence, but cannot substitute for captured page content.
        result = {}
        for item in records(self.snapshot / "query_document_map.jsonl"):
            doc_id = item["document_id"]
            result.setdefault(doc_id, {
                "_id": doc_id, "link": item["link"], "aliases": [], "capture_missing": True,
            })
            if item["link"] not in result[doc_id]["aliases"]:
                result[doc_id]["aliases"].append(item["link"])
        return result

    def document_summaries(self) -> list[dict[str, Any]]:
        queries: dict[str, set[str]] = {}
        for item in records(self.snapshot / "query_document_map.jsonl"):
            queries.setdefault(item["document_id"], set()).add(item["query_id"])
        result = []
        for doc_id, item in self.documents().items():
            captured = not item.get("capture_missing", False)
            result.append({
                "id": doc_id,
                "title": item.get("title", ""),
                "link": item["link"],
                "domain": domain(item["link"]),
                "is_manulife": bool(editable_manulife_urls(item)),
                "captured": captured,
                "body_characters": len(item.get("body_text", "")) if captured else None,
                "missing_fields": [
                    field for field in ("title", "meta_description", "headings", "jsonld", "body_text")
                    if not item.get(field)
                ] if captured else None,
                "query_ids": sorted(queries.get(doc_id, set())),
            })
        return sorted(result, key=lambda row: (row["domain"], row["title"], row["id"]))

    def document(self, doc_id: str) -> dict[str, Any]:
        item = self.documents().get(doc_id)
        if item is None:
            raise FileNotFoundError(f"Document not found: {doc_id}")
        if item.get("capture_missing"):
            raise FileNotFoundError("Captured page unavailable; restore the approved snapshot")
        return item

    def run_paths(self) -> dict[str, Path]:
        snapshot = self.manifest()["snapshot"]
        paths = {}
        for config in sorted(self.experiments.rglob("study_config.json")):
            path = config.parent.resolve()
            if not path.is_relative_to(self.experiments):
                continue
            if read_json(config).get("snapshot") == snapshot:
                name = path.relative_to(self.experiments).as_posix()
                paths[hashlib.sha256(name.encode()).hexdigest()[:16]] = path
        return paths

    def run_path(self, run_id: str) -> Path:
        path = self.run_paths().get(run_id)
        if path is None:
            raise FileNotFoundError(f"Run not found: {run_id}")
        return path

    def runs(self) -> list[dict[str, Any]]:
        result = []
        for run_id, path in self.run_paths().items():
            config = read_json(path / "study_config.json")
            summary = optional_json(path / "run_summary.json")
            model = optional_json(path / "model_config.json")
            retrieval, rerank, generations = self.results(path)
            expected = {query["query_id"] for query in config.get("queries", [])}
            progress = {
                "retrieval": len(expected.intersection(retrieval)),
                "rerank": len(expected.intersection(rerank)),
                "generation": sum(
                    query_id in generations and not generations[query_id].error
                    and bool((generations[query_id].response or "").strip())
                    for query_id in expected
                ),
                "failed": sum(
                    query_id in generations and bool(generations[query_id].error)
                    for query_id in expected
                ),
            }
            if not expected:
                status = "not recorded"
            elif progress["failed"]:
                status = "failed"
            elif all(progress[phase] == len(expected) for phase in ("retrieval", "rerank", "generation")):
                status = "complete" if summary and summary.get("status") == "complete" and summary.get("query_count") == len(expected) else "awaiting_validation"
            else:
                status = "incomplete" if any(progress.values()) else "not_run"
            result.append({
                "id": run_id,
                "name": path.relative_to(self.experiments).as_posix(),
                "status": status,
                "query_count": len(config.get("queries", [])),
                "progress": progress,
                "retrieval_k": config.get("retrieval_k"),
                "generation_k": config.get("generation_k"),
                "reranker_provider": model.get("reranker_provider") if model else None,
                "score_kind": "azure_grade" if model and model.get("reranker_provider") == "azure" else "not_recorded",
                "snapshot_match": self._snapshot_match(config),
            })
        return sorted(result, key=lambda run: (-run["query_count"], run["name"]))

    def _snapshot_match(self, config: dict[str, Any]) -> str:
        recorded = config.get("snapshot_manifest_sha256")
        if recorded is None:
            return "not_recorded"
        actual = hashlib.sha256((self.snapshot / "manifest.json").read_bytes()).hexdigest()
        return "matched" if actual == recorded else "mismatch"

    def results(self, path: Path) -> tuple[
        dict[str, list[tuple[str, float]]],
        dict[str, list[tuple[str, float]]],
        dict[str, Generation],
    ]:
        baseline = path / "baseline"
        ranked = []
        for name in ("1_retrieval_results.json", "2_rerank_results.json"):
            raw = optional_json(baseline / name)
            value = RANKINGS.validate_python(raw) if raw is not None else {}
            for pairs in value.values():
                ids = [pair[0] for pair in pairs]
                if len(set(ids)) != len(ids) or any(not math.isfinite(pair[1]) for pair in pairs):
                    raise ArtifactError(f"{name}: duplicate passages or non-finite scores")
            ranked.append(value)
        raw = optional_json(baseline / "3_generation_results.json")
        generated = GENERATIONS.validate_python(raw) if raw is not None else {}
        for generation in generated.values():
            if generation.response is None and generation.error is None:
                raise ArtifactError("Generation artifact has neither a response nor an error")
        return ranked[0], ranked[1], generated

    def prompts(self, run_id: str) -> list[dict[str, Any]]:
        path = self.run_path(run_id)
        retrieval, rerank, generations = self.results(path)
        with (self.snapshot / "sources/prompt_bank.csv").open(encoding="utf-8", newline="") as stream:
            prompts = list(csv.DictReader(stream))
        result = []
        for prompt in prompts:
            query_id = prompt["id"]
            generation = generations.get(query_id)
            result.append({
                **prompt,
                "retrieval_status": "complete" if query_id in retrieval else "not_run",
                "rerank_status": "complete" if query_id in rerank else "not_run",
                "generation_status": (
                    "failed" if generation and generation.error else
                    "complete" if generation is not None else "not_run"
                ),
                "retrieved_count": len(retrieval.get(query_id, [])),
                "context_count": len(generation.context_passages) if generation else 0,
            })
        return result

    def prompt_results(self, run_id: str, query_id: str) -> dict[str, Any]:
        path = self.run_path(run_id)
        if self._snapshot_match(read_json(path / "study_config.json")) == "mismatch":
            raise ArtifactError("Run was recorded against a different snapshot manifest")
        prompt = next((item for item in self.prompts(run_id) if item["id"] == query_id), None)
        if prompt is None:
            raise FileNotFoundError(f"Prompt not found: {query_id}")
        retrieval, rerank, generated = self.results(path)
        generation = generated.get(query_id)
        contexts = generation.context_passages if generation else []
        context_positions = {item.passage_id: index for index, item in enumerate(contexts, 1)}
        if len(context_positions) != len(contexts):
            raise ArtifactError("Generation context contains duplicate passage IDs")
        raw_citations = extract_citation_order(generation.response or "") if generation else []
        citations = [position for position in raw_citations if 1 <= position <= len(contexts)]
        documents = self.documents()
        baseline = path / "baseline"
        cache = optional_json(baseline / "2_rerank_passage_texts.json")
        metadata = optional_json(baseline / "baseline_index/jsonl/metadata.json")
        mapping = metadata["chunk_to_doc"] if metadata else {}
        retrieval_ranks = {item[0]: index for index, item in enumerate(retrieval.get(query_id, []), 1)}
        rerank_ranks = {item[0]: index for index, item in enumerate(rerank.get(query_id, []), 1)}
        retrieval_scores = dict(retrieval.get(query_id, []))
        rerank_scores = dict(rerank.get(query_id, []))
        context_by_id = {item.passage_id: item for item in contexts}
        ids = list(dict.fromkeys([*retrieval_ranks, *rerank_ranks, *context_positions]))
        passages = []
        for passage_id in ids:
            context = context_by_id.get(passage_id)
            doc_id = mapping.get(passage_id) or (context.doc_id if context else None)
            if doc_id is None:
                parent, separator, index = passage_id.rpartition("_chunk_")
                if not separator or not index.isdigit():
                    raise ArtifactError(f"No parent document mapping for {passage_id}")
                doc_id = parent
            document = documents.get(doc_id, {})
            link = document.get("link") or (context.link if context else "")
            position = context_positions.get(passage_id)
            text = cache.get(passage_id) if cache is not None else None
            if text is not None and not isinstance(text, str):
                raise ArtifactError(f"Saved passage input must be text: {passage_id}")
            passages.append({
                "id": passage_id, "doc_id": doc_id,
                "title": document.get("title") or (context.title if context else ""),
                "link": link, "domain": domain(link),
                "is_manulife": bool(editable_manulife_urls(document)) if document else bool(link and is_manulife_url(link)),
                "retrieval_rank": retrieval_ranks.get(passage_id),
                "retrieval_score": retrieval_scores.get(passage_id),
                "rerank_rank": rerank_ranks.get(passage_id),
                "rerank_score": rerank_scores.get(passage_id),
                "context_position": position,
                "citation_rank": citations.index(position) + 1 if position in citations else None,
                "reranker_text": text,
                "generation_text": context.text if context else None,
            })
        return {
            "prompt": prompt,
            "passages": passages,
            "generation": generation.model_dump() if generation else None,
            "citation_order": [position for position in citations if 1 <= position <= len(contexts)],
            "invalid_citations": [position for position in raw_citations if not 1 <= position <= len(contexts)],
            "model_prompt": None,
            "mapping_source": "metadata" if metadata else "saved context / passage ID convention",
        }
