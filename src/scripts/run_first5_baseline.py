"""Run the first five (or all 30) prompts against the frozen HK corpus."""

import argparse
import asyncio
import importlib.metadata
import json
import math
import os
import sys
import time

from src.evaluation.citation_parser import extract_citation_order
from src.modules import ROOT_DIR
from src.modules.azure_llm import ensure_run_config, llm_provider, reranker_provider
from src.modules.reranker import run_azure_rerank
from src.modules.retriever_bm25 import CHUNK_SIZE, CHUNK_OVERLAP
from src.modules.utils.artifacts import atomic_write
from src.scripts import run_baseline as baseline
from src.scripts.freeze_corpus import digest, read_records, verify_snapshot
from src.scripts.search_tavily import load_prompts

SNAPSHOT = ROOT_DIR / "data/corpus/hk_en_tavily_v1_frozen"
OUTPUT = ROOT_DIR / os.getenv(
    "SAGEO_TRIAL_OUTPUT_DIR", "experiments/azure_hk_first5_generation_run"
)
BASELINE = OUTPUT / "baseline"
POLICY = ROOT_DIR / "data/editing/hk_en_tavily_v1_manulife/editing_policy.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def inputs(all_prompts: bool = False):
    if llm_provider() != "azure" or reranker_provider() != "azure":
        raise ValueError("This GMAI GEO Simulation study requires both model providers to be azure")
    manifest = verify_snapshot(SNAPSHOT)
    corpus_path = SNAPSHOT / "documents.jsonl"
    prompts_path = SNAPSHOT / "sources/prompt_bank.csv"
    documents = read_records(corpus_path.read_bytes(), str(corpus_path))
    if len(documents) != 380:
        raise ValueError(f"Expected 380 frozen documents, got {len(documents)}")
    mapping = {document["_id"]: index for index, document in enumerate(documents)}
    if len(mapping) != len(documents):
        raise ValueError("Frozen document IDs are not unique")
    prompts = load_prompts(prompts_path)
    expected = [
        f"HK-EN-D{dimension}-{number:03d}"
        for dimension in range(1, 4) for number in range(1, 11)
    ]
    if [prompt.id for prompt in prompts] != expected:
        raise ValueError("Frozen prompt order differs from the 30 study prompts")
    if not all_prompts:
        prompts = prompts[:5]
    queries = [
        {"query_id": prompt.id, "query": prompt.prompt, "dataset": "hk_insurance"}
        for prompt in prompts
    ]
    policy = read_json(POLICY)
    if policy["snapshot_manifest_sha256"] != digest((SNAPSHOT / "manifest.json").read_bytes()):
        raise ValueError("Editing inventory does not match the frozen snapshot")
    study = {
        "snapshot": manifest["snapshot"],
        "snapshot_manifest_sha256": policy["snapshot_manifest_sha256"],
        "corpus_sha256": digest(corpus_path.read_bytes()),
        "prompt_bank_sha256": digest(prompts_path.read_bytes()),
        "document_count": len(documents),
        "queries": queries,
        "retrieval_k": baseline.RETRIEVAL_K,
        "generation_k": baseline.GENERATION_K,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "phases": ["index", "retrieval", "rerank", "generation"],
        "optimization": False,
        "target_selection": False,
        "relevance_validation": manifest["relevance_validation"],
    }
    ensure_run_config(OUTPUT)
    study_path = OUTPUT / "study_config.json"
    if study_path.exists() and read_json(study_path) != study:
        raise ValueError("Study inputs differ; choose a new SAGEO_TRIAL_OUTPUT_DIR")
    write_json(study_path, study)
    runtime = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "java_home": os.environ.get("JAVA_HOME"),
        "java_tool_options": os.environ.get("JAVA_TOOL_OPTIONS"),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "pyserini", "openai", "langchain-openai", "langchain-core", "torch", "tiktoken"
            )
        },
    }
    runtime_path = OUTPUT / "runtime_config.json"
    if runtime_path.exists() and read_json(runtime_path) != runtime:
        raise ValueError("Runtime differs; choose a new SAGEO_TRIAL_OUTPUT_DIR")
    write_json(runtime_path, runtime)
    BASELINE.mkdir(exist_ok=True)
    print(f"Verified {len(documents)} documents and {len(queries)} frozen prompts", flush=True)
    return documents, mapping, queries, policy


def timed(name, action):
    print(f"\n--- {name} ---", flush=True)
    start = time.perf_counter()
    value = action()
    path = OUTPUT / "phase_timings.json"
    timings = read_json(path) if path.exists() else {}
    timings.setdefault(name, round(time.perf_counter() - start, 3))
    write_json(path, timings)
    verify_snapshot(SNAPSHOT)
    print(f"Completed {name}", flush=True)
    return value


def report(documents, queries, policy):
    retrieval = read_json(BASELINE / "1_retrieval_results.json")
    reranked = read_json(BASELINE / "2_rerank_results.json")
    generated = read_json(BASELINE / "3_generation_results.json")
    chunk_to_doc = baseline.load_chunk_to_doc(BASELINE)
    expected = {query["query_id"] for query in queries}
    for name, results in (("retrieval", retrieval), ("rerank", reranked), ("generation", generated)):
        if set(results) != expected:
            raise ValueError(f"{name} does not contain exactly the {len(queries)} study prompt IDs")
    eligible = set(policy["editable_document_ids"])
    rows = []
    for query in queries:
        query_id = query["query_id"]
        candidates = retrieval[query_id]
        ranking = reranked[query_id]
        result = generated[query_id]
        if len(candidates) != baseline.RETRIEVAL_K:
            raise ValueError(f"Expected 100 retrieval passages for {query_id}")
        if len({pair[0] for pair in candidates}) != len(candidates):
            raise ValueError(f"Duplicate retrieval passages for {query_id}")
        if sorted(pair[0] for pair in candidates) != sorted(pair[0] for pair in ranking):
            raise ValueError(f"Reranking lost or added passages for {query_id}")
        scores = [pair[1] for pair in ranking]
        if not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
            raise ValueError(f"Invalid reranker scores for {query_id}")
        if scores != sorted(scores, reverse=True):
            raise ValueError(f"Reranking is not descending for {query_id}")
        if result.get("error") or not result.get("response", "").strip():
            raise ValueError(f"Generation failed for {query_id}: {result.get('error')}")
        context = result["context_passages"]
        if [passage["passage_id"] for passage in context] != [
            pair[0] for pair in ranking[:baseline.GENERATION_K]
        ]:
            raise ValueError(f"Generation context order differs from reranking for {query_id}")
        citations = extract_citation_order(result["response"])
        if not citations or any(index < 1 or index > len(context) for index in citations):
            raise ValueError(f"Missing or out-of-range citations for {query_id}")
        rows.append({
            "query_id": query_id,
            "query": query["query"],
            "retrieved_passages": len(candidates),
            "reranked_passages": len(ranking),
            "context_passages": len(context),
            "unique_context_documents": len({passage["doc_id"] for passage in context}),
            "manulife_retrieved_passages": sum(
                chunk_to_doc[pair[0]] in eligible for pair in candidates
            ),
            "manulife_best_retrieval_rank": next(
                (rank for rank, pair in enumerate(candidates, 1)
                 if chunk_to_doc[pair[0]] in eligible), None
            ),
            "manulife_best_rerank_rank": next(
                (rank for rank, pair in enumerate(ranking, 1)
                 if chunk_to_doc[pair[0]] in eligible), None
            ),
            "rerank_score_distribution": {
                str(score): scores.count(score) for score in sorted(set(scores), reverse=True)
            },
            "citation_order": citations,
            "manulife_context_positions": [
                index for index, passage in enumerate(context, 1)
                if passage["doc_id"] in eligible
            ],
            "manulife_cited_context_positions": [
                index for index in citations if context[index - 1]["doc_id"] in eligible
            ],
            "response_words": len(result["response"].split()),
        })
    if (BASELINE / "4_targets.json").exists() or (OUTPUT / "body").exists():
        raise ValueError("Unexpected target-selection or optimization artifacts")
    verify_snapshot(SNAPSHOT)
    summary = {
        "status": "complete",
        "snapshot": SNAPSHOT.name,
        "frozen_documents": len(documents),
        "indexed_body_chunks": len(chunk_to_doc),
        "query_count": len(queries),
        "logical_reranking_requests": sum(row["reranked_passages"] for row in rows),
        "logical_generation_requests": len(rows),
        "retry_count": "not recorded",
        "optimization": False,
        "target_selection": False,
        "frozen_snapshot_verified_after_run": True,
        "phase_timings_seconds": read_json(OUTPUT / "phase_timings.json"),
        "queries": rows,
    }
    write_json(OUTPUT / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["inputs", "index", "retrieval", "rerank", "generation", "report", "all"],
        default="all",
    )
    parser.add_argument(
        "--all-prompts", action="store_true",
        help="Run all 30 frozen prompts instead of the first five; use a matching fresh output root.",
    )
    args = parser.parse_args()
    documents, mapping, queries, policy = inputs(args.all_prompts)
    if args.phase == "inputs":
        return
    if args.phase in ("index", "all"):
        timed("index", lambda: baseline.run_index_phase(documents, BASELINE))
    if args.phase in ("retrieval", "all"):
        chunks = baseline.load_chunk_to_doc(BASELINE)
        timed("retrieval", lambda: baseline.run_retrieval_phase(queries, BASELINE, chunks))
    if args.phase in ("rerank", "all"):
        chunks = baseline.load_chunk_to_doc(BASELINE)
        retrieval = read_json(BASELINE / "1_retrieval_results.json")
        texts = baseline.load_or_build_passage_texts(retrieval, documents, mapping, chunks, BASELINE)
        pairs = [(query["query_id"], query["query"], retrieval[query["query_id"]]) for query in queries]
        timed("rerank", lambda: run_azure_rerank(
            pairs, texts, BASELINE / "2_rerank_results.json", save_interval=1
        ))
    if args.phase in ("generation", "all"):
        chunks = baseline.load_chunk_to_doc(BASELINE)
        reranked = read_json(BASELINE / "2_rerank_results.json")
        timed("generation", lambda: asyncio.run(baseline.run_generation_phase(
            queries, reranked, documents, mapping, chunks, BASELINE
        )))
    if args.phase in ("report", "all"):
        report(documents, queries, policy)


if __name__ == "__main__":
    main()
