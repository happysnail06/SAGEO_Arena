"""Judge D2 comparison and D3 sentiment in saved generation results using Azure."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from src.evaluation.dimension_judge import (
    RUBRIC_VERSION, Dimension, DimensionJudge, summarize_judgments,
)
from src.modules import ROOT_DIR
from src.modules.azure_llm import AzureBackendError, azure_deployment, azure_endpoint
from src.modules.relevance_judge import NonemptyText


LOGGER = logging.getLogger(__name__)


class Prompt(BaseModel):
    id: NonemptyText
    dimension: str
    prompt: NonemptyText


class Generation(BaseModel):
    model_config = ConfigDict(strict=True)

    query: NonemptyText
    response: str | None = None
    error: str | None = None


GENERATIONS = TypeAdapter(dict[str, Generation])


def load_inputs(
    generations_path: Path, prompt_bank: Path, query_ids: list[str] | None = None,
) -> tuple[list[tuple[str, Dimension, str, str]], dict]:
    inputs = {
        "generations": generations_path.read_bytes(),
        "prompt_bank": prompt_bank.read_bytes(),
    }
    prompts = {}
    for row in csv.DictReader(io.StringIO(inputs["prompt_bank"].decode("utf-8-sig"))):
        prompt = Prompt.model_validate(row)
        if prompt.id in prompts:
            raise ValueError(f"Duplicate prompt ID: {prompt.id}")
        if prompt.dimension not in ("D1", "D2", "D3"):
            raise ValueError(f"Unsupported prompt dimension: {prompt.dimension}")
        prompts[prompt.id] = prompt
    generations = GENERATIONS.validate_json(inputs["generations"])
    if generations.keys() - prompts.keys():
        raise ValueError(f"Generation IDs absent from prompt bank: {sorted(generations.keys() - prompts.keys())}")
    selected_ids = list(generations) if query_ids is None else query_ids
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Duplicate query IDs in selection")
    selected = []
    skipped = []
    for query_id in selected_ids:
        if query_id not in prompts or query_id not in generations:
            raise ValueError(f"No prompt or generation for selected query: {query_id}")
        prompt = prompts[query_id]
        if prompt.dimension == "D1":
            if query_ids is not None:
                raise ValueError(f"{query_id}: D1 has no dimension judge")
            skipped.append(query_id)
            continue
        generation = generations[query_id]
        if generation.query != prompt.prompt:
            raise ValueError(f"{query_id}: generation question differs from prompt bank")
        if generation.error is not None or not generation.response or not generation.response.strip():
            raise ValueError(f"{query_id}: missing or failed generation; cannot judge")
        dimension: Dimension = "D2" if prompt.dimension == "D2" else "D3"
        selected.append((query_id, dimension, prompt.prompt, generation.response))
    if not selected:
        raise ValueError(
            "No D2 or D3 generated answers selected; generate comparison or reputation "
            "answers first, or select a generation artifact that contains them"
        )
    metadata = {
        "generations_path": str(generations_path.resolve()),
        "prompt_bank_path": str(prompt_bank.resolve()),
        "input_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()},
        "query_ids": [row[0] for row in selected],
        "skipped_d1_query_ids": skipped,
        "missing_generation_query_ids": [
            query_id for query_id, prompt in prompts.items()
            if prompt.dimension in ("D2", "D3") and query_id not in generations
        ],
    }
    return selected, metadata


def run_judge(
    generations_path: Path, prompt_bank: Path, output_dir: Path,
    query_ids: list[str] | None = None,
) -> dict:
    if output_dir.exists():
        raise ValueError(f"{output_dir} already exists; choose a fresh output directory")
    selected, metadata = load_inputs(generations_path, prompt_bank, query_ids)
    config = {
        **metadata,
        "rubric_version": RUBRIC_VERSION,
        "assessment_basis": "generated_answer_only",
        "azure_endpoint": azure_endpoint(),
        "judge_deployment": azure_deployment("judge"),
        "api": "chat_completions",
    }
    judge = DimensionJudge()
    per_query = {}
    try:
        judge.llm.validate_auth()
        for query_id, dimension, question, answer in selected:
            verdict = judge.judge(dimension, question, answer)
            per_query[query_id] = {
                "dimension": dimension, "query": question, **verdict.model_dump(),
            }
            LOGGER.info("%s: %s", query_id, verdict.label)
    finally:
        judge.close()
    for name, path in (("generations", generations_path), ("prompt_bank", prompt_bank)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["input_sha256"][name]:
            raise ValueError(f"{name} input changed during judging; refusing to publish")
    results = {
        "rubric_version": RUBRIC_VERSION,
        "metrics": summarize_judgments(per_query),
        "per_query": per_query,
    }
    config["created_at"] = datetime.now(timezone.utc).isoformat()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dimensions-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for name, data in (("dimension_evaluation.json", results), ("judge_config.json", config)):
            (staging / name).write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        if output_dir.exists():
            raise ValueError(f"{output_dir} appeared during judging; refusing to replace it")
        staging.rename(output_dir)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--prompt-bank", type=Path, default=ROOT_DIR / "assets/prompt_bank_hk_en.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--query-ids", nargs="+")
    parser.add_argument("--check", action="store_true", help="Validate saved inputs without model calls")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.check and args.output_dir is None:
        parser.error("--output-dir is required unless --check is used")
    try:
        if args.check:
            selected, metadata = load_inputs(args.generations, args.prompt_bank, args.query_ids)
            LOGGER.info("Verified %d answers; %d D2/D3 prompts lack generations; no model calls",
                        len(selected), len(metadata["missing_generation_query_ids"]))
        else:
            results = run_judge(args.generations, args.prompt_bank, args.output_dir, args.query_ids)
            LOGGER.info("Saved %d judgments to %s", len(results["per_query"]), args.output_dir)
    except (OSError, ValueError, AzureBackendError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
