"""Search the Hong Kong prompt bank with Tavily and export crawler input."""

import argparse
import csv
import io
import json
import logging
import os
import re
import ssl
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import truststore
from dotenv import load_dotenv

from src.crawling import DATA_DIR, ROOT_DIR
from src.modules.utils.artifacts import atomic_write


LOGGER = logging.getLogger(__name__)
SEARCH_URL = "https://api.tavily.com/search"
MAX_RESULTS = 20


@dataclass(frozen=True)
class Prompt:
    id: str
    market: str
    dimension: str
    dimension_name: str
    language: str
    prompt: str


def load_prompts(path: Path) -> list[Prompt]:
    prompts = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(Prompt.__dataclass_fields__)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: required columns are {', '.join(sorted(required))}")
        for line, row in enumerate(reader, start=2):
            if None in row or any(
                row.get(field) is None or not row[field].strip() for field in required
            ):
                raise ValueError(f"{path}:{line}: missing values or malformed CSV row")
            prompt = Prompt(**{field: row[field].strip() for field in required})
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", prompt.id):
                raise ValueError(f"{path}:{line}: invalid prompt ID {prompt.id!r}")
            if prompt.id in seen:
                raise ValueError(f"{path}:{line}: duplicate prompt ID {prompt.id}")
            if prompt.market != "Hong Kong" or prompt.language != "English":
                raise ValueError(f"{path}:{line}: only Hong Kong / English prompts are supported")
            if prompt.dimension not in {"D1", "D2", "D3"} or "hong kong" not in prompt.prompt.lower():
                raise ValueError(f"{path}:{line}: invalid dimension or missing Hong Kong query context")
            seen.add(prompt.id)
            prompts.append(prompt)
    if not prompts:
        raise ValueError(f"{path}: prompt bank is empty")
    return prompts


def search_parameters(prompt: Prompt, search_depth: str) -> dict[str, Any]:
    return {
        "query": prompt.prompt,
        "topic": "general",
        "search_depth": search_depth,
        "max_results": MAX_RESULTS,
        "language": "en",
        "filter_by_language": True,
        "auto_parameters": False,
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
        "include_usage": True,
    }


def validate_response(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict) or not isinstance(response.get("results"), list):
        raise ValueError("Tavily response must contain a results array")
    if len(response["results"]) > MAX_RESULTS:
        raise ValueError(f"Tavily returned more than {MAX_RESULTS} results")
    for rank, result in enumerate(response["results"], start=1):
        if not isinstance(result, dict) or not isinstance(result.get("url"), str):
            raise ValueError(f"Tavily result {rank} is missing a URL")
        url = urlsplit(result["url"])
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"Tavily result {rank} has an invalid HTTP(S) URL")
    return response


def search(client: httpx.Client, parameters: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(3):
        response = client.post(SEARCH_URL, json=parameters)
        if (response.status_code == 429 or response.status_code >= 500) and attempt < 2:
            delay = 2 ** attempt
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = min(int(retry_after), 60)
            LOGGER.warning("Tavily HTTP %s; retrying in %ss", response.status_code, delay)
            time.sleep(delay)
            continue
        response.raise_for_status()
        return validate_response(response.json())
    raise RuntimeError("Tavily retry attempts exhausted")


def result_records(checkpoint: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = checkpoint["prompt"]
    records = []
    for rank, result in enumerate(checkpoint["response"]["results"], start=1):
        records.append({
            "query_id": prompt["id"],
            "query": prompt["prompt"],
            "dataset": "hk_insurance",
            "market": prompt["market"],
            "dimension": prompt["dimension"],
            "dimension_name": prompt["dimension_name"],
            "language": prompt["language"],
            "domain": urlsplit(result["url"]).hostname,
            "link": result["url"],
            "title": result.get("title", ""),
            "snippet": result.get("content", ""),
            "score": result.get("score"),
            "search_rank": rank,
            "searched_at": checkpoint["searched_at"],
            "provider": "tavily",
        })
    return records


def export_results(output_dir: Path, checkpoints: list[dict[str, Any]]) -> None:
    records = [record for checkpoint in checkpoints for record in result_records(checkpoint)]
    atomic_write(
        output_dir / "tavily_search_results.jsonl",
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[
        "query_id", "market", "dimension", "language", "query",
        "search_rank", "link", "title", "score", "searched_at",
    ], extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    atomic_write(output_dir / "tavily_search_urls.csv", stream.getvalue())


def run_searches(
    prompts: list[Prompt],
    output_dir: Path,
    search_depth: str = "basic",
    force: bool = False,
) -> None:
    cached = {}
    for prompt in prompts:
        path = output_dir / "responses" / f"{prompt.id}.json"
        if path.exists() and not force:
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            if (
                checkpoint["prompt"] != asdict(prompt)
                or checkpoint["request"] != search_parameters(prompt, search_depth)
            ):
                raise ValueError(
                    f"{prompt.id}: checkpoint differs from prompt/settings; "
                    "use a new --output-dir or --force"
                )
            validate_response(checkpoint["response"])
            cached[prompt.id] = checkpoint

    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if len(cached) < len(prompts) and not api_key:
        raise ValueError("Set TAVILY_API_KEY in .env.local, .env or the environment before searching")

    checkpoints = []
    with httpx.Client(
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=60,
        verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
    ) as client:
        for prompt in prompts:
            if prompt.id in cached:
                checkpoint = cached[prompt.id]
                LOGGER.info("%s: reusing saved response", prompt.id)
            else:
                LOGGER.info("%s: searching Tavily", prompt.id)
                parameters = search_parameters(prompt, search_depth)
                try:
                    response = search(client, parameters)
                except httpx.HTTPStatusError as exc:
                    raise RuntimeError(
                        f"{prompt.id}: Tavily HTTP {exc.response.status_code}; "
                        "check API access, credits and rate limits"
                    ) from None
                except httpx.RequestError as exc:
                    raise RuntimeError(
                        f"{prompt.id}: Tavily transport failure ({type(exc).__name__}); "
                        "rerun to resume"
                    ) from None
                checkpoint = {
                    "prompt": asdict(prompt),
                    "request": parameters,
                    "searched_at": datetime.now(timezone.utc).isoformat(),
                    "response": response,
                }
                atomic_write(
                    output_dir / "responses" / f"{prompt.id}.json",
                    json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
                )
            count = len(checkpoint["response"]["results"])
            if count < MAX_RESULTS:
                LOGGER.warning("%s: returned %s/%s results", prompt.id, count, MAX_RESULTS)
            checkpoints.append(checkpoint)
            export_results(output_dir, checkpoints)
    LOGGER.info("Saved %s prompt responses to %s", len(checkpoints), output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT_DIR / "assets" / "prompt_bank_hk_en.csv")
    parser.add_argument(
        "--output-dir", type=Path,
        default=DATA_DIR / "google_search_results" / "hk_en_tavily_v1",
    )
    parser.add_argument("--search-depth", choices=["basic", "advanced"], default="basic")
    parser.add_argument("--limit", type=int, help="Search only the first N prompts")
    parser.add_argument("--force", action="store_true", help="Replace selected responses (uses credits)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv(ROOT_DIR / ".env.local")
    load_dotenv(ROOT_DIR / ".env")
    try:
        prompts = load_prompts(args.input)
        if args.limit is not None:
            prompts = prompts[:args.limit]
        run_searches(prompts, args.output_dir, args.search_depth, args.force)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
