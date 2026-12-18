"""Opt-in Azure OpenAI clients and benchmark configuration."""

from __future__ import annotations

import json
import os
import ssl
import threading
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import APIError, DefaultHttpxClient, OpenAI
from pydantic import BaseModel
import truststore

from src.modules import ROOT_DIR

load_dotenv(ROOT_DIR / ".env.local")

if TYPE_CHECKING:
    from azure.identity import DefaultAzureCredential

Output = TypeVar("Output", bound=BaseModel)


class AzureBackendError(RuntimeError):
    """An Azure service or authentication failure, not a document failure."""


def _provider(variable: str, default: str, choices: tuple[str, ...]) -> str:
    value = os.getenv(variable, default).strip().lower()
    if value not in choices:
        raise ValueError(f"{variable} must be one of {choices}, got {value!r}")
    return value


def llm_provider() -> str:
    return _provider("SAGEO_LLM_PROVIDER", "openai", ("openai", "azure"))


def reranker_provider() -> str:
    return _provider("SAGEO_RERANKER_PROVIDER", "qwen", ("qwen", "azure"))


def azure_endpoint() -> str:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip().rstrip("/")
    parts = urlsplit(endpoint)
    if (
        parts.scheme != "https" or not parts.hostname or parts.username
        or parts.password or parts.query or parts.fragment
        or parts.path not in ("", "/openai/v1")
    ):
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT must be an HTTPS resource URL or /openai/v1/ URL"
        )
    return endpoint if parts.path else f"{endpoint}/openai/v1"


def azure_deployment(role: str) -> str:
    deployment = (
        os.getenv(f"AZURE_OPENAI_{role.upper()}_DEPLOYMENT")
        or os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
    ).strip()
    if not deployment:
        raise ValueError(
            f"Set AZURE_OPENAI_{role.upper()}_DEPLOYMENT or AZURE_OPENAI_DEPLOYMENT"
        )
    return deployment


def azure_concurrency() -> int:
    value = os.getenv("SAGEO_AZURE_MAX_CONCURRENT", "4")
    try:
        concurrency = int(value)
    except ValueError as error:
        raise ValueError("SAGEO_AZURE_MAX_CONCURRENT must be a positive integer") from error
    if concurrency < 1:
        raise ValueError("SAGEO_AZURE_MAX_CONCURRENT must be a positive integer")
    return concurrency


def experiments_dir() -> Path:
    azure = llm_provider() == "azure" or reranker_provider() == "azure"
    default = "experiments/azure" if azure else "experiments"
    directory = os.getenv("SAGEO_EXPERIMENTS_DIR", default).strip()
    if not directory:
        raise ValueError("SAGEO_EXPERIMENTS_DIR must not be empty")
    return ROOT_DIR / directory


def ensure_run_config(directory: Path) -> None:
    """Prevent Azure runs from reusing checkpoints from different model settings."""
    llm = llm_provider()
    reranker = reranker_provider()
    if llm != "azure" and reranker != "azure":
        return
    config = {
        "llm_provider": llm,
        "reranker_provider": reranker,
        "azure_endpoint": azure_endpoint(),
        "api": "chat_completions",
    }
    if llm == "azure":
        config["generation_deployment"] = azure_deployment("generation")
        config["optimization_deployment"] = azure_deployment("optimization")
    if reranker == "azure":
        config["reranker_deployment"] = azure_deployment("reranker")
        config["reranker_rubric"] = "pointwise-0-4-v1"
    path = directory / "model_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(
                "Model settings differ from saved checkpoints. "
                "Use a new SAGEO_EXPERIMENTS_DIR and generate a matched baseline."
            )
        return
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(
            "Experiment directory contains untracked checkpoints. "
            "Use a new SAGEO_EXPERIMENTS_DIR for Azure."
        )
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


class AzureLLM:
    """Thread-safe structured chat calls with Azure credentials and bounded concurrency."""

    def __init__(self, role: str, max_retries: int = 5):
        self.model = azure_deployment(role)
        endpoint = azure_endpoint()
        self.concurrency = azure_concurrency()
        self._semaphore = threading.BoundedSemaphore(self.concurrency)
        self._credential: DefaultAzureCredential | None = None
        auth = _provider("AZURE_OPENAI_AUTH", "entra", ("entra", "key"))
        if auth == "key":
            key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
            if not key:
                raise ValueError("AZURE_OPENAI_API_KEY is required for key authentication")
            self.client = OpenAI(
                base_url=endpoint + "/", api_key=key, max_retries=max_retries, timeout=120,
                http_client=DefaultHttpxClient(
                    verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ),
            )
        else:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            self._credential = DefaultAzureCredential()
            token_provider = get_bearer_token_provider(
                self._credential, "https://cognitiveservices.azure.com/.default"
            )
            self.client = OpenAI(
                base_url=endpoint + "/", api_key=token_provider,
                max_retries=max_retries, timeout=120,
                http_client=DefaultHttpxClient(
                    verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ),
            )

    def parse(self, prompt: str, output_format: type[Output]) -> Output:
        from azure.core.exceptions import ClientAuthenticationError

        try:
            with self._semaphore:
                completion = self.client.chat.completions.parse(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=output_format,
                )
        except (APIError, ClientAuthenticationError) as error:
            raise AzureBackendError(
                f"Azure request failed for deployment {self.model}: {error}"
            ) from error
        if not completion.choices:
            raise ValueError("Azure returned no completion choices")
        choice = completion.choices[0]
        if choice.message.refusal:
            raise ValueError(f"Azure model refused: {choice.message.refusal}")
        if choice.finish_reason != "stop":
            raise ValueError(f"Incomplete Azure response: {choice.finish_reason}")
        if choice.message.parsed is None:
            raise ValueError("Azure returned no parsed structured output")
        return choice.message.parsed

    def validate_auth(self) -> None:
        from azure.core.exceptions import ClientAuthenticationError

        if self._credential is not None:
            try:
                self._credential.get_token("https://cognitiveservices.azure.com/.default")
            except ClientAuthenticationError as error:
                raise AzureBackendError(f"Azure authentication failed: {error}") from error

    def close(self) -> None:
        try:
            self.client.close()
        finally:
            if self._credential is not None:
                self._credential.close()
