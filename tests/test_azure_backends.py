import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from azure.core.exceptions import ClientAuthenticationError
from openai import NotFoundError
from pydantic import ValidationError

from src.modules import ROOT_DIR
from src.modules import azure_llm, generator, optimizer, reranker

with patch.dict(os.environ, {"SAGEO_RERANKER_PROVIDER": "azure"}):
    from src.scripts import main as experiment
    from src.scripts import run_baseline as baseline


class AzureBackendTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            "SAGEO_LLM_PROVIDER": "azure",
            "SAGEO_RERANKER_PROVIDER": "azure",
            "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/",
            "AZURE_OPENAI_DEPLOYMENT": "test-deployment",
            "AZURE_OPENAI_AUTH": "key",
            "AZURE_OPENAI_API_KEY": "test-azure-key",
            "SAGEO_AZURE_MAX_CONCURRENT": "2",
        }
        self.environment = patch.dict(os.environ, self.env, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.client_patch = patch.object(azure_llm, "OpenAI")
        self.client_constructor = self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.http_patch = patch.object(azure_llm, "DefaultHttpxClient")
        self.http_patch.start()
        self.addCleanup(self.http_patch.stop)
        self.client = self.client_constructor.return_value
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    @staticmethod
    def completion(parsed=None, refusal=None, finish_reason="stop"):
        return SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(parsed=parsed, refusal=refusal),
                finish_reason=finish_reason,
            )
        ])

    def test_entra_auth_uses_token_provider_without_an_openai_key(self):
        with (
            patch.dict(os.environ, {"AZURE_OPENAI_AUTH": "entra"}),
            patch("azure.identity.DefaultAzureCredential") as credential,
            patch("azure.identity.get_bearer_token_provider") as provider,
        ):
            llm = azure_llm.AzureLLM("generation")
            settings = self.client_constructor.call_args.kwargs
            self.assertEqual(settings["base_url"], "https://example.openai.azure.com/openai/v1/")
            self.assertIs(settings["api_key"], provider.return_value)
            provider.assert_called_once_with(
                credential.return_value, "https://cognitiveservices.azure.com/.default"
            )
            llm.close()
            credential.return_value.close.assert_called_once()

    def test_invalid_configuration_fails_before_client_creation(self):
        cases = [
            {"AZURE_OPENAI_ENDPOINT": ""},
            {"AZURE_OPENAI_ENDPOINT": "http://example.openai.azure.com"},
            {"AZURE_OPENAI_ENDPOINT": "https://user:secret@example.com"},
            {"AZURE_OPENAI_ENDPOINT": "https://example.com/models"},
            {"AZURE_OPENAI_DEPLOYMENT": ""},
            {"AZURE_OPENAI_API_KEY": ""},
            {"SAGEO_AZURE_MAX_CONCURRENT": "0"},
            {"SAGEO_AZURE_MAX_CONCURRENT": "many"},
            {"AZURE_OPENAI_AUTH": "unknown"},
        ]
        for settings in cases:
            with self.subTest(settings=settings), patch.dict(os.environ, settings):
                with self.assertRaises(ValueError):
                    azure_llm.AzureLLM("generation")
        self.client_constructor.assert_not_called()

    def test_azure_generation_keeps_citations_and_schema_without_flex(self):
        parsed = generator.GenerationResponse(response="Supported answer.[1]", reasoning="Evidence")
        self.client.chat.completions.parse.return_value = self.completion(parsed)
        with patch.object(generator, "ChatOpenAI", side_effect=AssertionError("OpenAI backend used")):
            module = generator.GenerationModule()
            result = asyncio.run(module.generate_from_chunks(
                "Insurance question", [({"title": "Insurance guide"}, "Evidence body")]
            ))
        self.assertEqual(result, parsed)
        request = self.client.chat.completions.parse.call_args.kwargs
        self.assertEqual(request["model"], "test-deployment")
        self.assertIs(request["response_format"], generator.GenerationResponse)
        self.assertIn("[Document 1]", request["messages"][0]["content"])
        self.assertIn("<body>Evidence body</body>", request["messages"][0]["content"])
        self.assertNotIn("service_tier", request)
        self.assertNotIn("reasoning", request)
        module.close()
        self.client.close.assert_called_once()

    def test_optimization_preserves_document_identity_and_scope(self):
        document = {
            "_id": "doc-1", "link": "https://example.com",
            "title": "Original title", "meta_description": "Original description",
            "headings": ["Original heading"], "body_text": "Read-only body context",
            "jsonld": [],
        }
        fields = {
            "title": "Updated title", "meta_description": "Updated description",
            "headings": ["Updated heading"], "jsonld_text": "name: Insurance guide",
        }
        cases = [
            ("body", optimizer.BodyOutput(body_text="Updated body")),
            ("structured", optimizer.StructuredOutput(**fields)),
            ("all", optimizer.AllFieldsOutput(**fields, body_text="Updated body")),
        ]
        for scope, parsed in cases:
            with self.subTest(scope=scope):
                self.client.chat.completions.parse.return_value = self.completion(parsed)
                module = optimizer.DocumentOptimizer()
                result = asyncio.run(module.optimize_document(document, "fluency", scope))
                self.assertEqual(result["_id"], document["_id"])
                self.assertEqual(result["link"], document["link"])
                if scope == "body":
                    self.assertEqual(result["title"], document["title"])
                    self.assertEqual(result["jsonld"], document["jsonld"])
                else:
                    self.assertEqual(result["title"], "Updated title")
                    self.assertTrue(result["jsonld"])
                if scope == "structured":
                    self.assertEqual(result["body_text"], document["body_text"])
                else:
                    self.assertEqual(result["body_text"], "Updated body")
                module.close()
        self.assertEqual(document["title"], "Original title")
        self.assertEqual(document["body_text"], "Read-only body context")

    def test_refusals_incomplete_and_missing_outputs_raise(self):
        responses = [
            (self.completion(refusal="Rejected"), "refused"),
            (self.completion(finish_reason="length"), "Incomplete"),
            (self.completion(), "no parsed"),
            (SimpleNamespace(choices=[]), "no completion"),
        ]
        llm = azure_llm.AzureLLM("generation")
        for response, message in responses:
            with self.subTest(message=message):
                self.client.chat.completions.parse.return_value = response
                with self.assertRaisesRegex(ValueError, message):
                    llm.parse("Prompt", generator.GenerationResponse)

    def test_reranking_scores_every_passage_and_keeps_stable_ties(self):
        def parse(**request):
            prompt = request["messages"][0]["content"]
            score = 4 if "Relevant evidence" in prompt else 0
            return self.completion(reranker.RelevanceResponse(score=score))

        self.client.chat.completions.parse.side_effect = parse
        module = reranker.AzureReranker()
        results = reranker.rerank_passages_batch(
            [("q1", "Question", [("a", 9), ("b", 8), ("c", 7)]),
             ("q2", "Other question", [])],
            {"a": "Irrelevant", "b": "Relevant evidence", "c": "Relevant evidence"},
            module,
        )
        self.assertEqual(results, {"q1": [("b", 1), ("c", 1), ("a", 0)], "q2": []})
        self.assertEqual(self.client.chat.completions.parse.call_count, 3)
        self.assertEqual(module.score_multi_query([]), [])
        module.cleanup()

    def test_invalid_scores_and_missing_passages_are_not_checkpointed(self):
        module = reranker.AzureReranker()
        for score in (-1, 5, "4", 2.5):
            with self.subTest(score=score):
                self.client.chat.completions.parse.side_effect = (
                    lambda **request: self.completion(reranker.RelevanceResponse(score=score))
                )
                with self.assertRaises(ValidationError):
                    module.score_multi_query([("Question", "Passage")])
        with self.assertRaisesRegex(ValueError, "Missing passage"):
            reranker.rerank_passages_batch(
                [("q1", "Question", [("missing", 1)])], {}, module
            )
        module.cleanup()

    def test_rerank_resume_keeps_successful_queries_after_failure(self):
        path = self.directory / "2_rerank_results.json"
        queries = [("q1", "First", [("a", 1)]), ("q2", "Second", [("b", 1)])]

        def parse(**request):
            if "Second" in request["messages"][0]["content"]:
                raise RuntimeError("Azure unavailable")
            return self.completion(reranker.RelevanceResponse(score=3))

        self.client.chat.completions.parse.side_effect = parse
        with self.assertRaisesRegex(RuntimeError, "Azure unavailable"):
            reranker.run_azure_rerank(queries, {"a": "Body", "b": "Body"}, path, 1)
        self.assertEqual(json.loads(path.read_text()), {"q1": [["a", 0.75]]})
        self.client.chat.completions.parse.reset_mock()
        self.client.chat.completions.parse.side_effect = None
        self.client.chat.completions.parse.return_value = self.completion(
            reranker.RelevanceResponse(score=4)
        )
        reranker.run_azure_rerank(queries, {"a": "Body", "b": "Body"}, path, 1)
        self.assertEqual(self.client.chat.completions.parse.call_count, 1)
        self.assertEqual(json.loads(path.read_text()),
                         {"q1": [["a", 0.75]], "q2": [["b", 1.0]]})

    def test_both_runners_use_azure_without_gpu_workers_and_support_force(self):
        doc = {"_id": "d", "title": "Insurance title", "meta_description": "Policy description",
               "headings": ["<h1>Insurance heading</h1>"], "body_text": "Insurance body",
               "jsonld": [{"@type": "Article", "headline": "Insurance schema"}]}
        queries = [{"query_id": "q", "query": "Insurance question"}]
        retrieval = {"q": [("d_chunk_0", 1)]}
        parsed = self.completion(reranker.RelevanceResponse(score=4))
        self.client.chat.completions.parse.return_value = parsed
        with (
            patch.object(baseline, "QwenReranker") as qwen,
            patch("multiprocessing.get_context", side_effect=AssertionError("GPU workers used")),
        ):
            qwen.format_passage.side_effect = reranker.QwenReranker.format_passage
            result = baseline.run_rerank_phase(
                queries, retrieval, [doc], {"d": 0}, {"d_chunk_0": "d"},
                self.directory, gpu_ids=[0, 1],
            )
            qwen.assert_not_called()
        self.assertEqual(result, {"q": [["d_chunk_0", 1.0]]})
        prompt = self.client.chat.completions.parse.call_args.kwargs["messages"][0]["content"]
        for field in ("Insurance title", "Policy description", "Insurance heading",
                      "Insurance schema", "Insurance body"):
            self.assertIn(field, prompt)
        self.client.chat.completions.parse.reset_mock()
        for force, expected_calls in ((False, 1), (False, 0), (True, 1)):
            self.client.chat.completions.parse.reset_mock()
            with patch("multiprocessing.get_context", side_effect=AssertionError("GPU workers used")):
                result = experiment.run_rerank_phase(
                    queries, {"q": {"doc_id": "d"}}, set(), retrieval, [doc],
                    {"d": 0}, {"d_chunk_0": "d"}, {}, self.directory,
                    force=force, gpu_ids=[0, 1],
                )
            self.assertEqual(result, {"q": [["d_chunk_0", 1.0]]})
            self.assertEqual(self.client.chat.completions.parse.call_count, expected_calls)

    def test_failed_targets_and_empty_retrieval_remain_excluded(self):
        result = experiment.run_rerank_phase(
            [{"query_id": "q", "query": "Question"}], {"q": {"doc_id": "failed"}},
            {"failed"}, {"q": [("missing", 1)]}, [], {}, {}, {},
            self.directory,
        )
        self.assertEqual(result, {})
        self.client_constructor.assert_not_called()

    def test_authentication_failure_does_not_drop_documents_or_save_generation(self):
        with patch.dict(os.environ, {"AZURE_OPENAI_AUTH": "entra"}), patch(
            "azure.identity.DefaultAzureCredential"
        ) as credential:
            credential.return_value.get_token.side_effect = ClientAuthenticationError(
                message="Certificate verification failed"
            )
            with self.assertRaisesRegex(azure_llm.AzureBackendError, "authentication"):
                asyncio.run(experiment.run_optimization_phase(
                    {"q": {"doc_id": "d"}}, [{"_id": "d", "body_text": "Body"}],
                    {"d": 0}, "fluency", "body", self.directory,
                ))
            self.assertFalse((self.directory / "failed_docs.json").exists())
            self.assertFalse((self.directory / "1_optimized_documents.json").exists())
            with self.assertRaisesRegex(azure_llm.AzureBackendError, "authentication"):
                asyncio.run(baseline.run_generation_phase(
                    [{"query_id": "q", "query": "Question"}], {}, [], {}, {},
                    self.directory,
                ))
            self.assertFalse((self.directory / "3_generation_results.json").exists())
            self.client.chat.completions.parse.assert_not_called()

    def test_azure_service_errors_do_not_become_failed_document_checkpoints(self):
        self.client.chat.completions.parse.side_effect = NotFoundError(
            "Azure deployment unavailable",
            response=httpx.Response(
                404, request=httpx.Request("POST", "https://example.openai.azure.com")
            ),
            body={"error": {"code": "DeploymentNotFound"}},
        )
        with self.assertRaisesRegex(azure_llm.AzureBackendError, "deployment unavailable"):
            asyncio.run(experiment.run_optimization_phase(
                {"q": {"doc_id": "d"}}, [{"_id": "d", "body_text": "Body"}],
                {"d": 0}, "fluency", "body", self.directory,
            ))
        self.assertFalse((self.directory / "failed_docs.json").exists())
        self.assertFalse((self.directory / "1_optimized_documents.json").exists())

    def test_both_generation_runners_keep_citations_aligned_with_context_order(self):
        queries = [{"query_id": "q", "query": "Insurance question"}]
        documents = [
            {"_id": "a", "title": "First title", "body_text": "First body"},
            {"_id": "b", "title": "Second title", "body_text": "Second body"},
        ]
        ranking = {"q": [("b_chunk_0", 0.75), ("a_chunk_0", 0.5)]}
        mapping = {"a_chunk_0": "a", "b_chunk_0": "b"}
        self.client.chat.completions.parse.return_value = self.completion(
            generator.GenerationResponse(response="Answer.[1][2]", reasoning="Evidence")
        )
        results = [
            asyncio.run(baseline.run_generation_phase(
                queries, ranking, documents, {"a": 0, "b": 1}, mapping, self.directory
            )),
            asyncio.run(experiment.run_generation_phase(
                queries, {"q": {"doc_id": "b"}}, set(), ranking, documents,
                {"a": 0, "b": 1}, mapping, {}, self.directory,
            )),
        ]
        for result in results:
            self.assertEqual(result["q"]["response"], "Answer.[1][2]")
            self.assertEqual(
                [passage["passage_id"] for passage in result["q"]["context_passages"]],
                ["b_chunk_0", "a_chunk_0"],
            )
        for call in self.client.chat.completions.parse.call_args_list:
            prompt = call.kwargs["messages"][0]["content"]
            self.assertLess(prompt.index("Second body"), prompt.index("First body"))

    def test_retrieval_resume_only_searches_missing_queries(self):
        path = self.directory / "1_retrieval_results.json"
        saved = {"q1": [["old_chunk_0", .8]]}
        path.write_text(json.dumps(saved))
        queries = [{"query_id": "q1", "query": "First"}, {"query_id": "q2", "query": "Second"}]
        with patch.object(baseline, "load_searchers"), patch.object(
            baseline, "search", return_value=[("new_chunk_0", .7)]
        ) as search:
            result = baseline.run_retrieval_phase(queries, self.directory, {})
            self.assertEqual(result["q1"], saved["q1"])
            search.assert_called_once()
            self.assertEqual(search.call_args.args[0], "Second")
            search.reset_mock()
            baseline.run_retrieval_phase(queries, self.directory, {})
            search.assert_not_called()
            baseline.run_retrieval_phase(queries, self.directory, {}, force=True)
            self.assertEqual(search.call_count, 2)
        self.assertEqual(set(json.loads(path.read_text())), {"q1", "q2"})

    def test_indexing_uses_the_selected_pipeline_interpreter(self):
        jsonl_dir = self.directory / "jsonl"
        (jsonl_dir / "title").mkdir(parents=True)
        with patch("src.modules.retriever_bm25.subprocess.run") as run:
            baseline.build_indices(jsonl_dir, self.directory / "lucene")
        self.assertEqual(run.call_args.args[0][:3], [sys.executable, "-m", "pyserini.index.lucene"])

    def test_empty_phases_still_publish_checkpoints_without_model_calls(self):
        with patch.object(baseline, "load_searchers") as searchers:
            baseline.run_retrieval_phase([], self.directory, {})
            asyncio.run(baseline.run_generation_phase([], {}, [], {}, {}, self.directory))
            searchers.assert_not_called()
        self.client_constructor.assert_not_called()
        for name in ("1_retrieval_results.json", "3_generation_results.json"):
            self.assertEqual(json.loads((self.directory / name).read_text()), {})

    def test_passage_cache_resume_builds_only_new_inputs(self):
        path = self.directory / "2_rerank_passage_texts.json"
        path.write_text(json.dumps({"old": "Preserved input"}))
        with patch.object(baseline, "build_passage_texts", return_value={"new": "New input"}) as build:
            result = baseline.load_or_build_passage_texts(
                {"q1": [("old", .8)], "q2": [("new", .7)]}, [], {}, {}, self.directory,
            )
            self.assertEqual(build.call_args.args[0], ["new"])
        self.assertEqual(result, {"old": "Preserved input", "new": "New input"})
        self.assertEqual(json.loads(path.read_text()), result)

    def test_generation_resume_preserves_saved_answers_without_repeating_calls(self):
        path = self.directory / "3_generation_results.json"
        saved = {"q1": {"query": "First", "response": "Original answer.[1]", "context_passages": []}}
        path.write_text(json.dumps(saved))
        queries = [{"query_id": "q1", "query": "First"}, {"query_id": "q2", "query": "Second"}]
        documents = [{"_id": "d", "body_text": "Evidence"}]
        ranking = {"q2": [("d_chunk_0", .75)]}
        self.client.chat.completions.parse.return_value = self.completion(
            generator.GenerationResponse(response="New answer.[1]", reasoning="Evidence")
        )
        result = asyncio.run(baseline.run_generation_phase(
            queries, ranking, documents, {"d": 0}, {"d_chunk_0": "d"}, self.directory,
        ))
        self.assertEqual(result["q1"], saved["q1"])
        self.assertEqual(result["q2"]["response"], "New answer.[1]")
        self.assertEqual(self.client.chat.completions.parse.call_count, 1)
        self.client.chat.completions.parse.reset_mock()
        asyncio.run(baseline.run_generation_phase(
            queries, ranking, documents, {"d": 0}, {"d_chunk_0": "d"}, self.directory,
        ))
        self.client.chat.completions.parse.assert_not_called()

    def test_generation_failure_keeps_completed_query_checkpoint(self):
        async def generate(query, chunks):
            if query == "First":
                return generator.GenerationResponse(response="Saved answer.[1]", reasoning="Evidence")
            await asyncio.sleep(.05)
            raise azure_llm.AzureBackendError("Azure unavailable")

        module = SimpleNamespace(
            azure_llm=None, generate_from_chunks=AsyncMock(side_effect=generate), close=Mock(),
        )
        queries = [{"query_id": "q1", "query": "First"}, {"query_id": "q2", "query": "Second"}]
        with patch.object(baseline, "GenerationModule", return_value=module):
            with self.assertRaisesRegex(azure_llm.AzureBackendError, "Azure unavailable"):
                asyncio.run(baseline.run_generation_phase(
                    queries, {}, [], {}, {}, self.directory,
                ))
        result = json.loads((self.directory / "3_generation_results.json").read_text())
        self.assertEqual(list(result), ["q1"])
        self.assertEqual(result["q1"]["response"], "Saved answer.[1]")
        module.close.assert_called_once()

    def test_run_settings_isolate_azure_and_reject_changed_checkpoints(self):
        self.assertEqual(azure_llm.experiments_dir(), ROOT_DIR / "experiments/azure")
        azure_llm.ensure_run_config(self.directory)
        azure_llm.ensure_run_config(self.directory)
        config = json.loads((self.directory / "model_config.json").read_text())
        self.assertNotIn("test-azure-key", json.dumps(config))
        with patch.dict(os.environ, {"AZURE_OPENAI_DEPLOYMENT": "another-deployment"}):
            with self.assertRaisesRegex(ValueError, "differ"):
                azure_llm.ensure_run_config(self.directory)
        with patch.dict(os.environ, {"SAGEO_RERANKER_PROVIDER": "qwen"}):
            with self.assertRaisesRegex(ValueError, "differ"):
                azure_llm.ensure_run_config(self.directory)
        untracked = self.directory / "untracked"
        untracked.mkdir()
        (untracked / "baseline").mkdir()
        with self.assertRaisesRegex(ValueError, "untracked"):
            azure_llm.ensure_run_config(untracked)

    def test_openai_and_qwen_defaults_remain_unchanged(self):
        with patch.dict(os.environ, {"SAGEO_LLM_PROVIDER": "openai",
                                    "SAGEO_RERANKER_PROVIDER": "qwen",
                                    "OPENAI_API_KEY": "test-openai-key"}):
            self.assertEqual(azure_llm.experiments_dir(), ROOT_DIR / "experiments")
            module = generator.GenerationModule()
            self.assertIsNone(module.azure_llm)
            self.assertEqual(module.model, "gpt-5-mini")
            self.assertEqual(module.service_tier, "flex")
            document_optimizer = optimizer.DocumentOptimizer()
            self.assertIsNone(document_optimizer.azure_llm)
            parsed = optimizer.BodyOutput(body_text="Optimized")
            document_optimizer.client.responses.parse = AsyncMock(
                return_value=SimpleNamespace(
                    status="completed", output=[], output_parsed=parsed
                )
            )
            result = asyncio.run(document_optimizer.optimize_document(
                {"_id": "d", "body_text": "Original"}, "fluency", "body"
            ))
            self.assertEqual(result, {"_id": "d", "body_text": "Optimized"})
            request = document_optimizer.client.responses.parse.call_args.kwargs
            self.assertEqual(request["service_tier"], "flex")
            self.assertIs(request["text_format"], optimizer.BodyOutput)
            azure_llm.ensure_run_config(self.directory)
            self.assertFalse((self.directory / "model_config.json").exists())
            asyncio.run(document_optimizer.client.close())
        self.client_constructor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
