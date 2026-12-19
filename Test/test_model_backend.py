import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modelloader.model_backend import load_backend
from tutor import Tutor


class ModelBackendTests(unittest.TestCase):
    def test_default_transformers_preserves_prompt_and_model_arguments(self):
        tokenizer, model = object(), object()
        metrics = {}
        path = Path("modelloader/Model/Gemma")
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "read_text", return_value='{"architectures": ["Gemma3ForCausalLM"]}'),
            patch("modelloader.gemma.load_model", return_value=(tokenizer, model)) as load,
            patch("modelloader.transformers_generation.generate_batch",
                  return_value=[("answer", {"batch_size": 1})]) as generate,
        ):
            tutor = Tutor(Path("unused.sqlite3"), path)
            self.assertEqual(tutor.generate("question", max_new_tokens=8, metrics=metrics), "answer")

        load.assert_called_once_with(path.resolve())
        generate.assert_called_once_with(
            ["question"], tokenizer=tokenizer, model=model, max_new_tokens=8, callbacks=[None]
        )
        self.assertEqual(metrics, {"batch_size": 1})

    def test_gguf_auto_selection_streams_one_request(self):
        fake_model = Mock()
        fake_model.create_chat_completion.return_value = iter((
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ))
        fake_model.tokenize.return_value = [1]
        chunks = []
        llama = Mock(return_value=fake_model)
        with patch.object(Path, "is_file", return_value=True):
            with patch.dict("sys.modules", {"llama_cpp": SimpleNamespace(Llama=llama)}):
                backend = load_backend("Model/example.gguf", context_size=4096)
                [(reply, metrics)] = backend.generate_batch(
                    ["question"], max_new_tokens=8, callbacks=[chunks.append]
                )

        self.assertFalse(backend.supports_batching)
        self.assertEqual(chunks, ["answer"])
        self.assertEqual(reply, "answer")
        self.assertEqual(metrics["output_tokens"], 1)
        self.assertEqual(llama.call_args.kwargs["n_ctx"], 4096)

    def test_vllm_batches_chat_conversations_and_returns_completed_text(self):
        engine = Mock()
        engine.chat.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(text=reply, token_ids=[1])])
            for reply in ("first", "second")
        ]
        llm = Mock(return_value=engine)
        sampling = Mock()
        callback = Mock()
        with patch.object(Path, "is_file", return_value=True):
            with patch.dict("sys.modules", {"vllm": SimpleNamespace(LLM=llm, SamplingParams=sampling)}):
                backend = load_backend("Model/example.gguf", backend="vllm", tokenizer="org/base-model")
                results = backend.generate_batch(
                    ["one", "two"], max_new_tokens=8, callbacks=[callback, callback]
                )

        llm.assert_called_once_with(model=str(Path("Model/example.gguf").resolve()), tokenizer="org/base-model")
        sampling.assert_called_once_with(temperature=0, max_tokens=8)
        engine.chat.assert_called_once_with(
            [[{"role": "user", "content": "one"}], [{"role": "user", "content": "two"}]],
            sampling_params=sampling.return_value, use_tqdm=False,
        )
        self.assertEqual([(reply, metrics["batch_size"]) for reply, metrics in results],
                         [("first", 2), ("second", 2)])
        callback.assert_not_called()
