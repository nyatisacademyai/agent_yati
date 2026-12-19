import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from batching import BatchGenerator


class BatchGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.batcher = BatchGenerator(None, None, max_batch_size=2, batch_wait=1)
        self.addCleanup(self.batcher.close)

    def test_batch_routes_text_and_metrics_to_each_caller(self):
        start = Barrier(2, timeout=5)

        def fake_generate(prompts, tokenizer, model, *, max_new_tokens, callbacks):
            results = []
            for prompt, callback in zip(prompts, callbacks, strict=True):
                callback(f"{prompt} text")
                results.append((prompt, {"batch_size": len(prompts)}))
            return results

        def request(prompt):
            events = []
            metrics = {}
            start.wait()
            reply = self.batcher.generate(
                prompt, max_new_tokens=8, on_text=events.append,
                on_start=lambda: events.append("start"), metrics=metrics,
            )
            return reply, events, metrics

        with patch("batching.generate_batch", side_effect=fake_generate) as generate:
            with ThreadPoolExecutor(2) as pool:
                actual = list(pool.map(request, ("first", "second"), timeout=5))
            self.assertEqual(generate.call_count, 1)
        self.assertEqual(actual, [
            ("first", ["start", "first text"], {"batch_size": 2}),
            ("second", ["start", "second text"], {"batch_size": 2}),
        ])

    def test_failed_batch_releases_waiters_and_worker_recovers(self):
        start = Barrier(2, timeout=5)

        def request(prompt):
            start.wait()
            return self.batcher.generate(prompt, max_new_tokens=8)

        with patch("batching.generate_batch", side_effect=ValueError("failed")) as generate:
            with ThreadPoolExecutor(2) as pool:
                requests = [pool.submit(request, prompt) for prompt in ("first", "second")]
                for job in requests:
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        job.result(timeout=5)
            self.assertEqual(generate.call_count, 1)

        with patch("batching.generate_batch", return_value=[("recovered", {})]):
            self.assertEqual(self.batcher.generate("next", max_new_tokens=8), "recovered")


if __name__ == "__main__":
    unittest.main()
