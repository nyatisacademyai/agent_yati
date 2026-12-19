import unittest
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from shared_tutor import TutorHandler, TutorServer
from Test.benchmark import run_batch


class FakeTutor:
    model = (None, None)

    def load(self):
        pass

    def respond(self, question, history, on_text, *, generate, metrics=None):
        reply = generate(question, max_new_tokens=1, on_text=on_text, metrics=metrics)
        return reply, []


def fake_generate(prompts, _tokenizer, _model, *, max_new_tokens, callbacks):
    return [
        (prompt, {"output_tokens": 1, "generation_seconds": 0.01, "batch_size": len(prompts)})
        for prompt in prompts
    ]


class SharedTutorTests(unittest.TestCase):
    def test_accepts_full_burst(self):
        clients = 64
        with patch("batching.generate_batch", fake_generate), patch.object(TutorHandler, "log_message"):
            with TutorServer(0, FakeTutor(), max_batch_size=clients, batch_wait=3) as server:
                self.assertGreaterEqual(server.request_queue_size, clients)
                worker = Thread(target=server.serve_forever)
                worker.start()
                try:
                    args = SimpleNamespace(host="127.0.0.1", port=server.server_port, question="test", timeout=10)
                    results, errors, _ = run_batch(args, clients)
                finally:
                    server.shutdown()
                    worker.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), clients)
        self.assertEqual({result.batch_size for result in results}, {clients})
