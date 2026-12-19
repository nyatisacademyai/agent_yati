"""Answer one tutoring turn with the syllabus index and a reusable model."""

from pathlib import Path

from modelloader.model_backend import load_backend
from retrieval import retrieve
from tutor_prompts import NO_ANSWER, answer, rewrite_question


class Tutor:
    def __init__(self, index, model_path, **backend_options):
        self.index = Path(index).resolve()
        self.model_path = model_path
        self.backend_options = backend_options
        self.model = None

    def load(self):
        if self.model is None:
            self.model = load_backend(self.model_path, **self.backend_options)
        return self.model

    def generate(self, prompt, *, max_new_tokens, on_text=None, metrics=None):
        [(reply, measured)] = self.load().generate_batch(
            [prompt], max_new_tokens=max_new_tokens, callbacks=[on_text]
        )
        if metrics is not None:
            metrics.update(measured)
        return reply

    def respond(self, question, history, on_text, *, metrics=None, generate=None):
        generate = self.generate if generate is None else generate
        query = question
        if history:
            query = rewrite_question(question, history, generate)
        passages = retrieve(self.index, query)
        if not passages and query != question:
            passages = retrieve(self.index, question)
        if not passages:
            return NO_ANSWER, []
        reply = answer(question, passages, generate, history=history, on_text=on_text, metrics=metrics)
        return reply or NO_ANSWER, [(source, location) for source, location, _ in passages]
