"""Answer one tutoring turn with the syllabus index and a reusable model."""

from gemma import NO_ANSWER, answer, generate_text, load_model, rewrite_question
from retrieval import retrieve


class Tutor:
    def __init__(self, index, model_path):
        self.index = index
        self.model_path = model_path
        self.model = None

    def load(self):
        if self.model is None:
            self.model = load_model(self.model_path)

    def generate(self, prompt, **options):
        self.load()
        return generate_text(prompt, *self.model, **options)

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
