"""Group nearby generation requests into one model call."""

from collections import deque
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Condition, Thread

from gemma import generate_batch


DEFAULT_BATCH_SIZE = 4
DEFAULT_BATCH_WAIT_SECONDS = 0.5


@dataclass(eq=False)
class GenerationRequest:
    prompt: str
    max_new_tokens: int
    stream: bool
    events: SimpleQueue = field(default_factory=SimpleQueue)

    def send_text(self, text):
        self.events.put(("text", text))


class BatchGenerator:
    def __init__(self, tokenizer, model, max_batch_size=DEFAULT_BATCH_SIZE,
                 batch_wait=DEFAULT_BATCH_WAIT_SECONDS):
        if max_batch_size < 1:
            raise ValueError("Maximum batch size must be positive")
        self.tokenizer = tokenizer
        self.model = model
        self.max_batch_size = max_batch_size
        self.batch_wait = batch_wait
        self.pending = deque()
        self.condition = Condition()
        self.closed = False
        self.worker = Thread(target=self.run, name="Gemma batch worker", daemon=True)
        self.worker.start()

    def generate(self, prompt, *, max_new_tokens, on_text=None, metrics=None, on_start=None):
        request = GenerationRequest(prompt, max_new_tokens, on_text is not None)
        with self.condition:
            if self.closed:
                raise RuntimeError("Generation worker is shutting down")
            self.pending.append(request)
            self.condition.notify()

        # The caller writes its own HTTP stream, so a slow client cannot stall the batch worker.
        while True:
            event, payload = request.events.get()
            if event == "start" and on_start is not None:
                on_start()
            elif event == "text":
                on_text(payload)
            elif event == "error":
                raise payload
            elif event == "result":
                reply, measured = payload
                if metrics is not None:
                    metrics.update(measured)
                return reply

    def take_batch(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.pending)
            if self.closed:
                return []
            first = self.pending.popleft()
            batch = [first]

            def batch_ready():
                compatible = sum(job.max_new_tokens == first.max_new_tokens for job in self.pending)
                return self.closed or compatible >= self.max_batch_size - 1

            if self.max_batch_size > 1:
                self.condition.wait_for(batch_ready, timeout=self.batch_wait)
            if self.closed:
                first.events.put(("error", RuntimeError("Generation worker is shutting down")))
                return []
            for job in list(self.pending):
                if len(batch) == self.max_batch_size:
                    break
                if job.max_new_tokens == first.max_new_tokens:
                    self.pending.remove(job)
                    batch.append(job)
            return batch

    def run(self):
        while batch := self.take_batch():
            for job in batch:
                job.events.put(("start", None))
            try:
                results = generate_batch(
                    [job.prompt for job in batch], self.tokenizer, self.model,
                    max_new_tokens=batch[0].max_new_tokens,
                    callbacks=[job.send_text if job.stream else None for job in batch],
                )
                completed = list(zip(batch, results, strict=True))
            except Exception as exc:
                for job in batch:
                    job.events.put(("error", RuntimeError(str(exc))))
            else:
                for job, result in completed:
                    job.events.put(("result", result))

    def close(self):
        with self.condition:
            self.closed = True
            while self.pending:
                request = self.pending.popleft()
                request.events.put(("error", RuntimeError("Generation worker is shutting down")))
            self.condition.notify_all()
        self.worker.join()
