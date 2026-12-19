"""Generate and stream text batches with Transformers models."""

from time import perf_counter


def generate_batch(prompts, tokenizer, model, *, max_new_tokens, callbacks):
    import torch
    from transformers import TextStreamer

    # Escape literal chat markers in document text and conversation history.
    for token in tokenizer.all_special_tokens:
        if token.startswith("<") and token.endswith(">"):
            escaped = token.replace("<", "‹").replace(">", "›")
            prompts = [prompt.replace(token, escaped) for prompt in prompts]
    inputs = tokenizer.apply_chat_template(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        add_generation_prompt=True,
        tokenize=True,
        padding=True,
        return_dict=True,
        return_tensors="pt",
        tokenizer_kwargs={"padding_side": "left"},
    ).to(model.device)
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])

    class CallbackStreamer(TextStreamer):
        def __init__(self, callback):
            super().__init__(tokenizer, skip_special_tokens=True)
            self.callback = callback

        def on_finalized_text(self, text, stream_end=False):
            if text:
                self.callback(text)

    class BatchStreamer:
        def __init__(self):
            self.rows = [CallbackStreamer(callback) if callback else None for callback in callbacks]

        def put(self, tokens):
            # The first call is the two-dimensional prompt. Decoding sends one token per row.
            if tokens.ndim == 2:
                return
            for i, streamer in enumerate(self.rows):
                if streamer is not None:
                    if tokens[i].item() in stop_ids:
                        streamer.end()
                        self.rows[i] = None
                    else:
                        streamer.put(tokens[i:i + 1])

        def end(self):
            for streamer in self.rows:
                if streamer is not None:
                    streamer.end()

    streamer = BatchStreamer() if any(callbacks) else None
    with torch.inference_mode():
        started = perf_counter()
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer
        )
    rows = output[:, inputs["input_ids"].shape[1]:].tolist()
    results = []
    for row in rows:
        # Finished rows are padded until the other rows finish. Count through their own stop token.
        length = next((i + 1 for i, token in enumerate(row) if token in stop_ids), len(row))
        reply = tokenizer.decode(row[:length], skip_special_tokens=True).strip()
        results.append((reply, {"output_tokens": length, "batch_size": len(rows)}))
    elapsed = perf_counter() - started
    for _, metrics in results:
        metrics["generation_seconds"] = elapsed
    return results
