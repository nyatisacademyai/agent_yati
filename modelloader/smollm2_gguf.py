"""Run a local GGUF chat model with llama-cpp-python."""

from time import perf_counter


def load_gguf(path, *, context_size, gpu_layers, chat_format):
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise ImportError("Install llama-cpp-python to use the GGUF backend") from exc

    model = Llama(model_path=str(path), n_ctx=context_size, n_gpu_layers=gpu_layers,
                  chat_format=chat_format, verbose=False)

    def generate_batch(prompts, *, max_new_tokens, callbacks):
        [prompt] = prompts
        [callback] = callbacks
        started = perf_counter()
        response = model.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens, temperature=0, stream=callback is not None,
        )
        if callback is None:
            reply = response["choices"][0]["message"]["content"] or ""
            tokens = response["usage"]["completion_tokens"]
        else:
            chunks = []
            for event in response:
                for choice in event["choices"]:
                    text = choice["delta"].get("content")
                    if text:
                        chunks.append(text)
                        callback(text)
            reply = "".join(chunks)
            # Streaming chunks omit usage. Estimate the count from the visible reply.
            tokens = len(model.tokenize(reply.encode("utf-8"), add_bos=False))
        return [(reply.strip(), {
            "output_tokens": tokens, "generation_seconds": perf_counter() - started, "batch_size": 1,
        })]

    return generate_batch
