"""Run chat batches with the vLLM Python API."""

from pathlib import Path
from time import perf_counter


def load_vllm(path, *, context_size, tokenizer):
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            "Install vLLM in a supported Python environment. On Windows, use WSL with compatible hardware."
        ) from exc

    options = {}
    if tokenizer is not None:
        tokenizer_path = Path(tokenizer)
        options["tokenizer"] = str(tokenizer_path.resolve()) if tokenizer_path.exists() else tokenizer
    if context_size is not None:
        options["max_model_len"] = context_size
    model = LLM(model=str(path), **options)

    def generate_batch(prompts, *, max_new_tokens, callbacks):
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        sampling = SamplingParams(temperature=0, max_tokens=max_new_tokens)
        started = perf_counter()
        outputs = model.chat(conversations, sampling_params=sampling, use_tqdm=False)
        elapsed = perf_counter() - started
        results = []
        for request in outputs:
            output = request.outputs[0]
            results.append((output.text.strip(), {
                "output_tokens": len(output.token_ids),
                "generation_seconds": elapsed,
                "batch_size": len(prompts),
            }))
        return results

    return generate_batch
