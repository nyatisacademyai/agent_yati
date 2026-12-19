"""Select and load the generation backend for a local model."""

import json
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Callable


BACKENDS = ("auto", "transformers", "gguf", "vllm")
MODEL_DIR = Path(__file__).resolve().parent / "Model"

TRANSFORMERS_LOADERS = {
    "Gemma3ForCausalLM": "gemma",
    "Qwen3VLForConditionalGeneration": "qwen3_vl",
    "Qwen3_5ForConditionalGeneration": "qwen3_5",
    "LlamaForCausalLM": "smollm2",
}


@dataclass
class ModelBackend:
    generate_batch: Callable
    supports_batching: bool = True


def load_backend(model_path, *, backend="auto", context_size=None, gpu_layers=None,
                 chat_format=None, tokenizer=None):
    path = Path(model_path).resolve()
    is_gguf = path.suffix.lower() == ".gguf"
    if backend == "auto":
        backend = "gguf" if is_gguf else "transformers"
    if context_size is not None and context_size < 1:
        raise ValueError("Context size must be positive")
    if gpu_layers is not None and gpu_layers < -1:
        raise ValueError("GPU layers must be -1 or nonnegative")
    if backend != "gguf" and (gpu_layers is not None or chat_format is not None):
        raise ValueError("GPU layers and chat format are only supported by the gguf backend")
    if tokenizer is not None and backend != "vllm":
        raise ValueError("A separate tokenizer is only supported by the vllm backend")

    if backend == "gguf":
        from .smollm2_gguf import load_gguf

        if not is_gguf or not path.is_file():
            raise ValueError(f"Expected a local .gguf file, got {path}")
        return ModelBackend(
            load_gguf(path, context_size=context_size or 8192, gpu_layers=gpu_layers or 0,
                      chat_format=chat_format),
            supports_batching=False,
        )
    if backend == "vllm":
        from .vllm_backend import load_vllm

        if is_gguf:
            if not path.is_file():
                raise ValueError(f"GGUF file not found: {path}")
            if not tokenizer:
                raise ValueError("vLLM with a GGUF file requires the original model's tokenizer (--tokenizer)")
        elif not (path / "config.json").is_file():
            raise ValueError(f"No model config.json found in {path}")
        return ModelBackend(load_vllm(path, context_size=context_size, tokenizer=tokenizer))
    if backend == "transformers":
        from .transformers_generation import generate_batch

        if is_gguf:
            raise ValueError("Use --backend gguf or --backend vllm with a .gguf file")
        if context_size is not None:
            raise ValueError("Context size is only supported by the gguf and vllm backends")
        config_path = path / "config.json"
        if not config_path.is_file():
            raise ValueError(f"No model config.json found in {path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        architectures = config.get("architectures") or []
        for architecture in architectures:
            if architecture in TRANSFORMERS_LOADERS:
                loader = import_module(f".{TRANSFORMERS_LOADERS[architecture]}", __package__)
                break
        else:
            raise ValueError(f"No Transformers loader for {architectures or 'unspecified architecture'} in {path}")
        model_tokenizer, model = loader.load_model(path)
        return ModelBackend(partial(generate_batch, tokenizer=model_tokenizer, model=model))
    raise ValueError(f"Unknown model backend: {backend}")
