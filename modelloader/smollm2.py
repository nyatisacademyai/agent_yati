"""Load the SmolLM2 Transformers checkpoint for text chat."""

from .device import transformers_device


def load_model(path):
    from transformers import AutoTokenizer, LlamaForCausalLM

    device, dtype = transformers_device(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = LlamaForCausalLM.from_pretrained(path, local_files_only=True, dtype=dtype)
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    return tokenizer, model.to(device).eval()
