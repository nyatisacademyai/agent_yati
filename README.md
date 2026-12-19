# Local document Q&A

Put documents anywhere under `Docs`, including subfolders. The default chat model is Gemma 3 1B Instruct in `modelloader/Model/Gemma`. The Transformers backend also has dedicated loaders for Qwen3-VL, Qwen3.5, and SmolLM2. You can also select a local GGUF file.

The index stores text passages in a local SQLite database. A question retrieves up to six passages by keyword relevance, and the selected model uses them to draft an answer with numbered references. Each source includes the file path and the available page, slide, sheet, or document location.

## Supported formats

- PDF (`.pdf`)
- Microsoft Office (`.docx`, `.pptx`, `.xlsx`)
- OpenDocument (`.odt`, `.odp`, `.ods`)
- Web pages (`.html`, `.htm`)
- UTF-8 or BOM-marked UTF-16 text (`.txt`, `.md`, `.markdown`, `.rst`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.xml`, `.log`)

The index reports skipped file types. Convert legacy Office formats such as `.doc`, `.ppt`, or `.xls` to their modern equivalents before indexing. Image-only files and scanned pages require OCR.

## Code layout

- `rag.py` handles CLI commands and displays answers and source locations.
- `document_readers.py` extracts text and source locations for each supported format.
- `indexing.py` splits the extracted text into passages and builds the SQLite index.
- `retrieval.py` searches the index for relevant passages.
- `tutor.py` connects retrieval to generation, and `tutor_prompts.py` builds the answer and follow-up prompts.
- `modelloader/` contains a Python loader for each model, the backend selector, and the shared generation code. Put local checkpoints in `modelloader/Model/`.

## Run after Python setup

From this folder, use the Python interpreter where `requirements.txt` is installed.

```powershell
python rag.py index
python rag.py search "What is photosynthesis?"
python rag.py ask "What is photosynthesis?"
python rag.py chat
```

`search` shows the exact passages without loading a model. `chat` keeps the selected model loaded and remembers up to three recent answered turns during the session. You can ask what refraction is, follow up with “Can you explain that with an everyday example?”, or ask for a hint before trying a problem yourself. Press Enter on a blank question to exit.

Both `chat` and `ask` list the retrieved sources after the answer. Transformers and llama.cpp stream answer text. The vLLM Python backend returns completed answers.

## Run a local GGUF file

Install the optional runtime in the Python environment you use for the tutor. On Windows, the CPU wheel index provides prebuilt binaries. Put a compatible instruction-tuned GGUF in `Model` and pass its path. The example uses SmolLM2 135M Instruct as a small test model. [llama-cpp-python installation](https://github.com/abetlen/llama-cpp-python#installation) · [Example GGUF download](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/main/SmolLM2-135M-Instruct-Q4_K_M.gguf)

```powershell
python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python rag.py --model modelloader/Model/SmolLM2/SmolLM2-135M-Instruct-Q4_K_M.gguf ask "What is photosynthesis?"
python rag.py --model modelloader/Model/SmolLM2/SmolLM2-135M-Instruct-Q4_K_M.gguf chat
```

The `.gguf` extension selects llama.cpp automatically. It runs on the CPU by default and uses the model's embedded chat template when present. `--chat-format` can supply the format for older files. A GPU-enabled build can offload layers with `--gpu-layers`. The shared tutor queues requests and generates one at a time with this backend.

To batch requests with SmolLM2 on Windows, use its Transformers checkpoint, for example in `modelloader/Model/SmolLM2-Transformers`. The server groups requests that arrive within the collection window, up to the configured limit. [SmolLM2 Transformers checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

```powershell
.\.venv-rocm\Scripts\python.exe rag.py --model modelloader/Model/SmolLM2-Transformers serve --host 10.0.0.53 --port 8766 --max-batch-size 8 --batch-wait-ms 500
```

## Run vLLM from Python

Install vLLM in a separate environment using the instructions for your hardware. On Windows, run that environment inside WSL with compatible hardware. The tutor imports `vllm.LLM` and calls `LLM.chat()` directly. You can use the existing SQLite index from that environment. [vLLM installation](https://docs.vllm.ai/en/latest/getting_started/installation/)

```bash
python rag.py --backend vllm --model modelloader/Model/Gemma --context-size 8192 chat
```

To run a local GGUF with current vLLM, install the compatible `vllm-gguf-plugin` in the vLLM environment and supply the original model's tokenizer. vLLM's GGUF integration is experimental and model compatibility varies. A tokenizer repo ID may download files on first use. Use a local tokenizer directory for offline operation. [vLLM GGUF documentation](https://docs.vllm.ai/en/latest/features/quantization/gguf/)

```bash
python -m pip install vllm-gguf-plugin
python rag.py --backend vllm --model modelloader/Model/SmolLM2/SmolLM2-135M-Instruct-Q4_K_M.gguf --tokenizer HuggingFaceTB/SmolLM2-135M-Instruct --context-size 8192 chat
```

The same configuration can be used from Python code. `respond` returns the answer and the retrieved source locations.

```python
from pathlib import Path

from tutor import Tutor

tutor = Tutor(Path("passages.sqlite3"), Path("modelloader/Model/Gemma"),
              backend="vllm", context_size=8192)
reply, sources = tutor.respond("What is photosynthesis?", history=(), on_text=None)
```

Use `serve` in place of `chat` to share either backend with terminal clients. The server selects the model for all connected clients.

## Command-line parameters

Use `python rag.py [global options] <command> [command options]`. Put global options before the command. Default paths are relative to the folder containing `rag.py`. Relative paths supplied on the command line are resolved from your current working directory. Use `-h` or `--help` on `rag.py`, any subcommand, or `Test/benchmark.py` to display its options.

### Global options

| Parameter | Default | Details |
| --- | --- | --- |
| `--docs PATH` | `Docs` | Document folder that `index` scans, including subfolders. |
| `--model PATH` | `modelloader/Model/Gemma` | Local chat checkpoint directory or GGUF file used by `serve` and by local `ask` or `chat`. |
| `--backend BACKEND` | `auto` | `auto` selects `gguf` for a GGUF file and `transformers` for a checkpoint directory. Select `vllm` explicitly to use vLLM. |
| `--context-size TOKENS` | Backend default | Total prompt and output capacity. llama.cpp defaults to 8192 tokens and vLLM uses the model's configured limit. |
| `--gpu-layers COUNT` | `0` | llama.cpp GPU offload layer count. Use `-1` to offload all layers in a GPU-enabled build. |
| `--chat-format FORMAT` | Model template | Override the llama.cpp chat format, for example `chatml`. |
| `--tokenizer ID_OR_PATH` | Model tokenizer | vLLM tokenizer directory or Hugging Face repo ID. Required for vLLM with a GGUF file. |
| `--index PATH` | `passages.sqlite3` | SQLite database written by `index` and read by `search`, `serve`, and local `ask` or `chat`. Shared clients use the server's index and model. |

### Commands and positional arguments

| Command | Positional arguments | Details |
| --- | --- | --- |
| `index` | None | Rebuild the SQLite index from the documents folder. |
| `search` | `QUESTION` | Show matching text and source locations without loading a model. Quote a question that contains spaces. |
| `ask` | `QUESTION` | Generate one answer locally or through the shared tutor. Quote the question. |
| `chat` | None | Start an interactive session with up to three recent answered turns. Press Enter on a blank line to exit. |
| `serve` | None | Start the shared HTTP tutor with one loaded model. |

### `serve` options

| Parameter | Default | Details |
| --- | --- | --- |
| `--host ADDRESS` | `127.0.0.1` | Listen on a specific IPv4 address or a hostname that resolves to one. Use the machine's LAN IPv4 address for remote clients. `0.0.0.0` is rejected. |
| `--port PORT` | `8765` | TCP listening port. Use `0` to let the operating system assign a free port. The startup message shows the selected port. |
| `--max-batch-size COUNT` | `4` | Maximum compatible prompts per Transformers or vLLM model call. The llama.cpp backend uses a batch size of one. |
| `--batch-wait-ms MILLISECONDS` | `500` | Finite, nonnegative time to collect compatible prompts after the worker starts forming a batch. Generation starts sooner if the batch fills. `0` skips the collection wait, and a batch size of `1` skips it automatically. |

### `ask` and `chat` options

| Parameter | Applies to | Default | Details |
| --- | --- | --- | --- |
| `--shared` | `ask`, `chat` | Off | Use a running shared tutor. With no `--host` option, connect to `127.0.0.1`. |
| `--host ADDRESS` | `ask`, `chat` | Unset | Connect to the shared tutor at this address or hostname. Providing it enables shared mode. |
| `--port PORT` | `ask`, `chat` | `8765` | TCP port of the shared tutor. Use with `--shared` or `--host`. |
| `--start-at DATETIME` | `ask` | Run immediately | Wait until a future ISO 8601 date and time before asking the question. Applies in local and shared mode. Include a UTC offset such as `+05:30` to coordinate clients across time zones. A timestamp without an offset uses the client's local time. |

## Run Gemma on an AMD GPU on Windows

For the Radeon AI PRO R9700, follow AMD’s installation guide to set up ROCm PyTorch in a Python 3.12 virtual environment, then install `requirements.txt` there. [AMD’s ROCm PyTorch installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html)

Use these commands if your environment is named `.venv-rocm`.

```powershell
& .\.venv-rocm\Scripts\python.exe rag.py ask "What is photosynthesis?"
& .\.venv-rocm\Scripts\python.exe rag.py chat
```

Gemma uses the GPU when PyTorch detects it. The loading message shows the device name and backend. SQLite retrieval and document indexing run on the CPU. For shared chat, use the ROCm environment to run `rag.py serve`.

Qwen3.5 checkpoints use the same Transformers backend. The version pinned in `requirements.txt` supports the `qwen3_5` model type. If your ROCm environment still uses Transformers 4.57.1, update that package from the project requirements before starting Qwen3.5.

## Share one model across terminals

In the first terminal, start the shared tutor and wait for `Shared tutor ready`.

```powershell
& .\.venv\Scripts\python.exe rag.py serve
```

Run this command in each terminal where you want to ask questions.

```powershell
& .\.venv\Scripts\python.exe rag.py chat --shared
```

Each client keeps its own conversation. With Transformers or vLLM, the server groups up to four compatible prompts per batch by default, with a short wait to collect requests. Follow-up rewrites and final answers use separate batches because they have different token limits. Each client receives its own answer and sources. By default, the server listens on `127.0.0.1`. Press Ctrl+C in the server terminal to stop it.

## Ask questions from another machine

On the machine that will run Gemma, copy the project with `Docs` and `modelloader/Model/Gemma`, install `requirements.txt` in that machine's Python environment, and rebuild the index. On Windows, use `ipconfig` to find the host's LAN IPv4 address. Replace `192.168.1.50` below with that address on both machines.

```powershell
python -m pip install -r requirements.txt
python rag.py index
python rag.py serve --host 192.168.1.50 --port 8765
```

If the server firewall blocks connections, allow inbound TCP port `8765` from the intended clients. Use this setup on a trusted private network. The shared tutor uses plain HTTP and accepts questions from any client that can reach the port.

On the client machine, copy the project's `.py` files and run either command after the server prints `Shared tutor ready`. The client only needs Python. The documents, index, model, and model dependencies stay on the server.

```powershell
python rag.py ask --host 192.168.1.50 --port 8765 "What is photosynthesis?"
python rag.py chat --host 192.168.1.50 --port 8765
```

You can use a hostname reachable from both machines by passing it to `--host` on the server and clients.

### Stream answers in two terminals

Run `chat --host` in both terminals and submit the questions close together. The server collects prompts for up to 500 ms by default and starts sooner if the batch fills. Increase this window on the server with `serve --batch-wait-ms 1500` if you submit questions manually. Requests that arrive after a batch starts wait for the next batch.

To coordinate two one-off questions, pick the same future time in both terminals and run one command in each terminal. Replace the example timestamp with your chosen time. Include a UTC offset if clients use different time zones.

```powershell
python rag.py ask --host 192.168.1.50 --start-at "2027-01-20T16:00:00+05:30" "What is photosynthesis?"
python rag.py ask --host 192.168.1.50 --start-at "2027-01-20T16:00:00+05:30" "How does refraction work?"
```

## Benchmark concurrent clients

Run the benchmark from another terminal or machine. It uses only Python's standard library and sends one burst at each requested client count after a warm-up request. Use a question covered by your index. A server running older code can still report latency and concurrency results. Token counts and rates show `n/a` until the server runs the updated code.

| Parameter | Default | Details |
| --- | --- | --- |
| `--host ADDRESS` | `127.0.0.1` | Address or hostname of the running shared tutor. |
| `--port PORT` | `8765` | Server TCP port, from `1` to `65535`. |
| `--clients COUNT [COUNT ...]` | `1 2 4 8` | One or more positive client counts. The benchmark sends one burst per distinct count in ascending order. |
| `--question TEXT` | `Explain photosynthesis and describe how plants use sunlight.` | Question sent by every client. Use a nonblank question of up to 8,000 characters that matches the indexed documents. |
| `--timeout SECONDS` | `180` | Positive, finite socket inactivity timeout for each client. It applies while connecting or waiting for data, including queue waits. |
| `--max-latency SECONDS` | Disabled | Optional positive, finite end-to-end time limit per reply. A burst fails this check if any reply exceeds the limit. |
| `--require-full-batch` | Off | A burst passes only if every requested client completes in a single model call of that size. Requires a server that reports batch sizes. Useful for measuring model batch capacity. |

```powershell
python Test/benchmark.py --host 192.168.1.50 --clients 1 2 4 8 --max-latency 60
```

For a 64-client burst, set `--max-batch-size 64` on the server and `--clients 64` in the benchmark. The server option sets an upper limit. Prompts that arrive after the batch collection window or use a different token limit may run in another batch.

To measure single-batch capacity, set `--max-batch-size` to the largest size you plan to test. Pass increasing client counts and `--require-full-batch` to the benchmark. The largest passing size depends on the model and the prompt and output lengths.

```powershell
python Test/benchmark.py --host 192.168.1.50 --clients 64 128 256 --require-full-batch
```

The benchmark reports successful requests, time until the first model batch starts, total response times, and the largest tested burst that finished within the optional per-reply latency limit. `Max batch` is the largest number of prompts in one model call observed by the clients. `Req tok/s` divides output tokens by the summed request generation times, which count shared batch time for each request. `Burst tok/s` divides those tokens by burst wall time and measures aggregate throughput. Transformers counts include the generated stop token and exclude batch padding. For streamed llama.cpp replies, the token count is estimated from the visible text. Use `--timeout` to adjust how long a client can wait without receiving data, or `--question` to change the workload.

Use `--clients 2` to check two simultaneous streams. `Stream overlap` measures the overlap between each reply's first and last visible text chunks. A positive value confirms that both clients received text before either stream's final text chunk.

## Shared tutor HTTP parameters

Send a `POST /chat` request with `Content-Type: application/json`. The JSON body must be at most 65,536 bytes. The server streams newline-delimited JSON and ends a successful stream with the reply and its sources.

| JSON field | Required | Details |
| --- | --- | --- |
| `question` | Yes | Nonblank question string of up to 8,000 characters. |
| `history` | Yes | Array with up to three `[question, reply]` pairs. Both values in each pair must be strings. Send `[]` for a new conversation. |
| `metrics` | No | Set to `true` to request generation metrics. A generated reply includes `output_tokens`, `generation_seconds`, and `batch_size`. |

Run `index` again after adding, editing, or removing documents. The index contains extracted document text. Equations, tables, and diagrams may be incomplete in the extracted text. Excel sheets are indexed using stored cell values, so formula results need to have been saved by the spreadsheet application. Check the cited source for important answers.
