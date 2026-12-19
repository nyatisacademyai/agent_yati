"""Search local documents and answer questions with a local chat model."""

import argparse
import math
import sqlite3
import sys
from collections import deque
from datetime import datetime
from functools import partial
from pathlib import Path
from time import sleep, time

from batching import DEFAULT_BATCH_SIZE, DEFAULT_BATCH_WAIT_SECONDS
from indexing import build_index
from modelloader.model_backend import BACKENDS, MODEL_DIR
from retrieval import retrieve
from shared_tutor import DEFAULT_HOST, DEFAULT_PORT, remote_response, serve
from tutor import Tutor
from tutor_prompts import NO_ANSWER


ROOT = Path(__file__).resolve().parent


def show_sources(passages, *, excerpts=False):
    for number, (source, location, *body) in enumerate(passages, start=1):
        if isinstance(location, int):
            location = f"PDF page {location}"
        print(f"[{number}] {source}, {location}")
        if excerpts:
            print(body[0], end="\n\n")


def show_answer(respond, question, history=(), *, prefix=""):
    started = False

    def print_chunk(text):
        nonlocal started
        print(text if started else prefix + text, end="", flush=True)
        started = True

    reply, sources = respond(question, history, print_chunk)
    print("" if started else prefix + reply)
    if sources:
        print("\nRetrieved sources")
        show_sources(sources)
    print()
    return reply


def run_chat(respond):
    history = deque(maxlen=3)
    print("Syllabus tutor. Ask a question or follow up on an answer. Press Enter on a blank line to exit.")
    while question := input("You: ").strip():
        reply = show_answer(respond, question, history, prefix="Tutor: ")
        if reply != NO_ANSWER:
            history.append((question, reply))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=ROOT / "Docs")
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "Gemma",
                        help="Local chat checkpoint directory or .gguf file")
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="Auto selects llama.cpp for .gguf files and Transformers for directories")
    parser.add_argument("--context-size", type=int,
                        help="Total input and output token context for GGUF or vLLM")
    parser.add_argument("--gpu-layers", type=int,
                        help="GGUF llama.cpp GPU layers (0 for CPU, -1 for all layers)")
    parser.add_argument("--chat-format", help="Override the chat template format for llama.cpp")
    parser.add_argument("--tokenizer", help="vLLM tokenizer directory or Hugging Face repo ID")
    parser.add_argument("--index", type=Path, default=ROOT / "passages.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Rebuild the document search index")
    server = commands.add_parser("serve", help="Load one model for terminal clients")
    server.add_argument("--host", default=DEFAULT_HOST, help="IPv4 address or hostname to listen on")
    server.add_argument("--port", type=int, default=DEFAULT_PORT)
    server.add_argument("--max-batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Maximum prompts per generation batch (default: {DEFAULT_BATCH_SIZE})")
    server.add_argument("--batch-wait-ms", type=float, default=DEFAULT_BATCH_WAIT_SECONDS * 1000,
                        help="Time to collect a partial batch in milliseconds (default: %(default)g)")
    chat = commands.add_parser("chat", help="Start a syllabus tutoring session with follow-up questions")
    for command, help_text in (
        ("search", "Show matching passages without loading a model"),
        ("ask", "Answer one question with the selected model"),
    ):
        commands.add_parser(command, help=help_text).add_argument("question")
    for client in (chat, commands.choices["ask"]):
        client.add_argument("--shared", action="store_true", help="Use the running shared tutor")
        client.add_argument("--host", help="Connect to the shared tutor at this address (implies --shared)")
        client.add_argument("--port", type=int, default=DEFAULT_PORT, help="Shared tutor port")
    commands.choices["ask"].add_argument("--start-at", type=datetime.fromisoformat,
                                         help="Send at this ISO 8601 date and time (local time if no offset)")
    args = parser.parse_args()
    if args.command == "serve" and args.max_batch_size < 1:
        parser.error("--max-batch-size must be positive")
    if args.command == "serve" and (not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0):
        parser.error("--batch-wait-ms must be finite and nonnegative")
    index = args.index.resolve()
    try:
        if args.command == "index":
            build_index(args.docs, index)
            return 0

        tutor = Tutor(
            index, args.model, backend=args.backend, context_size=args.context_size,
            gpu_layers=args.gpu_layers, chat_format=args.chat_format, tokenizer=args.tokenizer,
        )
        if args.command == "serve":
            serve(args.port, tutor, host=args.host, max_batch_size=args.max_batch_size,
                  batch_wait=args.batch_wait_ms / 1000)
            return 0

        if args.command in {"ask", "chat"}:
            respond = tutor.respond
            if args.shared or args.host is not None:
                respond = partial(remote_response, args.port, host=args.host or DEFAULT_HOST)
            if args.command == "chat":
                run_chat(respond)
            elif args.question.strip():
                if args.start_at is not None:
                    delay = args.start_at.timestamp() - time()
                    if delay <= 0:
                        raise ValueError("--start-at must be in the future")
                    print(f"Waiting to send until {args.start_at.isoformat(sep=' ')}", file=sys.stderr)
                    sleep(delay)
                show_answer(respond, args.question.strip())
            return 0

        question = args.question.strip()
        if not question:
            return 0
        passages = retrieve(index, question)
        if not passages:
            print(NO_ANSWER)
        else:
            show_sources(passages, excerpts=True)
    except (EOFError, KeyboardInterrupt):
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
