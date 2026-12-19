"""Measure concurrent client requests against a running DocRAG server."""

import argparse
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from threading import Barrier
from time import perf_counter


@dataclass
class Result:
    latency: float
    queue: float
    tokens: int | None
    generation: float | None
    batch_size: int | None = None
    first_text: float | None = None
    last_text: float | None = None
    text_chunks: int = 0


def request_answer(args, start):
    start.wait()
    sent = perf_counter()
    payload = json.dumps({"question": args.question, "history": [], "metrics": True})
    connection = HTTPConnection(args.host, args.port, timeout=args.timeout)
    waiting = generating = None
    first_text = last_text = None
    text_chunks = 0
    try:
        connection.request("POST", "/chat", payload, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} {response.reason}")
            for line in response:
                now = perf_counter()
                event = json.loads(line)
                if event.get("status") == "waiting":
                    waiting = now
                elif event.get("status") == "generating":
                    generating = now
                elif "error" in event:
                    raise RuntimeError(event["error"])
                elif event.get("text"):
                    text_chunks += 1
                    if first_text is None:
                        first_text = now
                    last_text = now
                elif "reply" in event:
                    metrics = event.get("metrics")
                    if metrics is not None and not metrics.get("output_tokens"):
                        raise RuntimeError("No tokens generated. Try a question covered by the indexed documents")
                    if waiting is None or generating is None:
                        raise RuntimeError("Server omitted request status events")
                    return Result(now - sent, generating - waiting,
                                  metrics["output_tokens"] if metrics is not None else None,
                                  metrics["generation_seconds"] if metrics is not None else None,
                                  metrics.get("batch_size") if metrics is not None else None,
                                  first_text, last_text, text_chunks)
        raise RuntimeError("Server closed the stream before sending an answer")
    finally:
        connection.close()


def run_batch(args, clients):
    start = Barrier(clients + 1)
    results = []
    errors = []
    with ThreadPoolExecutor(max_workers=clients) as pool:
        try:
            requests = [pool.submit(request_answer, args, start) for _ in range(clients)]
        except BaseException:
            start.abort()
            raise
        began = perf_counter()
        start.wait()
        for request in requests:
            try:
                results.append(request.result())
            except (OSError, HTTPException, RuntimeError, ValueError) as exc:
                errors.append(str(exc))
    return results, errors, perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8],
                        help="Concurrent clients per burst (default: 1 2 4 8)")
    parser.add_argument("--question", default="Explain photosynthesis and describe how plants use sunlight.")
    parser.add_argument("--timeout", type=float, default=180,
                        help="Socket inactivity timeout in seconds, including queue waits (default: 180)")
    parser.add_argument("--max-latency", type=float,
                        help="Optional maximum allowed end-to-end latency in seconds for every reply")
    parser.add_argument("--require-full-batch", action="store_true",
                        help="Count a burst as passing only if all its clients ran in one model batch")
    args = parser.parse_args()
    if any(clients < 1 for clients in args.clients) or not 1 <= args.port <= 65535:
        parser.error("Client counts must be positive and the port must be between 1 and 65535")
    limits = [args.timeout] if args.max_latency is None else [args.timeout, args.max_latency]
    if any(not math.isfinite(limit) or limit <= 0 for limit in limits):
        parser.error("Timeout and latency limits must be finite and positive")
    if not args.question.strip() or len(args.question) > 8000:
        parser.error("Supply a nonblank question of up to 8000 characters")

    print(f"Warming up {args.host}:{args.port} with one request...", flush=True)
    warmup, errors, _ = run_batch(args, 1)
    if errors:
        print(f"Warm-up failed: {errors[0]}")
        return 1
    if warmup[0].tokens is None:
        print("Server did not report token metrics. Throughput columns will show n/a.")
    if args.require_full_batch and warmup[0].batch_size is None:
        print("Server did not report batch sizes. Restart it with the updated server code.")
        return 1

    print("Clients  OK  Failed  Wall(s)  Avg queue(s)  p95 total(s)  Max total(s)  Tokens  Req tok/s  Burst tok/s  Max batch",
          flush=True)
    best = 0
    failed = False
    for clients in sorted(set(args.clients)):
        results, errors, elapsed = run_batch(args, clients)
        batch_sizes = [result.batch_size for result in results if result.batch_size is not None]
        print(f"{clients:7d} {len(results):3d} {len(errors):7d} {elapsed:8.2f}", end="")
        if results:
            latencies = sorted(result.latency for result in results)
            p95 = latencies[math.ceil(0.95 * len(latencies)) - 1]
            queue = statistics.mean(result.queue for result in results)
            print(f" {queue:13.2f} {p95:13.2f} {latencies[-1]:13.2f}", end="")
            if all(result.tokens is not None for result in results):
                tokens = sum(result.tokens for result in results)
                gen_seconds = sum(result.generation for result in results)
                print(f" {tokens:7d} {tokens / gen_seconds:10.2f} {tokens / elapsed:12.2f}", end="")
            else:
                print(f" {'n/a':>7} {'n/a':>10} {'n/a':>12}", end="")
            print(f" {max(batch_sizes, default='n/a'):>10}", end="")
        print(flush=True)
        if clients == 2 and len(results) == 2:
            for number, result in enumerate(results, start=1):
                duration = (result.last_text - result.first_text) if result.first_text is not None else 0
                print(f"  Client {number}: {result.text_chunks} text chunks over {duration:.3f}s")
            if all(result.first_text is not None for result in results):
                overlap = min(result.last_text for result in results) - max(
                    result.first_text for result in results
                )
                print(f"  Stream overlap: {max(0, overlap):.3f}s", flush=True)
            else:
                print("  Stream overlap unavailable: at least one reply had no text events", flush=True)
        for error in dict.fromkeys(errors):
            print(f"  Error: {error}")
        within_limit = args.max_latency is None or all(r.latency <= args.max_latency for r in results)
        if not within_limit:
            print(f"  At least one reply exceeded {args.max_latency:g} seconds")
        full_batch = len(batch_sizes) == clients and all(size == clients for size in batch_sizes)
        if args.require_full_batch and not errors and not full_batch:
            print(f"  Burst did not run in one batch of {clients}. Largest observed batch: {max(batch_sizes, default='n/a')}")
        if not errors and within_limit and (not args.require_full_batch or full_batch):
            best = clients
        else:
            failed = True
        if errors:
            break

    metric = "full batch" if args.require_full_batch else "client count"
    print(f"Largest tested {metric} that passed: {best or 'none'}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
