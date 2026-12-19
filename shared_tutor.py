"""Share one model across terminal clients."""

import json
import socket
from functools import partial
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from batching import DEFAULT_BATCH_SIZE, DEFAULT_BATCH_WAIT_SECONDS, BatchGenerator


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 65_536


class TutorHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def do_POST(self):
        if self.headers.get("Host", "").lower() not in self.server.allowed_hosts:
            self.send_error(400, "Invalid host")
            return
        if self.path != "/chat":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415, "Expected application/json")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(size))
            question = request["question"]
            history = request["history"]
            include_metrics = request.get("metrics") is True
            if not isinstance(question, str) or not question.strip() or len(question) > 8000:
                raise ValueError("Invalid question")
            if not isinstance(history, list) or len(history) > 3 or any(
                not isinstance(turn, list) or len(turn) != 2
                or any(not isinstance(value, str) for value in turn)
                for turn in history
            ):
                raise ValueError("Invalid history")
        except (KeyError, OSError, TypeError, ValueError):
            self.send_error(400, "Invalid tutor request")
            return

        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.send_event({"status": "waiting"})
            options = {"metrics": {}} if include_metrics else {}
            started = False

            def start_generation():
                nonlocal started
                if not started:
                    self.send_event({"status": "generating"})
                    started = True

            reply, sources = self.server.tutor.respond(
                question, history, lambda text: self.send_event({"text": text}),
                generate=partial(self.server.batcher.generate, on_start=start_generation), **options
            )
            start_generation()
            self.send_event({"reply": reply, "sources": sources, **options})
        except (ConnectionError, TimeoutError):
            return
        except Exception as exc:
            try:
                self.send_event({"error": str(exc)})
            except (ConnectionError, TimeoutError):
                return

    def send_event(self, event):
        self.wfile.write((json.dumps(event) + "\n").encode("utf-8"))
        self.wfile.flush()


class TutorServer(ThreadingHTTPServer):
    # A client burst can arrive faster than the accept loop starts handler threads.
    request_queue_size = socket.SOMAXCONN

    def __init__(self, port, tutor, *, host=DEFAULT_HOST, max_batch_size=DEFAULT_BATCH_SIZE,
                 batch_wait=DEFAULT_BATCH_WAIT_SECONDS):
        address = socket.gethostbyname(host) if host else "0.0.0.0"
        if address == "0.0.0.0":
            raise ValueError("Choose a specific IPv4 address or hostname for the shared tutor")
        self.tutor = tutor
        self.batcher = None
        super().__init__((address, port), TutorHandler)
        try:
            model = tutor.load()
            self.batcher = BatchGenerator(
                model.generate_batch, max_batch_size=max_batch_size if model.supports_batching else 1,
                batch_wait=batch_wait,
            )
        except BaseException:
            self.server_close()
            raise
        names = {host.lower(), address}
        self.allowed_hosts = {f"{name}:{self.server_port}" for name in names}
        if self.server_port == 80:
            self.allowed_hosts.update(names)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.allow_reuse_address = False
        super().server_bind()

    def server_close(self):
        super().server_close()
        if self.batcher is not None:
            self.batcher.close()


def serve(port, tutor, *, host=DEFAULT_HOST, max_batch_size=DEFAULT_BATCH_SIZE,
          batch_wait=DEFAULT_BATCH_WAIT_SECONDS):
    with TutorServer(port, tutor, host=host, max_batch_size=max_batch_size, batch_wait=batch_wait) as server:
        effective_size = server.batcher.max_batch_size
        if effective_size != max_batch_size:
            print(f"The selected backend handles one prompt at a time. "
                  f"Requested batch size {max_batch_size} reduced to {effective_size}.", flush=True)
        print(f"Shared tutor ready on {host}:{server.server_port} "
              f"(up to {effective_size} prompts per batch). Press Ctrl+C to stop.", flush=True)
        server.serve_forever()


def remote_response(port, question, history, on_text, *, host=DEFAULT_HOST):
    payload = json.dumps({
        "question": question,
        "history": [[prompt[:1000], reply[:1600]] for prompt, reply in history],
    }, ensure_ascii=False).encode("utf-8")
    connection = HTTPConnection(host, port, timeout=5)
    try:
        try:
            connection.connect()
        except OSError as exc:
            raise RuntimeError(
                f"Cannot connect to the shared tutor at {host}:{port}. "
                "Check that rag.py serve is running and the address is reachable."
            ) from exc
        # CPU inference can take longer than the connection timeout.
        connection.sock.settimeout(None)
        connection.request("POST", "/chat", body=payload, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Shared tutor rejected the request (HTTP {response.status})")
            for line in response:
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(event["error"])
                if "text" in event:
                    on_text(event["text"])
                if "reply" in event:
                    return event["reply"], event["sources"]
    except HTTPException as exc:
        raise RuntimeError("Lost the connection to the shared tutor") from exc
    finally:
        connection.close()
    raise RuntimeError("Shared tutor closed the response before the answer finished")
