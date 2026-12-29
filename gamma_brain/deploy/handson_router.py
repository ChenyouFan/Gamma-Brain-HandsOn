"""Route unchanged HandsOn requests to idle local policy replicas."""

import argparse
import json
import os
import time
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from tempfile import NamedTemporaryFile


def pin_metadata(path, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent) as handle:
        json.dump(metadata, handle, indent=2)
        handle.flush()
        try:
            os.link(handle.name, path)
        except FileExistsError:
            if json.loads(path.read_text()) != metadata:
                raise ValueError(f"Metadata belongs to a different policy: {path}")


def wait_for_metadata(backends):
    deadline = time.monotonic() + 300
    pinned = None
    for address in backends:
        while True:
            connection = HTTPConnection(address, timeout=5)
            try:
                connection.request("GET", "/")
                response = connection.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"{address} metadata HTTP {response.status}")
                metadata = json.loads(response.read())
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Policy did not start: {address}")
                time.sleep(0.5)
            finally:
                connection.close()
        if not isinstance(metadata, dict) or not metadata or (pinned is not None and metadata != pinned):
            raise ValueError(f"Policy metadata mismatch at {address}")
        pinned = metadata
    return pinned


class RouterHandler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, self.server.metadata)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        backend = self.server.idle.get()
        try:
            backend.request("POST", "/", body, {"Content-Type": "application/octet-stream"})
            response = backend.getresponse()
            status, payload = response.status, response.read()
        except (OSError, HTTPException) as exc:
            backend.close()
            status, payload = 502, json.dumps({"error": str(exc)}).encode()
        finally:
            self.server.idle.put(backend)
        self.log_message("backend=%s:%d status=%d", backend.host, backend.port, status)
        self.reply(status, payload)


class Router(ThreadingHTTPServer):
    request_queue_size = 64

    def __init__(self, port, backends, metadata_out, host="127.0.0.1"):
        if not backends or len(set(backends)) != len(backends) or any(not address for address in backends):
            raise ValueError("Expected distinct host:port backends")
        metadata = wait_for_metadata(backends)
        self.metadata = json.dumps(metadata).encode()
        self.idle = Queue()
        for address in backends:
            self.idle.put(HTTPConnection(address, timeout=120))
        super().__init__((host, port), RouterHandler)
        try:
            pin_metadata(metadata_out, metadata)
        except Exception:
            self.server_close()
            raise

    def server_close(self):
        super().server_close()
        while not self.idle.empty():
            self.idle.get_nowait().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backends", required=True)
    parser.add_argument("--metadata-out", required=True, type=Path)
    args = parser.parse_args()
    with Router(args.port, args.backends.split(","), args.metadata_out, host=args.host) as router:
        print(f"Serving {args.backends} on http://{args.host}:{router.server_port}", flush=True)
        router.serve_forever()


if __name__ == "__main__":
    main()
