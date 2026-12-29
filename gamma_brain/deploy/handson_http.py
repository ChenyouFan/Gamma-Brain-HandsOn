"""Serve Gamma-Brain action chunks to the official HandsOn physical EEF52 HTTP client."""

import argparse
import io
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from gamma_brain.deploy.handson_router import pin_metadata
from gamma_brain.deploy.policy import DENOISE_STEPS, HandsOnPolicy

LOG = logging.getLogger(__name__)


class PolicyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, code, payload):
        data = json.dumps(payload, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, self.server.policy.metadata)

    def do_POST(self):
        try:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            with np.load(io.BytesIO(body), allow_pickle=False) as packet:
                actions = self.server.policy.predict(packet)
        except Exception as exc:
            LOG.exception("Policy request failed")
            self.reply(500, {"error": str(exc)})
            return
        self.reply(200, {"actions": actions.tolist()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    publication = parser.add_mutually_exclusive_group(required=True)
    publication.add_argument("--write-metadata", type=Path)
    publication.add_argument("--replica", action="store_true", help="Let the pool router pin the metadata")
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ode-steps", type=int, choices=(DENOISE_STEPS,), default=DENOISE_STEPS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--seed-stride", type=int, default=1)
    parser.add_argument(
        "--check", action="store_true", help="Load on CPU, write metadata and exit before binding"
    )
    parser.add_argument(
        "--checkpoint-sha256",
        choices=["b5454c15e590bfa9901bff5deea6f0f391600a740963b6de17050aa7c18f0b26"],
        help="Record the published digest after checking SHA256SUMS separately",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    policy = HandsOnPolicy(
        args.checkpoint,
        args.text_cache,
        "cpu" if args.check else args.device,
        args.ode_steps,
        args.seed_offset,
        args.seed_stride,
    )
    if args.checkpoint_sha256:
        policy.metadata["checkpoint_sha256"] = args.checkpoint_sha256
    if args.check:
        if args.write_metadata:
            pin_metadata(args.write_metadata, policy.metadata)
        print(json.dumps(policy.metadata))
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), PolicyHandler) as server:
        server.policy = policy
        if args.write_metadata is not None:
            pin_metadata(args.write_metadata, policy.metadata)
        LOG.info("Serving %s on http://127.0.0.1:%d", args.checkpoint, server.server_port)
        server.serve_forever()


if __name__ == "__main__":
    main()
