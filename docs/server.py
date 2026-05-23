"""Static file server with COOP/COEP headers so onnxruntime-web's
SharedArrayBuffer + multi-thread WASM works, and WebGPU is happy.

Usage: PYENV_VERSION=my-env python server.py [port]
"""

import http.server
import socketserver
import sys
from pathlib import Path

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
WEB_ROOT = Path(__file__).parent


class COOPCOEPHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kw):
        super().__init__(*args, directory=str(WEB_ROOT), **kw)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")


with socketserver.ThreadingTCPServer(("", PORT), COOPCOEPHandler) as httpd:
    httpd.allow_reuse_address = True
    print(f"Serving {WEB_ROOT} at http://localhost:{PORT}")
    httpd.serve_forever()
