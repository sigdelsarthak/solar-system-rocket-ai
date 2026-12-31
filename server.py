"""
server.py - Local HTTP Server & 3D API for the Solar System Rocket AI.

Run with:
    python3 orbital_drop_ai/server.py

Then open http://127.0.0.1:8765 in your browser. Works 100% offline!
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from evolution import EvolutionManager


HOST = "127.0.0.1"
PORT = int(os.environ.get("ORBITAL_PORT", "8765"))

manager = EvolutionManager(pop_size=8)
sim_lock = threading.Lock()


class OrbitalHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def _serve_file(self, rel_path: str, content_type: str) -> None:
        full_path = os.path.join(BASE_DIR, rel_path)
        if not os.path.isfile(full_path):
            self.send_error(404, "File Not Found")
            return
        with open(full_path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._serve_file("index.html", "text/html; charset=utf-8")
            return

        if self.path == "/vendor/three.min.js":
            self._serve_file(os.path.join("vendor", "three.min.js"), "application/javascript; charset=utf-8")
            return

        if self.path == "/sim.js":
            self._serve_file("sim.js", "application/javascript; charset=utf-8")
            return

        if self.path == "/api/state":
            with sim_lock:
                self._send_json({
                    "tries": manager.tries,
                    "aim_pct": manager.best_aim_pct,
                    "total_hits": manager.total_hits,
                    "config": manager.config.to_dict(),
                })
            return

        self.send_error(404, "Not Found")

    def do_POST(self):
        body = self._read_json_body()

        if self.path == "/api/launch":
            with sim_lock:
                report = manager.launch_best()
            self._send_json(report)
            return

        if self.path == "/api/train_step":
            steps = int(body.get("steps", 1))
            with sim_lock:
                report = manager.train_step(steps=steps, record_frames=True)
            self._send_json(report)
            return

        if self.path == "/api/set_target":
            with sim_lock:
                manager.set_target(
                    x=body.get("x", manager.config.target_x),
                    y=body.get("y", manager.config.target_y),
                    z=body.get("z", manager.config.target_z),
                    name=body.get("name"),
                    body_id=body.get("body_id"),
                )
                payload = {
                    "ok": True,
                    "aim_pct": manager.best_aim_pct,
                    "config": manager.config.to_dict(),
                }
            self._send_json(payload)
            return

        if self.path == "/api/move_object":
            with sim_lock:
                manager.move_object(
                    obj_id=body.get("id", ""),
                    x=body.get("x", 0.0),
                    y=body.get("y", 0.0),
                    z=body.get("z", 0.0),
                )
                payload = {
                    "ok": True,
                    "aim_pct": manager.best_aim_pct,
                    "config": manager.config.to_dict(),
                }
            self._send_json(payload)
            return

        if self.path == "/api/reset":
            keep_layout = bool(body.get("keep_layout", False))
            with sim_lock:
                manager.reset(keep_layout=keep_layout)
                payload = {
                    "ok": True,
                    "tries": 0,
                    "aim_pct": 0,
                    "total_hits": 0,
                    "config": manager.config.to_dict(),
                }
            self._send_json(payload)
            return

        self.send_error(404, "Not Found")


def main():
    server = ThreadingHTTPServer((HOST, PORT), OrbitalHandler)
    print(f"\n  3D Solar System Rocket AI running at http://{HOST}:{PORT}")
    print("  100% offline ready. Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
