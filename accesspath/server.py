"""Local research map and comparison API. Run python -m accesspath.server."""

import argparse
import json
import math
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Timer

from .agent import dialogue, local_model
from .preferences import preview
from .data import DEFAULT, ROOT
from .routing import PROFILES, Planner


def settings(data):
    name = data.get("profile", "Manual wheelchair")
    if name not in PROFILES:
        raise ValueError("Unknown mobility profile.")
    profile = PROFILES[name].copy()
    for key in ("step_free", "smooth"):
        if key in data:
            if type(data[key]) is not bool:
                raise ValueError("Invalid preference.")
            profile[key] = data[key]
    grade = data.get("max_grade", profile["max_grade"])
    if (
        type(grade) not in (int, float)
        or not math.isfinite(grade)
        or not 0 <= grade <= 100
    ):
        raise ValueError("Grade must be a percentage from 0 to 100.")
    profile["max_grade"] = grade
    return profile


def create_server(data, port, model=None):
    planner = Planner(data)
    graph = json.dumps(dict(**data, profiles=PROFILES, assistant=bool(model))).encode()

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, status=200, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/ui.css": ("ui.css", "text/css"),
                "/ui.js": ("ui.js", "application/javascript"),
            }
            files["/vision"] = ("vision.html", "text/html; charset=utf-8")
            if self.path == "/api/map":
                return self.send(graph)
            if self.path not in files:
                return self.send(b'{"error":"Not found"}', 404)
            name, mime = files[self.path]
            self.send((ROOT / "web" / name).read_bytes(), mime=mime)

        def do_POST(self):
            try:
                if self.path not in ("/api/compare", "/api/ask", "/api/preferences"):
                    return self.send(b'{"error":"Not found"}', 404)
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Send JSON.")
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 12000:
                    raise ValueError("Invalid request size.")
                d = json.loads(self.rfile.read(size))
                if not isinstance(d, dict):
                    raise ValueError("Expected an object.")
                if self.path == "/api/preferences":
                    current = dict(profile=d.get("profile", "Manual wheelchair"), **settings(d))
                    result = preview(d.get("question", ""), current)
                else:
                    profile = settings(d)
                    closed = d.get("closed", [])
                    if not isinstance(closed, list) or not all(
                        isinstance(k, str) for k in closed
                    ):
                        raise ValueError("Invalid closures.")
                    if self.path == "/api/compare":
                        result = planner.compare(d["start"], d["end"], profile, closed)
                    else:
                        if not model:
                            raise ValueError(
                                "Start the server with --ollama-model to use the assistant."
                            )
                        result = dialogue(
                            planner,
                            d["start"],
                            d["end"],
                            profile,
                            d["question"],
                            local_model(model),
                            closed,
                        )
                self.send(json.dumps(result, allow_nan=False).encode())
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                self.send(json.dumps({"error": str(exc)}).encode(), 400)
            except (OSError, TimeoutError):
                self.send(
                    b'{"error":"Local model service unavailable. Check the local model server."}',
                    503,
                )

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", default=DEFAULT)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ollama-model")
    group.add_argument(
        "--llama",
        action="store_true",
        help="Use a local llama.cpp server on port 8080.",
    )
    a = p.parse_args()
    with open(a.map, encoding="utf8") as f:
        server = create_server(
            json.load(f), a.port, "llama.cpp" if a.llama else a.ollama_model
        )
    with server:
        url = f"http://127.0.0.1:{server.server_port}"
        print("Open", url, flush=True)
        if a.open:
            Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
