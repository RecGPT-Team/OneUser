"""Local browser demo mounted directly on the unified InteractiveEnvironment."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit

from .datasets.catalog import ASSETS, load_catalog_session
from .environment import InteractiveEnvironment
from .types import Action

WEB = Path(__file__).with_name("web")


class DemoSession:
    def __init__(self, layout: str = "double_column", modality: str = "gui") -> None:
        self.env = InteractiveEnvironment(modality=modality)
        self.env.reset(load_catalog_session(ASSETS, feed_layout=layout), seed=42)
        self.trace: list[dict] = []
        self.lock = threading.Lock()

    def payload(self) -> dict:
        env = self.env
        current = env.current_item
        products = list(env.visible_items) if current is None else [current]
        media = [
            {
                "title": p.title,
                **({"video": "/assets/" + Path(p.video).name} if p.video else {}),
                **({"audio": "/assets/" + Path(p.audio).name} if p.audio else {}),
            }
            for p in products
            if p.video or p.audio
        ]
        return {
            "page": env.page,
            "layout": env.layout.kind if env.layout else "double_column",
            "modality": env.modality,
            "observation": asdict(env.observe()),
            "media": media,
            "done": env.done,
            "actions": [asdict(a) for a in env.available_actions()],
            "trace": self.trace,
        }

    def step(self, data: dict) -> dict:
        if len(self.trace) >= 100:
            raise ValueError("Start a new session after 100 attempts")
        action = Action(data["name"], data.get("arguments", {}))
        if not isinstance(action.name, str) or not isinstance(action.arguments, dict):
            raise ValueError("Invalid action")
        result = self.env.step(action)
        self.trace.append(
            {
                "attempt": len(self.trace) + 1,
                "action": asdict(action),
                "events": [dict(e) for e in result.events],
                "rejected": result.reject_reason,
                "page": result.observation.page,
            }
        )
        return self.payload()


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        del format, args

    def send(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, obj: dict, code: int = 200) -> None:
        self.send(
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            code,
        )

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/app.js", "/style.css"):
            file = WEB / (path[1:] or "index.html")
        elif path.startswith("/assets/") and Path(path).name == path.removeprefix(
            "/assets/"
        ):
            file = ASSETS / Path(path).name
            if file.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".webm", ".mp4", ".wav", ".mp3", ".ogg"):
                self.send_error(404)
                return
        else:
            self.send_error(404)
            return
        if not file.is_file():
            self.send_error(404)
            return
        self.send(
            file.read_bytes(),
            mimetypes.guess_type(file.name)[0] or "application/octet-stream",
        )

    def do_POST(self) -> None:
        try:
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.reply({"error": "Origin mismatch"}, 403)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not (0 < length <= 16384):
                self.reply({"error": "Invalid request size"}, 400)
                return
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
            if self.path == "/api/reset":
                session = DemoSession(
                    data.get("layout", "double_column"), data.get("modality", "gui")
                )
                token = secrets.token_urlsafe(24)
                with self.server.guard:
                    self.server.sessions[token] = session
                    if len(self.server.sessions) > 64:
                        self.server.sessions.popitem(last=False)
                self.reply({"session": token, **session.payload()})
                return
            with self.server.guard:
                session = self.server.sessions.get(data.get("session"))
            if session is None:
                self.reply({"error": "Start a new session"}, 404)
                return
            with session.lock:
                if self.path == "/api/step":
                    self.reply(session.step(data["action"]))
                    return
                if self.path == "/api/modality":
                    if data["modality"] not in ("text", "gui", "multimodal"):
                        raise ValueError("Invalid modality")
                    session.env.modality = data["modality"]
                    self.reply(session.payload())
                    return
                if self.path == "/api/layout":
                    session.env.set_feed_layout(data["layout"])
                    self.reply(session.payload())
                    return
                self.reply({"error": "Unknown operation"}, 404)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            self.reply({"error": str(exc)}, 400)


def server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), DemoHandler)
    httpd.sessions = OrderedDict()
    httpd.guard = threading.Lock()
    return httpd
