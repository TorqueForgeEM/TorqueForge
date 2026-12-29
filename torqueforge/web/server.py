"""The HTTP server of the web front end (standard library only): files of the page, JSON API, access checks.

Who may talk to it:

* it listens on 127.0.0.1 only;
* the ``Host`` header must name this server (a foreign name that resolves to 127.0.0.1 is refused: DNS rebinding);
* a request that changes something must carry the ``Origin`` of this server, any other one may not carry a foreign one;
* every API call needs the token of the server start in ``X-TorqueForge-Token``. The page gets it from the fragment of
  the address printed at the start, which browsers do not send over the network;
* requests are limited in size, and only the files listed in :data:`FILES` are served.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .service import Service, ServiceError, WebSession, clean, machine_classes

HOST = "127.0.0.1"
MAX_JSON = 1 << 20  # [bytes] body of an API call
MAX_PROJECT = 512 << 20  # [bytes] an uploaded project file
STATIC = Path(__file__).parent / "static"
# address -> (file in ``static``, content type): nothing else is served
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/app.css": ("app.css", "text/css; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/charts.js": ("charts.js", "text/javascript; charset=utf-8"),
         "/icon.svg": ("icon.svg", "image/svg+xml")}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
                               "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


class WebServer(ThreadingHTTPServer):
    """The server with its sessions; ``url`` is the address of the page with the access token."""

    daemon_threads = True
    # (Windows: SO_REUSEADDR would let another program listen on the same port)
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int = 0, *, verbose: bool = False):
        self.token = secrets.token_urlsafe(32)
        self.verbose = verbose
        self.service = Service()
        super().__init__((HOST, port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in (HOST, "localhost")}
        self.service.notices.install()

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_port}/#token={self.token}"

    def close(self) -> None:
        """Stop the runs and free the port (after ``serve_forever`` has returned)."""
        self.service.close()
        self.server_close()
        self.service.notices.uninstall()

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exception(), ConnectionError | TimeoutError):  # (a page that was closed)
            super().handle_error(request, client_address)


def create_server(port: int = 0, *, verbose: bool = False) -> WebServer:
    """A server on 127.0.0.1 (``port`` 0: a free one), ready for ``serve_forever()``."""
    return WebServer(port, verbose=verbose)


class Handler(BaseHTTPRequestHandler):
    server: WebServer
    server_version, sys_version = "TorqueForge", ""
    protocol_version = "HTTP/1.1"
    timeout = 60  # [s] for a silent connection

    # -------------------------------------------------------------------------------------- requests
    def do_GET(self) -> None:
        self._handle(GET_ROUTES)

    def do_POST(self) -> None:
        self._handle(POST_ROUTES)

    def _handle(self, routes: dict) -> None:
        self._body_read = False
        try:
            self._check_access(changing=self.command != "GET")
            url = urlsplit(self.path)
            if self.command == "GET" and url.path in FILES:
                self._no_body()
                name, kind = FILES[url.path]
                self._send(200, (STATIC / name).read_bytes(), kind)
                return
            if not url.path.startswith("/api/"):
                raise ServiceError(404, "Not found.")
            self._check_token()
            route = routes.get(url.path)
            if route is None:
                other = POST_ROUTES if routes is GET_ROUTES else GET_ROUTES
                raise ServiceError(405 if url.path in other else 404, "Not found.")
            if self.command == "GET":
                self._no_body()
            route(self, {k: v[-1] for k, v in parse_qs(url.query).items()})
        except ServiceError as e:
            self._refuse(e.status, str(e), e.name)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:  # noqa: BLE001 – a defect: details in the console, not in the page
            traceback.print_exc()
            self._refuse(500, "Internal error – see the console of the server.")

    def _check_access(self, changing: bool) -> None:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts:
            raise ServiceError(403, "This server answers only under its own address.")
        origins = self.headers.get_all("Origin") or []
        if (changing or origins) and origins != [f"http://{hosts[0].lower()}"]:
            raise ServiceError(403, "Requests from other pages are refused.")

    def _check_token(self) -> None:
        given = self.headers.get("X-TorqueForge-Token", "")
        if not hmac.compare_digest(given.encode("utf-8", "replace"), self.server.token.encode()):
            raise ServiceError(401, "The access token is missing or belongs to an earlier start of the server: open "
                                    "the address the server has printed.")

    def session(self) -> WebSession:
        return self.server.service.get(self.headers.get("X-TorqueForge-Session"))

    # -------------------------------------------------------------------------------------- bodies
    def _length(self, limit: int) -> int:
        if self.headers.get("Transfer-Encoding"):
            raise ServiceError(411, "A request with a length is needed.")
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1 or not (lengths[0].isascii() and lengths[0].isdigit()):
            raise ServiceError(411, "A request with a length is needed.")
        n = int(lengths[0]) if len(lengths[0]) < 20 else limit + 1
        if n > limit:
            raise ServiceError(413, f"The request is larger than {limit >> 20} MB.")
        return n

    def _no_body(self) -> None:
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Length", "0") != "0":
            raise ServiceError(400, "A GET request has no body.")
        self._body_read = True

    def _need_type(self, kind: str) -> None:
        if self.headers.get_content_type() != kind:
            raise ServiceError(415, f"The content type must be {kind}.")

    def json_body(self) -> dict:
        self._need_type("application/json")
        raw = self.rfile.read(self._length(MAX_JSON))
        self._body_read = True

        def refuse(name):
            raise ValueError(f"{name} is not allowed")

        try:
            data = json.loads(raw.decode("utf-8"), parse_constant=refuse)
        except (ValueError, RecursionError) as e:
            raise ServiceError(400, "The request is not valid JSON.") from e
        if not isinstance(data, dict):
            raise ServiceError(400, "The request must be a JSON object.")
        return data

    def file_body(self, path: str, limit: int) -> None:
        """Write the body into the file ``path``."""
        self._need_type("application/octet-stream")
        left = self._length(limit)
        with open(path, "wb") as fh:
            while left:
                block = self.rfile.read(min(left, 1 << 20))
                if not block:
                    raise ConnectionAbortedError("The upload ended early.")
                fh.write(block)
                left -= len(block)
        self._body_read = True

    # -------------------------------------------------------------------------------------- answers
    def _start(self, status: int, kind: str, length: int, extra: dict | None = None) -> None:
        self.send_response(status)
        for k, v in ({"Content-Type": kind, "Content-Length": str(length)} | SECURITY_HEADERS | (extra or {})).items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self._start(status, kind, len(body))
        self.wfile.write(body)

    def send_json(self, data, status: int = 200) -> None:
        text = json.dumps(clean(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._send(status, text.encode("utf-8"), "application/json; charset=utf-8")

    def _refuse(self, status: int, message: str, name: str | None = None) -> None:
        if not self._body_read:  # the unread body would be taken for the next request
            self.close_connection = True
        try:
            self.send_json({"error": message, "name": name}, status)
            if not self._body_read:  # (closing with data unread would reset the connection before the answer is read)
                self.connection.settimeout(0.5)
                self.rfile.read(min(self._length(MAX_PROJECT), MAX_JSON))
        except (OSError, ServiceError):
            self.close_connection = True

    def log_message(self, format, *args) -> None:
        if self.server.verbose:
            super().log_message(format, *args)


# ---------------------------------------------------------------------------------------------- API
def _get_types(h: Handler, _q: dict) -> None:
    h.send_json({"classes": machine_classes()})


def _get_state(h: Handler, _q: dict) -> None:
    h.send_json(h.session().state())


def _get_geometry(h: Handler, q: dict) -> None:
    h.send_json(h.session().geometry(q.get("view", "")))


def _get_events(h: Handler, q: dict) -> None:
    after = q.get("after", "0")
    if not (after.isascii() and after.isdigit() and len(after) < 12):
        raise ServiceError(400, "'after' must be the number of an event.")
    h.send_json(h.session().events(int(after)))


def _get_results(h: Handler, _q: dict) -> None:
    h.send_json(h.session().results())


def _get_project(h: Handler, _q: dict) -> None:
    session = h.session()
    folder = tempfile.mkdtemp(prefix="tf_web_")
    try:
        path, name = session.save_project(folder)
        with open(path, "rb") as fh:
            h._start(200, "application/octet-stream", os.path.getsize(path),
                     {"Content-Disposition": f'attachment; filename="{name}"'})
            shutil.copyfileobj(fh, h.wfile, 1 << 20)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _post_session(h: Handler, _q: dict) -> None:
    h.json_body()
    s = h.server.service.create()
    h.send_json({"session": s.id, "state": s.state()}, 201)


def _post_type(h: Handler, _q: dict) -> None:
    body = h.json_body()
    h.send_json(h.session().set_type(body.get("type"), body.get("class")))


def _post_values(h: Handler, _q: dict) -> None:
    body = h.json_body()
    h.send_json(h.session().set_values(body.get("values"), body.get("section")))


def _post_run(h: Handler, _q: dict) -> None:
    body = h.json_body()
    h.send_json(h.session().start(body.get("analyses"), body.get("force") is True), 202)


def _post_cancel(h: Handler, _q: dict) -> None:
    h.json_body()
    h.send_json(h.session().cancel())


def _post_project(h: Handler, _q: dict) -> None:
    session = h.session()
    folder = tempfile.mkdtemp(prefix="tf_web_")
    try:
        path = os.path.join(folder, "upload.tqf")
        h.file_body(path, MAX_PROJECT)
        h.send_json(session.load_project(path))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


GET_ROUTES = {"/api/types": _get_types, "/api/state": _get_state, "/api/geometry": _get_geometry,
              "/api/run/events": _get_events, "/api/results": _get_results, "/api/project": _get_project}
POST_ROUTES = {"/api/session": _post_session, "/api/type": _post_type, "/api/values": _post_values,
               "/api/run": _post_run, "/api/run/cancel": _post_cancel, "/api/project": _post_project}


def serve_in_thread(server: WebServer) -> threading.Thread:
    """``serve_forever`` in a daemon thread (tests, notebooks)."""
    t = threading.Thread(target=server.serve_forever, name="torqueforge web server", daemon=True)
    t.start()
    return t
