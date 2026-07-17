"""GPU panel — local admin for rented GPU boxes (download HF models, run vLLM).

Run:  py -3 gpupanel\\src\\server.py [--port 8642]
then open http://127.0.0.1:8642

Stdlib only. Binds 127.0.0.1 by design — the config file holds API tokens.
route() is pure dispatch (cfg + runner injected) so the whole API tests offline.
"""
import argparse
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boxops as B  # noqa: E402
import config as C  # noqa: E402
import sshx  # noqa: E402

STATIC = Path(__file__).resolve().parent.parent / "static"


def save_partial(body, path=None):
    """Merge a partial config over the FILE content (not over DEFAULTS), so
    defaults that the user never touched keep tracking code updates."""
    p = Path(path) if path else C.CONFIG_PATH
    raw = json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}
    C.save(C._merge(raw, body or {}), p)


def route(cfg, method, path, query, body, runner=sshx.run):
    """(status_code, payload dict) for one API call."""
    srv = C.active_server(cfg)

    def need_server(fn):
        if not srv:
            return {"ok": False, "error": "no active server — add one in Servers "
                                          "and click 'use'"}
        return fn()

    if method == "GET" and path == "/api/state":
        return 200, {"ok": True, "config": cfg}
    if method == "POST" and path == "/api/config":
        save_partial(body)
        return 200, {"ok": True, "config": C.get()}

    if method == "POST" and path == "/api/test":
        name = (body or {}).get("server")
        target = next((s for s in cfg["servers"] if s["name"] == name), srv)
        if not target:
            return 200, {"ok": False, "error": "server not found"}
        return 200, B.probe(cfg, target, runner)

    if method == "GET" and path == "/api/disk":
        return 200, need_server(lambda: B.disk(cfg, srv, runner))
    if method == "POST" and path == "/api/download":
        return 200, need_server(
            lambda: B.download_start(cfg, srv, (body or {}).get("repo", ""), runner))
    if method == "GET" and path == "/api/download_status":
        repo = (query.get("repo") or [""])[0]
        return 200, need_server(lambda: B.download_status(cfg, srv, repo, runner))
    if method == "POST" and path == "/api/delete":
        return 200, need_server(
            lambda: B.delete_model(cfg, srv, (body or {}).get("repo", ""), runner))

    if method == "POST" and path == "/api/vllm/start":
        model = C.find_model(cfg, (body or {}).get("model", ""))
        if not model:
            return 200, {"ok": False, "error": "model not found in registry"}
        return 200, need_server(lambda: B.vllm_start(cfg, srv, model, runner))
    if method == "POST" and path == "/api/vllm/kill":
        return 200, need_server(lambda: B.vllm_kill(cfg, srv, runner))
    if method == "GET" and path == "/api/vllm/status":
        return 200, need_server(lambda: B.vllm_status(cfg, srv, runner))
    if method == "GET" and path == "/api/vllm/log":
        n = (query.get("n") or ["100"])[0]
        return 200, need_server(lambda: B.vllm_log(cfg, srv, n, runner))
    if method == "GET" and path == "/api/health":
        return 200, need_server(lambda: B.health(srv))

    if method == "GET" and path == "/api/env":
        model = C.find_model(cfg, (query.get("model") or [""])[0])
        shell = (query.get("shell") or ["powershell"])[0]
        if not srv or not model:
            return 200, {"ok": False, "error": "need an active server and a model"}
        return 200, {"ok": True, "env": B.env_block(srv, model, shell)}

    return 404, {"ok": False, "error": f"no route: {method} {path}"}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload, ctype="application/json"):
        data = (json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if ctype == "application/json" else payload)
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle(self, method):
        parsed = urllib.parse.urlparse(self.path)
        if method == "GET" and parsed.path == "/":
            page = (STATIC / "index.html").read_bytes()
            return self._send(200, page, "text/html")
        body = None
        if method == "POST":
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
        query = urllib.parse.parse_qs(parsed.query)
        try:
            code, payload = route(C.get(), method, parsed.path, query, body)
        except Exception as e:  # remote ops already catch; this is a code bug net
            code, payload = 500, {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self._send(code, payload)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def log_message(self, fmt, *args):  # quiet: one line, no per-request spam
        if "/api/" not in (args[0] if args else ""):
            return
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    cfg = C.get()
    host = cfg["panel"]["host"]
    port = a.port or cfg["panel"]["port"]
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"GPU panel: http://{host}:{port}  (config: {C.CONFIG_PATH})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
