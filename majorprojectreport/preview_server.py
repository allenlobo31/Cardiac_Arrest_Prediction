"""Live-watch LaTeX -> PDF HTML preview server using Tectonic."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
TECTONIC = ROOT / ".bin" / "tectonic.exe"
MAIN_TEX = ROOT / "main.tex"
MAIN_PDF = ROOT / "main.pdf"
WATCH_EXTS = {".tex", ".bib", ".sty", ".cls", ".png", ".jpg", ".jpeg", ".pdf"}
IGNORE_DIRS = {".git", ".bin", "__pycache__", ".vscode", ".idea"}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Live PDF Preview — main.tex</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 16px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
    }
    .left, .right {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .title {
      font-weight: 600;
      font-size: 14px;
      letter-spacing: 0.2px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: #0f172a;
      border: 1px solid var(--border);
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--ok);
    }
    .badge.compiling .dot {
      background: var(--warn);
      animation: pulse 1s infinite;
    }
    .badge.error .dot { background: var(--err); }
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.35; }
    }
    .meta {
      font-size: 12px;
      color: var(--muted);
    }
    button, .btn-link {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      text-decoration: none;
    }
    button:hover, .btn-link:hover {
      border-color: var(--accent);
      color: var(--accent);
    }
    button.primary {
      background: #0284c7;
      border-color: #0284c7;
      color: #fff;
    }
    button.primary:hover {
      background: #0369a1;
      color: #fff;
    }
    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    iframe {
      flex: 1;
      width: 100%;
      height: 100%;
      border: none;
      background: #334155;
    }
    #log-drawer {
      display: none;
      height: 210px;
      background: #020617;
      border-top: 1px solid var(--border);
      padding: 10px 14px;
      overflow: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      line-height: 1.45;
      white-space: pre-wrap;
      color: #cbd5e1;
      flex-shrink: 0;
    }
    #log-drawer.open { display: block; }
  </style>
</head>
<body>
  <header>
    <div class="left">
      <span class="title">Live PDF Preview</span>
      <span id="status-badge" class="badge">
        <span class="dot"></span>
        <span id="status-text">Connecting...</span>
      </span>
      <span id="meta-text" class="meta"></span>
    </div>
    <div class="right">
      <button class="primary" onclick="triggerRecompile()">Recompile Now</button>
      <button onclick="toggleLog()">Toggle Log</button>
      <a class="btn-link" href="/pdf" target="_blank">Open Raw PDF</a>
    </div>
  </header>
  <main>
    <iframe id="pdf-frame" src="/pdf"></iframe>
    <pre id="log-drawer"></pre>
  </main>

  <script>
    let currentVersion = null;
    const badge = document.getElementById("status-badge");
    const statusText = document.getElementById("status-text");
    const metaText = document.getElementById("meta-text");
    const frame = document.getElementById("pdf-frame");
    const logDrawer = document.getElementById("log-drawer");

    function toggleLog() {
      logDrawer.classList.toggle("open");
    }

    async function triggerRecompile() {
      await fetch("/recompile", { method: "POST" });
      pollStatus();
    }

    async function pollStatus() {
      try {
        const res = await fetch("/status", { cache: "no-store" });
        const data = await res.json();

        badge.className = "badge " + data.state;
        if (data.state === "compiling") {
          statusText.textContent = "Compiling...";
        } else if (data.state === "error") {
          statusText.textContent = "Build Error";
          logDrawer.classList.add("open");
        } else {
          statusText.textContent = "Up to date";
        }

        const parts = [];
        if (data.last_file) parts.push("Changed: " + data.last_file);
        if (data.last_build_time) parts.push("Built: " + data.last_build_time);
        if (data.duration_s != null) parts.push(data.duration_s.toFixed(1) + "s");
        metaText.textContent = parts.join(" • ");

        logDrawer.textContent = data.log || "";

        if (currentVersion === null) {
          currentVersion = data.pdf_version;
        } else if (data.pdf_version !== currentVersion) {
          currentVersion = data.pdf_version;
          frame.src = "/pdf?v=" + encodeURIComponent(currentVersion);
        }
      } catch (err) {
        badge.className = "badge error";
        statusText.textContent = "Server disconnected";
      }
    }

    pollStatus();
    setInterval(pollStatus, 800);
  </script>
</body>
</html>
"""


class PreviewState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = "ready"
        self.log = ""
        self.last_file = ""
        self.last_build_time = ""
        self.duration_s: float | None = None
        self.pdf_version = self._get_pdf_mtime()
        self.compile_requested = False

    @staticmethod
    def _get_pdf_mtime() -> float:
        return MAIN_PDF.stat().st_mtime if MAIN_PDF.exists() else 0.0

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "state": self.state,
                "log": self.log,
                "last_file": self.last_file,
                "last_build_time": self.last_build_time,
                "duration_s": self.duration_s,
                "pdf_version": self.pdf_version,
            }

    def request_compile(self, reason: str) -> None:
        with self.lock:
            self.last_file = reason
            self.compile_requested = True


STATE = PreviewState()


def scan_files() -> dict[Path, float]:
    mtimes: dict[Path, float] = {}
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for name in files:
            p = Path(root) / name
            if p == MAIN_PDF or p.name == "final_report.pdf":
                continue
            if p.suffix.lower() in WATCH_EXTS:
                try:
                    mtimes[p] = p.stat().st_mtime
                except OSError:
                    pass
    return mtimes


def compile_loop() -> None:
    prev_mtimes = scan_files()
    while True:
        time.sleep(0.5)
        curr_mtimes = scan_files()
        changed = [
            str(p.relative_to(ROOT))
            for p, mt in curr_mtimes.items()
            if prev_mtimes.get(p) != mt
        ]
        if changed:
            prev_mtimes = curr_mtimes
            STATE.request_compile(", ".join(changed[:3]))
            # Debounce rapid multi-file saves
            time.sleep(0.4)
            prev_mtimes = scan_files()

        with STATE.lock:
            should_run = STATE.compile_requested
            STATE.compile_requested = False

        if should_run:
            run_tectonic()


def run_tectonic() -> None:
    if not TECTONIC.exists():
        with STATE.lock:
            STATE.state = "error"
            STATE.log = f"Tectonic not found at {TECTONIC}"
        return

    with STATE.lock:
        STATE.state = "compiling"

    start = time.time()
    proc = subprocess.run(
        [str(TECTONIC), str(MAIN_TEX.name)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    duration = time.time() - start
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")

    with STATE.lock:
        STATE.duration_s = duration
        STATE.log = output.strip()
        STATE.last_build_time = time.strftime("%H:%M:%S")
        if proc.returncode == 0:
            STATE.state = "ready"
            STATE.pdf_version = PreviewState._get_pdf_mtime()
        else:
            STATE.state = "error"


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/status":
            body = json.dumps(STATE.snapshot()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/pdf":
            if not MAIN_PDF.exists():
                self.send_error(404, "main.pdf not found yet")
                return
            data = MAIN_PDF.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if urlparse(self.path).path == "/recompile":
            STATE.request_compile("Manual recompile")
            self.send_response(202)
            self.end_headers()
            return
        self.send_error(404, "Not found")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    threading.Thread(target=compile_loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Live PDF Preview running at {url}")
    print("Watching .tex / .bib / image files for changes. Press Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping preview server.")
        server.shutdown()


if __name__ == "__main__":
    main()
