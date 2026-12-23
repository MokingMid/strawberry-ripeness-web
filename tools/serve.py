"""本地测试用的静态服务器：把站点和测试资料放在同一个地址下，浏览器测试页（tools/validate.html）从这里取。

在 github_web/ 下运行：

    python -B tools/serve.py            然后浏览器打开 http://127.0.0.1:8765/

和 GitHub Pages 不同的是：这里的文件类型是手动指定的（.mjs 要按 JavaScript 返回，.wasm 要按 application/wasm 返回），
Windows 自带的类型表里没有它们。/fixtures/ 和 /reference.json 只在本机测试时用，不随站点发布。
"""

from __future__ import annotations

import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[1]
WORK = WEB_DIR / "tools" / "_work"
TYPES = {".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".json": "application/json", ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8"}


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **TYPES}

    def translate_path(self, path: str) -> str:
        rel = path.split("?", 1)[0].split("#", 1)[0].lstrip("/")
        if rel == "reference.json":
            return str(WORK / "reference.json")
        if rel == "reference_2023.json":
            return str(WORK / "reference_2023.json")
        if rel.startswith("fixtures/"):
            return str(WORK / "fixtures" / rel[len("fixtures/") :])
        if rel.startswith("raw/"):
            return str(WORK / "raw" / rel[len("raw/") :])
        return str(WEB_DIR / rel)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:
        if str(args[1] if len(args) > 1 else "") not in {"200", "304"}:
            super().log_message(fmt, *args)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(WEB_DIR)))
    print(f"http://127.0.0.1:{port}/   （站点 {WEB_DIR}）", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
