"""零依赖静态服务器：托管 web/ 目录（含 data/*.json）。"""
import http.server
import os
import sys
import functools

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
WEB_DIR = os.path.dirname(os.path.abspath(__file__))

Handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=WEB_DIR)
with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as httpd:
    print(f"仓库 WiFi 仿真可视化: http://127.0.0.1:{PORT}/  (Ctrl-C 退出)")
    httpd.serve_forever()
