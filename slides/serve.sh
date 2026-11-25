#!/usr/bin/env bash
# 起一个本地静态服务，配合 live-reload.js 实现「改文件 → 浏览器自动刷新」
set -euo pipefail
PORT="${1:-8000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "serving $ROOT"
echo "  deck:  http://localhost:${PORT}/slides/deepseek-operator-interview/"
echo "  （Ctrl-C 停止；改 index.html / style.css 后浏览器会自动刷新并停在原页）"
exec python3 -m http.server "$PORT"
