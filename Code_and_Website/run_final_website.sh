#!/usr/bin/env bash
cd "$(dirname "$0")"
fuser -k 5050/tcp >/dev/null 2>&1 || true
(sleep 1.5 && xdg-open "http://127.0.0.1:5050" >/dev/null 2>&1) &
echo "Launching KineGuard HCI Final Website on http://127.0.0.1:5050 ..."
python3 website/server.py
