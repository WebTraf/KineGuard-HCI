# Vercel entry point: exposes the Flask app as `app`.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Vercel's filesystem is read-only except /tmp
os.environ.setdefault("KINEGUARD_DB", "/tmp/users.db")
sys.path.insert(0, os.path.join(ROOT, "website"))

from server import app  # noqa: E402,F401
