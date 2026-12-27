"""Kept for commands that name this file. The settings are in server/gunicorn_conf.py:

    gunicorn -c python:server.gunicorn_conf server.app:app
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from server.gunicorn_conf import *  # noqa: E402, F403
except ValueError as problem:
    sys.exit(f"Error: {problem}")
