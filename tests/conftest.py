"""Tests run against a fresh temp DB per session — never touches
app.db and never calls an LLM."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_tmp = tempfile.mkdtemp()
os.environ["DB_PATH"] = os.path.join(_tmp, "test.db")

import config          # noqa: E402
config.DB_PATH = os.environ["DB_PATH"]
# Secure cookies won't round-trip over httpx's http test
# transport — tests run as plain http regardless of .env
config.SECURE_COOKIES = False

import store           # noqa: E402
store.init()
