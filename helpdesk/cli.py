"""`helpdesk serve` — run the API; `helpdesk ask "..."` — one-shot."""
from __future__ import annotations

import sys


def main():
    args = sys.argv[1:]
    if not args or args[0] == "serve":
        import uvicorn
        from . import config
        uvicorn.run("helpdesk.api.app:app", host="0.0.0.0", port=config.PORT)
    elif args[0] == "ask" and len(args) > 1:
        from .agent import answer
        from .agent import get_store
        r = answer(" ".join(args[1:]), get_store("default"))
        print(r["answer"])
        print(f"\n[lang={r['lang']} model={r['model']} "
              f"escalated={r['escalated']} sources={r['sources']}]")
    else:
        print("usage: helpdesk serve | helpdesk ask <question>")
        sys.exit(2)
