"""Magic Wand — background remover with live windows and an MCP interface.

Run modes (auto-detected):
  - Spawned by an MCP client (stdin is a pipe): MCP server runs on a
    background thread, live viewer windows open on the main thread —
    one window per open canvas, so parallel agents can each be watched.
    When the client disconnects, the app exits.
  - Run from a console/double-click (stdin is a TTY): plain GUI app, no MCP.

Usage: python main.py [image.png ...] [--no-gui]
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from magicwand.core import CanvasRegistry
from magicwand.server import build_server


def stdin_is_pipe() -> bool:
    try:
        return not sys.stdin.isatty()
    except Exception:
        return True


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_gui = "--no-gui" in sys.argv
    force_gui = "--gui" in sys.argv  # plain app even when stdin isn't a TTY

    registry = CanvasRegistry()
    for path in args:
        registry.ensure(Path(path).stem).open(path)

    mcp_mode = stdin_is_pipe() and not force_gui
    shutdown = threading.Event()

    if not mcp_mode:
        from magicwand.gui import WandApp

        if not args:
            registry.ensure("canvas")  # empty window to Open into
        WandApp(registry, mcp_mode=False, shutdown=shutdown).run()
        return

    server = build_server(registry)

    def run_server() -> None:
        try:
            server.run()  # blocks until the MCP client disconnects
        except Exception as exc:
            print(f"magic-wand: server error: {exc}", file=sys.stderr)
        finally:
            shutdown.set()

    if no_gui:
        run_server()
        return

    t = threading.Thread(target=run_server, name="mcp-server", daemon=True)
    t.start()

    try:
        from magicwand.gui import WandApp

        WandApp(registry, mcp_mode=True, shutdown=shutdown).run()
    except Exception as exc:
        print(
            f"magic-wand: GUI unavailable ({exc}); running headless", file=sys.stderr
        )
        shutdown.wait()


if __name__ == "__main__":
    main()
