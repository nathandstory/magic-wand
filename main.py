"""Magic Wand — background remover with a live window and an MCP interface.

Run modes (auto-detected):
  - Spawned by an MCP client (stdin is a pipe): MCP server runs on a
    background thread, the live viewer window opens on the main thread.
    When the client disconnects, the app exits.
  - Run from a console/double-click (stdin is a TTY): plain GUI app, no MCP.

Usage: python main.py [image.png] [--no-gui]
"""

from __future__ import annotations

import sys
import threading

from magicwand.core import WandModel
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

    model = WandModel()
    if args:
        model.open(args[0])

    mcp_mode = stdin_is_pipe() and not force_gui
    shutdown = threading.Event()

    if not mcp_mode:
        from magicwand.gui import WandApp

        WandApp(model, mcp_mode=False, shutdown=shutdown).run()
        return

    server = build_server(model)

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

        WandApp(model, mcp_mode=True, shutdown=shutdown).run()
    except Exception as exc:
        print(
            f"magic-wand: GUI unavailable ({exc}); running headless", file=sys.stderr
        )
        shutdown.wait()


if __name__ == "__main__":
    main()
