"""MCP server exposing the magic wand over stdio.

Every state-changing tool returns a fresh rendered view of the canvas
(selection tinted red with a yellow outline, seed points marked with
crosshairs) so the model can SEE the result of each step before deciding
the next one — same eyeball-then-act loop a human uses in Paint.NET.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp import Image as McpImage

from .core import WandModel

VIEW = 1024


def build_server(model: WandModel) -> FastMCP:
    mcp = FastMCP(
        "magic-wand",
        instructions=(
            "Magic wand background remover. Typical loop: open_image -> view -> "
            "wand at a background point -> look at the returned view -> adjust "
            "tolerance / add seeds until ONLY the background is selected "
            "(inspect edges up close) -> delete_selection -> save_png. "
            "All coordinates are original-image pixels (x=column, y=row). "
            "A live window shows the user everything you do."
        ),
    )

    def _view(extra: str = ""):
        png, meta = model.view_png(max_w=VIEW, max_h=VIEW)
        text = (extra + " | " if extra else "") + meta.describe()
        return [McpImage(data=png, format="png"), text]

    @mcp.tool()
    def open_image(path: str) -> list:
        """Load an image file (png/jpg/webp/...) onto the canvas. Returns a view of it."""
        model.open(path)
        return _view(f"Opened {path}")

    @mcp.tool()
    def view() -> list:
        """Current canvas view: image over a checkerboard (checkerboard = transparent), selection tinted red with yellow outline, seed crosshairs."""
        return _view()

    @mcp.tool()
    def inspect(x: int, y: int, width: int, height: int) -> list:
        """Zoomed, pixel-accurate crop of the canvas for checking selection edges. x,y is the top-left corner of the region, in original image pixels."""
        pil, desc = model.render_inspect(x, y, width, height)
        import io

        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return [McpImage(data=buf.getvalue(), format="png"), desc]

    @mcp.tool()
    def wand(
        x: int,
        y: int,
        tolerance: float | None = None,
        mode: str = "contiguous",
        op: str = "replace",
    ) -> list:
        """Magic wand select at pixel (x,y). tolerance 0-100 (omit to reuse current slider value). mode: 'contiguous' (flood fill from the point) or 'global' (every matching pixel anywhere). op: 'replace' the selection, 'add' to it, or 'subtract' from it. Returns the view — LOOK at it before deleting."""
        model.wand(x, y, tolerance=tolerance, mode=mode, op=op)
        return _view()

    @mcp.tool()
    def set_tolerance(tolerance: float) -> list:
        """Set the tolerance slider. If there was a previous wand click, it is re-run live at the new tolerance (exactly like dragging the slider)."""
        reran = model.rewand(tolerance)
        return _view("Re-ran last wand" if reran else "Tolerance set (no wand to re-run)")

    @mcp.tool()
    def grow_selection(pixels: int) -> list:
        """Grow the selection by N pixels (dilate); negative N shrinks it. Useful to swallow leftover fringe before deleting."""
        model.grow_selection(pixels)
        return _view()

    @mcp.tool()
    def invert_selection() -> list:
        """Invert the selection (e.g. wand the subject, invert, then delete the background)."""
        model.invert_selection()
        return _view()

    @mcp.tool()
    def clear_selection() -> list:
        """Deselect everything."""
        model.clear_selection()
        return _view()

    @mcp.tool()
    def delete_selection(antialias: bool = True) -> list:
        """Delete the selected pixels to transparency. antialias softens the cut edge by ~1px like Paint.NET's antialiased selection. Undoable."""
        msg = model.delete_selection(antialias=antialias)
        return _view(msg)

    @mcp.tool()
    def undo() -> list:
        """Undo the last operation (selection changes and deletes alike)."""
        msg = model.undo()
        return _view(msg)

    @mcp.tool()
    def save_png(path: str, trim: bool = False) -> str:
        """Save the canvas as a PNG with transparency. trim=True crops to the opaque bounding box."""
        return model.save(path, trim=trim)

    @mcp.tool()
    def show_window() -> str:
        """Re-show the live viewer window if the user closed it."""
        model.show_requested = True
        return "Window re-show requested."

    return mcp
