"""MCP server exposing the magic wand over stdio.

Every state-changing tool returns a fresh rendered view of the canvas
(selection tinted red with a yellow outline, seed points marked with
crosshairs) so the model can SEE the result of each step before deciding
the next one — same eyeball-then-act loop a human uses in Paint.NET.

Multiple named canvases can be open at once (one live viewer window each),
so parallel agents can each work on their own image. Every tool takes a
`canvas` argument; it may be omitted only while a single canvas is open.
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp import Image as McpImage

from .core import CanvasRegistry

VIEW = 1024


def build_server(registry: CanvasRegistry) -> FastMCP:
    mcp = FastMCP(
        "magic-wand",
        instructions=(
            "Magic wand background remover. Typical loop: open_image -> wand at "
            "a background point -> read the +/- px delta and look at the view -> "
            "adjust tolerance / add seeds until ONLY the background is selected -> "
            "sweep_paper to grab small trapped paper pockets -> inspect edges "
            "up close (highlight_match=true lights up remaining paper in blue; "
            "probe tells paper from pale paint before you click) -> "
            "delete_selection -> peel_paper to auto-remove every leftover a "
            "viewer would see -> qa_check and FIX anything it reports -> "
            "visually compare flower/pale areas against the original file -> "
            "save_png. "
            "All coordinates are original-image pixels (x=column, y=row); inspect "
            "draws a grid labeled in those coordinates. "
            "Each open image is a named canvas with its own live viewer window "
            "the user can watch (and edit — mouse wheel zooms, right-drag pans). "
            "Pass canvas=<name> on every call; it may be omitted only while a "
            "single canvas is open. Parallel agents must each open_image their "
            "own file and always pass their canvas name."
        ),
    )

    def _view(canvas: str | None, extra: str = ""):
        model = registry.resolve(canvas)
        png, meta = model.view_png(max_w=VIEW, max_h=VIEW)
        text = (extra + " | " if extra else "") + meta.describe()
        return [McpImage(data=png, format="png"), text]

    @mcp.tool()
    def open_image(path: str, canvas: str | None = None) -> list:
        """Load an image file (png/jpg/webp/...) onto a canvas and open its viewer window. canvas defaults to the file's stem (e.g. 'rose' for rose.png); pass that name on every later call."""
        name = canvas or Path(path).stem
        model = registry.ensure(name)
        model.open(path)
        return _view(name, f"Opened {path} on canvas {name!r}")

    @mcp.tool()
    def list_canvases() -> str:
        """List the open canvases by name, with their image path and selection size."""
        items = registry.items()
        if not items:
            return "No canvases open."
        lines = []
        for name, model in items:
            with model.lock:
                if model.image is None:
                    lines.append(f"{name}: empty")
                else:
                    h, w = model.image.shape[:2]
                    n = int(model.mask.sum())
                    lines.append(
                        f"{name}: {model.path} ({w}x{h}), "
                        f"{n:,} px selected, tolerance {model.tolerance:g}"
                    )
        return "\n".join(lines)

    @mcp.tool()
    def close_canvas(canvas: str) -> str:
        """Close a canvas and its viewer window. Unsaved work is discarded."""
        registry.close(canvas)
        return f"Closed canvas {canvas!r}."

    @mcp.tool()
    def view(canvas: str | None = None) -> list:
        """Current canvas view: image over a checkerboard (checkerboard = transparent), selection tinted red with yellow outline, seed crosshairs."""
        return _view(canvas)

    @mcp.tool()
    def inspect(
        x: int,
        y: int,
        width: int,
        height: int,
        highlight_match: bool = False,
        canvas: str | None = None,
    ) -> list:
        """Zoomed, pixel-accurate crop of the canvas for checking selection edges. x,y is the top-left corner of the region, in original image pixels. Orange grid lines are labeled in ORIGINAL image coordinates — use them to aim wand clicks, no zoom arithmetic needed. highlight_match=true tints unselected pixels within the current tolerance of the last seed BLUE: leftover paper pockets light up, and so does any artwork a click would leak into."""
        model = registry.resolve(canvas)
        pil, desc = model.render_inspect(
            x, y, width, height, highlight_match=highlight_match
        )
        import io

        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return [McpImage(data=buf.getvalue(), format="png"), desc]

    @mcp.tool()
    def probe(x: int, y: int, canvas: str | None = None) -> str:
        """Report what is at pixel (x,y) BEFORE clicking it: RGBA color, whether it is selected, and its color distance (in tolerance units) from the last wand seed and from the paper estimate. Cheap way to tell paper-white from paint-white."""
        return registry.resolve(canvas).probe(int(x), int(y))

    @mcp.tool()
    def wand(
        x: int,
        y: int,
        tolerance: float | None = None,
        mode: str = "contiguous",
        op: str = "replace",
        within: list[int] | None = None,
        max_region_px: int | None = None,
        canvas: str | None = None,
    ) -> list:
        """Magic wand select at pixel (x,y). tolerance 0-100 (omit to reuse current slider value). mode: 'contiguous' (flood fill from the point) or 'global' (every matching pixel anywhere). op: 'replace' the selection, 'add' to it, or 'subtract' from it. within=[x0,y0,x1,y1] clips the result to that rect — makes global mode safe to aim at one cluttered area. max_region_px=N drops matched regions larger than N px (global mode; the seed's own region is always kept). The result text reports +/- px and the changed region's bounding box — check it to see whether the click landed or leaked."""
        model = registry.resolve(canvas)
        model.wand(
            x,
            y,
            tolerance=tolerance,
            mode=mode,
            op=op,
            within=tuple(within) if within else None,
            max_region_px=max_region_px,
        )
        return _view(canvas, model.status)

    @mcp.tool()
    def sweep_paper(
        max_px: int,
        tolerance: float | None = None,
        exclude: list[list[int]] | None = None,
        max_median_dist: float | None = None,
        canvas: str | None = None,
    ) -> list:
        """Sweep trapped paper pockets in one call: adds every UNSELECTED region matching the paper color (estimated from the image border) up to max_px in size. Two guards keep it away from pale PAINT that mimics paper: exclude=[[x0,y0,x1,y1],...] rects are never touched (draw them over flower heads / highlight areas — paint identical to paper can ONLY be protected spatially), and max_median_dist (recommended ~2.0) skips any region whose median color distance from paper exceeds it (true paper reads 0-1.5, pale paint reads higher; skipped regions are reported with their medians so you can judge). Regions over the size cap are reported with size + centroid instead of selected. Prefer a low tolerance (2-3): paper is very uniform."""
        model = registry.resolve(canvas)
        msg = model.sweep_paper(
            int(max_px),
            tolerance=tolerance,
            exclude=[tuple(r) for r in exclude] if exclude else None,
            max_median_dist=max_median_dist,
        )
        return _view(canvas, msg)

    @mcp.tool()
    def peel_paper(
        max_rounds: int = 8,
        min_border_pct: float = 5.0,
        pool_px: int = 150,
        tolerance: float | None = None,
        max_median_dist: float = 2.0,
        exclude: list[list[int]] | None = None,
        canvas: str | None = None,
    ) -> list:
        """Run AFTER delete_selection: iteratively deletes the leftover paper a viewer would actually see — regions bordering transparency (always visible) and paper pools >= pool_px (a big white pool reads as background even when ink-bounded) — repeating as removals expose new borders, until stable. Small embedded specks are kept, matching a human's cut. Same paint-safety guards as sweep_paper (max_median_dist, exclude rects for pale flower masses). Each round is separately undoable. Follow with qa_check + a visual compare against the original."""
        model = registry.resolve(canvas)
        msg = model.peel_paper(
            max_rounds=int(max_rounds),
            min_border_pct=float(min_border_pct),
            pool_px=int(pool_px),
            tolerance=tolerance,
            max_median_dist=float(max_median_dist),
            exclude=[tuple(r) for r in exclude] if exclude else None,
        )
        return _view(canvas, msg)

    @mcp.tool()
    def unselect_region(x: int, y: int, canvas: str | None = None) -> list:
        """Remove from the selection the connected selected component containing (x,y) — the precise fix when a sweep or click grabbed a region it shouldn't have (no color logic, pure topology)."""
        model = registry.resolve(canvas)
        msg = model.unselect_region(int(x), int(y))
        return _view(canvas, msg)

    @mcp.tool()
    def set_tolerance(tolerance: float, canvas: str | None = None) -> list:
        """Set the tolerance slider. If there was a previous wand click, it is re-run live at the new tolerance (exactly like dragging the slider). This includes add/subtract clicks: the last click is re-applied with its original op against the selection as it was before that click, so you can dial in one add without redoing it."""
        model = registry.resolve(canvas)
        reran = model.rewand(tolerance)
        return _view(
            canvas,
            model.status if reran else "Tolerance set (no wand to re-run)",
        )

    @mcp.tool()
    def grow_selection(pixels: int, canvas: str | None = None) -> list:
        """Grow the selection by N pixels (dilate); negative N shrinks it. Useful to swallow leftover fringe before deleting."""
        model = registry.resolve(canvas)
        model.grow_selection(pixels)
        return _view(canvas, model.status)

    @mcp.tool()
    def invert_selection(canvas: str | None = None) -> list:
        """Invert the selection (e.g. wand the subject, invert, then delete the background)."""
        model = registry.resolve(canvas)
        model.invert_selection()
        return _view(canvas)

    @mcp.tool()
    def clear_selection(canvas: str | None = None) -> list:
        """Deselect everything."""
        model = registry.resolve(canvas)
        model.clear_selection()
        return _view(canvas)

    @mcp.tool()
    def delete_selection(antialias: bool = True, canvas: str | None = None) -> list:
        """Delete the selected pixels to transparency. antialias softens the cut edge by ~1px like Paint.NET's antialiased selection. Undoable."""
        model = registry.resolve(canvas)
        msg = model.delete_selection(antialias=antialias)
        return _view(canvas, msg)

    @mcp.tool()
    def undo(canvas: str | None = None) -> list:
        """Undo the last operation (selection changes and deletes alike)."""
        model = registry.resolve(canvas)
        msg = model.undo()
        return _view(canvas, msg)

    @mcp.tool()
    def qa_check(canvas: str | None = None) -> str:
        """Audit the canvas against the pristine original: reports leftover paper (still-opaque background-colored regions, with centroids to aim at) and possible artwork loss (transparent regions that were NOT background-colored). Run this after deleting and fix what it finds BEFORE saving — do not trust your eyes alone."""
        return registry.resolve(canvas).qa_check()

    @mcp.tool()
    def save_png(path: str, trim: bool = False, canvas: str | None = None) -> str:
        """Save the canvas as a PNG with transparency. trim=True crops to the opaque bounding box. The result includes a QA audit — if it reports issues, fix them and save again."""
        model = registry.resolve(canvas)
        saved = model.save(path, trim=trim)
        return saved + "\nQA: " + model.qa_check().replace("\n", " | ")

    @mcp.tool()
    def show_window(canvas: str | None = None) -> str:
        """Re-show live viewer window(s) the user closed. With no canvas given, re-shows all of them."""
        if canvas is None:
            for _, model in registry.items():
                model.show_requested = True
            return "All windows re-shown."
        registry.resolve(canvas).show_requested = True
        return f"Window for canvas {canvas!r} re-shown."

    return mcp
