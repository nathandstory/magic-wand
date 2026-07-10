"""Tkinter windows: one live viewer per canvas, tolerance slider, manual wand.

The GUI never owns state — it renders WandModels and forwards user input to
them. Claude's MCP calls mutate the same models, so everything Claude does
shows up here within one poll tick (~80ms), and manual edits are visible to
Claude's next view() call.

A hidden root window watches the CanvasRegistry and opens/closes one
WandWindow per canvas, tiled across the screen so several agents can be
watched working at the same time.

Manual controls (per window):
  click            wand select (replace)
  ctrl+click       add to selection
  alt+click        subtract from selection
  slider drag      re-run last wand at new tolerance, live
  Delete           delete selection to transparency
  Ctrl+Z           undo
  Ctrl+S           save as...
  Ctrl+O           open image
"""

from __future__ import annotations

import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from .core import CanvasRegistry, WandModel

POLL_MS = 80
TILE_COLS = 3
TILE_ROWS = 2


class WandWindow:
    """One viewer window bound to one canvas (WandModel)."""

    def __init__(
        self,
        master: tk.Tk,
        name: str,
        model: WandModel,
        mcp_mode: bool,
        slot: int,
        on_last_closed,
    ):
        self.name = name
        self.model = model
        self.mcp_mode = mcp_mode
        self.on_last_closed = on_last_closed
        self._seen_version = -1
        self._photo = None
        self._scale = 1.0
        self._offset = (0, 0)
        self._slider_guard = False
        self.destroyed = False

        self.top = tk.Toplevel(master)
        self.top.title(
            f"Magic Wand — {name}" + (" [MCP]" if mcp_mode else "")
        )
        self.top.geometry(self._slot_geometry(master, slot))
        self.top.protocol("WM_DELETE_WINDOW", self._on_close)

        # zoom state: user_zoom is a factor on top of fit-to-window scale;
        # center is the image point (original px) shown at the canvas center.
        self.user_zoom = 1.0
        self.center: tuple[float, float] | None = None
        self._pan_anchor = None

        self.canvas = tk.Canvas(self.top, bg="#2a2a2e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Configure>", lambda e: self._invalidate())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-3>", self._pan_start)
        self.canvas.bind("<B3-Motion>", self._pan_move)
        self.canvas.bind("<Double-Button-1>", self._zoom_fit)

        bar = ttk.Frame(self.top, padding=(8, 6))
        bar.pack(fill=tk.X)

        ttk.Button(bar, text="Open", command=self._open).pack(side=tk.LEFT)
        ttk.Button(bar, text="Undo", command=self._do(self.model.undo)).pack(
            side=tk.LEFT, padx=(6, 0)
        )
        ttk.Button(
            bar, text="Clear sel", command=self._do(self.model.clear_selection)
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(
            bar, text="Invert sel", command=self._do(self.model.invert_selection)
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(
            bar, text="Delete sel", command=self._do(self.model.delete_selection)
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(bar, text="Save as…", command=self._save).pack(
            side=tk.LEFT, padx=(6, 0)
        )

        self.mode_var = tk.StringVar(value="contiguous")
        ttk.Combobox(
            bar,
            textvariable=self.mode_var,
            values=("contiguous", "global"),
            width=10,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(14, 0))

        ttk.Label(bar, text="Tolerance").pack(side=tk.LEFT, padx=(14, 4))
        self.tol_var = tk.DoubleVar(value=self.model.tolerance)
        self.tol_scale = ttk.Scale(
            bar,
            from_=0.0,
            to=100.0,
            variable=self.tol_var,
            command=self._on_slider,
            length=200,
        )
        self.tol_scale.pack(side=tk.LEFT)
        self.tol_label = ttk.Label(bar, text=f"{self.model.tolerance:g}", width=5)
        self.tol_label.pack(side=tk.LEFT, padx=(4, 0))

        self.status = ttk.Label(
            self.top,
            text="click=select  ctrl+click=add  alt+click=subtract  "
            "wheel=zoom  right-drag=pan  dbl-click=fit  Del=delete  Ctrl+Z=undo",
            padding=(8, 2),
        )
        self.status.pack(fill=tk.X)

        self.top.bind("<Delete>", lambda e: self._do(self.model.delete_selection)())
        self.top.bind("<Control-z>", lambda e: self._do(self.model.undo)())
        self.top.bind("<Control-s>", lambda e: self._save())
        self.top.bind("<Control-o>", lambda e: self._open())

    @staticmethod
    def _slot_geometry(master: tk.Tk, slot: int) -> str:
        """Tile windows into a TILE_COLS x TILE_ROWS grid so several agents
        can be watched at once; extra windows cascade over the grid."""
        sw = master.winfo_screenwidth()
        sh = master.winfo_screenheight()
        w = sw // TILE_COLS
        h = (sh - 60) // TILE_ROWS  # leave room for the taskbar
        i = slot % (TILE_COLS * TILE_ROWS)
        cascade = 30 * (slot // (TILE_COLS * TILE_ROWS))
        x = (i % TILE_COLS) * w + cascade
        y = (i // TILE_COLS) * h + cascade
        return f"{w - 16}x{h - 16}+{x}+{y}"

    # ------------------------------------------------------------- helpers

    def _do(self, fn):
        def run(*_):
            try:
                fn()
            except Exception as exc:  # surfaced in status bar, not a crash
                self.model.status = f"Error: {exc}"
                self.model.version += 1

        return run

    def _invalidate(self):
        self._seen_version = -1

    def _open(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.webp;*.gif;*.tif;*.tiff"),
                ("All files", "*.*"),
            ]
        )
        if path:
            self._do(lambda: self.model.open(path))()

    def _save(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")]
        )
        if path:
            self._do(lambda: self.model.save(path))()

    # -------------------------------------------------------------- events

    def _to_image(self, cx: float, cy: float) -> tuple[float, float]:
        """Canvas display point -> original image coordinates."""
        return (
            (cx - self._offset[0]) / self._scale,
            (cy - self._offset[1]) / self._scale,
        )

    def _on_click(self, event):
        if self.model.image is None:
            return
        ix, iy = self._to_image(event.x, event.y)
        h, w = self.model.image.shape[:2]
        if not (0 <= ix < w and 0 <= iy < h):
            return
        op = "replace"
        if event.state & 0x0004:  # Ctrl
            op = "add"
        elif event.state & 0x20000:  # Alt on Windows
            op = "subtract"
        self._do(
            lambda: self.model.wand(
                int(ix),
                int(iy),
                tolerance=self.tol_var.get(),
                mode=self.mode_var.get(),
                op=op,
            )
        )()

    def _on_wheel(self, event):
        if self.model.image is None:
            return
        # zoom around the cursor: keep the image point under it fixed
        ix, iy = self._to_image(event.x, event.y)
        factor = 1.25 if event.delta > 0 else 0.8
        new_zoom = min(max(self.user_zoom * factor, 1.0), 32.0)
        if new_zoom == self.user_zoom:
            return
        self.user_zoom = new_zoom
        if self.user_zoom <= 1.001:
            self.center = None  # back to fit
        else:
            cw = max(self.canvas.winfo_width(), 50)
            ch = max(self.canvas.winfo_height(), 50)
            scale = self._fit_scale(cw, ch) * self.user_zoom
            # place (ix,iy) back under the cursor
            self.center = (
                ix + (cw / 2 - event.x) / scale,
                iy + (ch / 2 - event.y) / scale,
            )
        self._invalidate()

    def _pan_start(self, event):
        self._pan_anchor = (event.x, event.y, self.center)

    def _pan_move(self, event):
        if self._pan_anchor is None or self.center is None:
            return
        ax, ay, (cx0, cy0) = self._pan_anchor
        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        scale = self._fit_scale(cw, ch) * self.user_zoom
        self.center = (cx0 - (event.x - ax) / scale, cy0 - (event.y - ay) / scale)
        self._invalidate()

    def _zoom_fit(self, _event=None):
        self.user_zoom = 1.0
        self.center = None
        self._invalidate()

    def _fit_scale(self, cw: int, ch: int) -> float:
        h, w = self.model.image.shape[:2]
        return min(cw / w, ch / h, 1.0)

    def _on_slider(self, _value):
        if self._slider_guard:
            return
        tol = self.tol_var.get()
        self.tol_label.config(text=f"{tol:.1f}")
        self._do(lambda: self.model.rewand(tol))()

    # --------------------------------------------------------------- poll

    def poll(self):
        """Called by the manager every tick; must run on the Tk main thread."""
        if self.model.show_requested:
            self.model.show_requested = False
            self.top.deiconify()
        with self.model.lock:
            version = self.model.version
            status = self.model.status
            tol = self.model.tolerance
        if version != self._seen_version:
            self._seen_version = version
            self.status.config(text=status)
            if abs(self.tol_var.get() - tol) > 0.05:
                self._slider_guard = True
                self.tol_var.set(tol)
                self.tol_label.config(text=f"{tol:.1f}")
                self._slider_guard = False
            self._repaint()

    def _repaint(self):
        if self.model.image is None:
            self.canvas.delete("all")
            return
        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        h, w = self.model.image.shape[:2]

        if self.center is None or self.user_zoom <= 1.001:
            pil, meta = self.model.render_view(max_w=cw, max_h=ch)
            self._scale = meta.scale
            self._offset = ((cw - pil.width) // 2, (ch - pil.height) // 2)
        else:
            # zoomed: crop the visible region from a 1:1 render and blow it up
            scale = self._fit_scale(cw, ch) * self.user_zoom
            cx = min(max(self.center[0], 0.0), float(w))
            cy = min(max(self.center[1], 0.0), float(h))
            self.center = (cx, cy)
            x0 = int(round(cx - cw / scale / 2))
            y0 = int(round(cy - ch / scale / 2))
            x1 = x0 + max(1, int(round(cw / scale)))
            y1 = y0 + max(1, int(round(ch / scale)))
            full, _ = self.model.render_view(max_w=w, max_h=h)
            pil = full.crop((x0, y0, x1, y1))
            resample = Image.NEAREST if scale >= 1.0 else Image.LANCZOS
            self._scale = cw / pil.width
            self._offset = (round(-x0 * self._scale), round(-y0 * self._scale))
            pil = pil.resize((cw, ch), resample)
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(
            self._offset[0] if (self.center is None or self.user_zoom <= 1.001) else 0,
            self._offset[1] if (self.center is None or self.user_zoom <= 1.001) else 0,
            image=self._photo,
            anchor=tk.NW,
        )

    # ---------------------------------------------------------------- close

    def _on_close(self):
        if self.mcp_mode:
            # Keep the canvas alive; just hide the window (show_window re-shows).
            self.top.withdraw()
            print(
                f"magic-wand: window {self.name!r} hidden, canvas still open",
                file=sys.stderr,
            )
        else:
            self.destroy()
            self.on_last_closed(self)

    def destroy(self):
        if not self.destroyed:
            self.destroyed = True
            self.top.destroy()


class WandApp:
    """Hidden root that mirrors the CanvasRegistry into WandWindows."""

    def __init__(
        self, registry: CanvasRegistry, mcp_mode: bool, shutdown: threading.Event
    ):
        self.registry = registry
        self.mcp_mode = mcp_mode
        self.shutdown = shutdown
        self.windows: dict[str, WandWindow] = {}
        self._slots = 0

        self.root = tk.Tk()
        self.root.withdraw()
        self.root.after(POLL_MS, self._poll)

    def _poll(self):
        if self.shutdown.is_set():
            self.root.destroy()
            return

        # New canvases -> new windows; closed canvases -> destroyed windows.
        current = dict(self.registry.items())
        for name, model in current.items():
            if name not in self.windows:
                self.windows[name] = WandWindow(
                    self.root,
                    name,
                    model,
                    self.mcp_mode,
                    slot=self._slots,
                    on_last_closed=self._window_closed,
                )
                self._slots += 1
        for name in list(self.windows):
            if name not in current:
                self.windows.pop(name).destroy()

        for win in self.windows.values():
            win.poll()

        self.root.after(POLL_MS, self._poll)

    def _window_closed(self, win: WandWindow):
        # Non-MCP mode: closing a window closes its canvas; last one exits.
        self.windows.pop(win.name, None)
        try:
            self.registry.close(win.name)
        except ValueError:
            pass
        if not self.windows:
            self.shutdown.set()

    def run(self):
        self.root.mainloop()
