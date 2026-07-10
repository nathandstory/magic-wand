"""Tkinter window: live view of the canvas, tolerance slider, manual wand.

The GUI never owns state — it renders WandModel and forwards user input to
it. Claude's MCP calls mutate the same model, so everything Claude does
shows up here within one poll tick (~80ms), and manual edits are visible to
Claude's next view() call.

Manual controls:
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

from PIL import ImageTk

from .core import WandModel

POLL_MS = 80


class WandApp:
    def __init__(self, model: WandModel, mcp_mode: bool, shutdown: threading.Event):
        self.model = model
        self.mcp_mode = mcp_mode
        self.shutdown = shutdown
        self._seen_version = -1
        self._photo = None
        self._scale = 1.0
        self._offset = (0, 0)
        self._slider_guard = False

        self.root = tk.Tk()
        self.root.title("Magic Wand" + (" — MCP connected" if mcp_mode else ""))
        self.root.geometry("1100x800")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.canvas = tk.Canvas(self.root, bg="#2a2a2e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Configure>", lambda e: self._invalidate())

        bar = ttk.Frame(self.root, padding=(8, 6))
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
            length=260,
        )
        self.tol_scale.pack(side=tk.LEFT)
        self.tol_label = ttk.Label(bar, text=f"{self.model.tolerance:g}", width=5)
        self.tol_label.pack(side=tk.LEFT, padx=(4, 0))

        self.status = ttk.Label(
            self.root,
            text="click=select  ctrl+click=add  alt+click=subtract  "
            "Del=delete  Ctrl+Z=undo",
            padding=(8, 2),
        )
        self.status.pack(fill=tk.X)

        self.root.bind("<Delete>", lambda e: self._do(self.model.delete_selection)())
        self.root.bind("<Control-z>", lambda e: self._do(self.model.undo)())
        self.root.bind("<Control-s>", lambda e: self._save())
        self.root.bind("<Control-o>", lambda e: self._open())

        self.root.after(POLL_MS, self._poll)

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

    def _on_click(self, event):
        if self.model.image is None:
            return
        ix = (event.x - self._offset[0]) / self._scale
        iy = (event.y - self._offset[1]) / self._scale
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

    def _on_slider(self, _value):
        if self._slider_guard:
            return
        tol = self.tol_var.get()
        self.tol_label.config(text=f"{tol:.1f}")
        self._do(lambda: self.model.rewand(tol))()

    # --------------------------------------------------------------- poll

    def _poll(self):
        if self.shutdown.is_set():
            self.root.destroy()
            return
        if self.model.show_requested:
            self.model.show_requested = False
            self.root.deiconify()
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
        self.root.after(POLL_MS, self._poll)

    def _repaint(self):
        if self.model.image is None:
            self.canvas.delete("all")
            return
        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        pil, meta = self.model.render_view(max_w=cw, max_h=ch)
        self._scale = meta.scale
        self._offset = ((cw - pil.width) // 2, (ch - pil.height) // 2)
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(
            self._offset[0], self._offset[1], image=self._photo, anchor=tk.NW
        )

    # ---------------------------------------------------------------- run

    def _on_close(self):
        if self.mcp_mode:
            # Keep the MCP server alive; just hide the window.
            self.root.withdraw()
            print(
                "magic-wand: window hidden, server still running", file=sys.stderr
            )
        else:
            self.shutdown.set()
            self.root.destroy()

    def run(self):
        self.root.mainloop()
