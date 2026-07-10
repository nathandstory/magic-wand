"""Core model: image + selection mask + magic wand algorithm.

Thread-safe: the tkinter GUI and the MCP server thread both talk to one
WandModel instance. All public methods take the lock; the GUI polls
`version` to know when to repaint.

Coordinates everywhere are ORIGINAL image pixels, x = column, y = row.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

MAX_HISTORY = 25

# 4-connectivity, same as a classic flood fill
_STRUCTURE = ndimage.generate_binary_structure(2, 1)


@dataclass
class LastWand:
    """Remembers the last wand click so the tolerance slider can re-run it live."""

    x: int
    y: int
    mode: str
    op: str
    baseline: np.ndarray  # selection mask as it was BEFORE this wand was applied


@dataclass
class ViewMeta:
    width: int = 0
    height: int = 0
    scale: float = 1.0
    selected_px: int = 0
    selected_pct: float = 0.0
    tolerance: float = 25.0

    def describe(self) -> str:
        if self.width == 0:
            return "No image loaded."
        parts = [
            f"Image {self.width}x{self.height}",
            f"selection: {self.selected_px:,} px ({self.selected_pct:.1f}%)",
            f"tolerance: {self.tolerance:g}",
        ]
        if self.scale < 0.999:
            parts.append(
                f"view scaled to {self.scale:.3f}x — give coordinates in ORIGINAL "
                f"image pixels (0..{self.width - 1}, 0..{self.height - 1})"
            )
        else:
            parts.append("view is 1:1 with image pixels")
        return " | ".join(parts)


class WandModel:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.image: np.ndarray | None = None  # (H, W, 4) uint8
        self.mask: np.ndarray | None = None  # (H, W) bool
        self.tolerance: float = 25.0
        self.path: str | None = None
        self.version: int = 0
        self.status: str = "No image loaded. Open one to start."
        self.seeds: list[tuple[int, int]] = []
        self.show_requested: bool = False  # GUI poll re-shows a hidden window
        self._history: list[tuple[np.ndarray, np.ndarray | None]] = []
        self._last_wand: LastWand | None = None

    # ------------------------------------------------------------- basics

    def _bump(self, status: str | None = None) -> None:
        self.version += 1
        if status is not None:
            self.status = status

    def _require_image(self) -> np.ndarray:
        if self.image is None:
            raise ValueError("No image is loaded. Use open_image first.")
        return self.image

    def _push_history(self, image_changes: bool) -> None:
        assert self.mask is not None and self.image is not None
        entry = (self.mask.copy(), self.image.copy() if image_changes else None)
        self._history.append(entry)
        if len(self._history) > MAX_HISTORY:
            self._history.pop(0)

    def open(self, path: str) -> None:
        img = Image.open(path).convert("RGBA")
        with self.lock:
            self.image = np.asarray(img, dtype=np.uint8).copy()
            self.mask = np.zeros(self.image.shape[:2], dtype=bool)
            self.path = path
            self.seeds = []
            self._history = []
            self._last_wand = None
            self._bump(f"Opened {path} ({img.width}x{img.height})")

    def save(self, path: str, trim: bool = False) -> str:
        with self.lock:
            img = self._require_image()
            out = img
            note = ""
            if trim:
                opaque = img[:, :, 3] > 0
                if not opaque.any():
                    raise ValueError("Image is fully transparent; nothing to trim to.")
                ys, xs = np.nonzero(opaque)
                out = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                note = f", trimmed to {out.shape[1]}x{out.shape[0]}"
            Image.fromarray(out, "RGBA").save(path)
            self._bump(f"Saved {path}{note}")
            return f"Saved {path}{note}"

    def undo(self) -> str:
        with self.lock:
            self._require_image()
            if not self._history:
                return "Nothing to undo."
            mask, image = self._history.pop()
            self.mask = mask
            if image is not None:
                self.image = image
            self._last_wand = None
            self.seeds = []
            self._bump("Undo")
            return "Undone."

    # --------------------------------------------------------------- wand

    def _within_tolerance(self, seed_rgba: np.ndarray, tolerance: float) -> np.ndarray:
        img = self.image.astype(np.float32)
        diff = img - seed_rgba.astype(np.float32)
        dist_sq = (diff * diff).sum(axis=2)
        # tolerance 0..100 maps to 0..max possible RGBA distance (sqrt(4)*255)
        thr = (tolerance / 100.0) * (2.0 * 255.0)
        return dist_sq <= thr * thr

    def _wand_mask(self, x: int, y: int, tolerance: float, mode: str) -> np.ndarray:
        img = self._require_image()
        h, w = img.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"Point ({x},{y}) is outside the {w}x{h} image.")
        within = self._within_tolerance(img[y, x], tolerance)
        if mode == "global":
            return within
        labels, _ = ndimage.label(within, structure=_STRUCTURE)
        return labels == labels[y, x]

    @staticmethod
    def _combine(baseline: np.ndarray, new: np.ndarray, op: str) -> np.ndarray:
        if op == "replace":
            return new
        if op == "add":
            return baseline | new
        if op == "subtract":
            return baseline & ~new
        raise ValueError(f"Unknown op {op!r} (use replace/add/subtract).")

    def wand(
        self,
        x: int,
        y: int,
        tolerance: float | None = None,
        mode: str = "contiguous",
        op: str = "replace",
    ) -> None:
        if mode not in ("contiguous", "global"):
            raise ValueError(f"Unknown mode {mode!r} (use contiguous/global).")
        with self.lock:
            self._require_image()
            tol = self.tolerance if tolerance is None else float(tolerance)
            tol = min(max(tol, 0.0), 100.0)
            baseline = self.mask.copy()
            new = self._wand_mask(int(x), int(y), tol, mode)
            self._push_history(image_changes=False)
            self.mask = self._combine(baseline, new, op)
            self.tolerance = tol
            self._last_wand = LastWand(int(x), int(y), mode, op, baseline)
            if op == "replace":
                self.seeds = [(int(x), int(y))]
            else:
                self.seeds.append((int(x), int(y)))
            self._bump(
                f"Wand ({x},{y}) tol {tol:g} {mode}/{op} -> "
                f"{int(self.mask.sum()):,} px selected"
            )

    def rewand(self, tolerance: float) -> bool:
        """Re-run the last wand click at a new tolerance (slider drag).

        Replaces the mask without adding a history entry. Returns False if
        there is no last wand to re-run.
        """
        with self.lock:
            if self.image is None or self._last_wand is None:
                self.tolerance = min(max(float(tolerance), 0.0), 100.0)
                self._bump()
                return False
            lw = self._last_wand
            tol = min(max(float(tolerance), 0.0), 100.0)
            new = self._wand_mask(lw.x, lw.y, tol, lw.mode)
            self.mask = self._combine(lw.baseline, new, lw.op)
            self.tolerance = tol
            self._bump(
                f"Wand ({lw.x},{lw.y}) tol {tol:g} {lw.mode}/{lw.op} -> "
                f"{int(self.mask.sum()):,} px selected"
            )
            return True

    # ---------------------------------------------------- selection edits

    def clear_selection(self) -> None:
        with self.lock:
            self._require_image()
            self._push_history(image_changes=False)
            self.mask = np.zeros_like(self.mask)
            self.seeds = []
            self._last_wand = None
            self._bump("Selection cleared")

    def invert_selection(self) -> None:
        with self.lock:
            self._require_image()
            self._push_history(image_changes=False)
            self.mask = ~self.mask
            self._last_wand = None
            self._bump(f"Selection inverted -> {int(self.mask.sum()):,} px")

    def grow_selection(self, pixels: int) -> None:
        """Positive pixels grows (dilate), negative shrinks (erode)."""
        with self.lock:
            self._require_image()
            if pixels == 0:
                return
            self._push_history(image_changes=False)
            if pixels > 0:
                self.mask = ndimage.binary_dilation(self.mask, iterations=pixels)
                verb = "grown"
            else:
                self.mask = ndimage.binary_erosion(self.mask, iterations=-pixels)
                verb = "shrunk"
            self._last_wand = None
            self._bump(
                f"Selection {verb} by {abs(pixels)} px -> {int(self.mask.sum()):,} px"
            )

    # --------------------------------------------------------- destructive

    def delete_selection(self, antialias: bool = True) -> str:
        with self.lock:
            img = self._require_image()
            n = int(self.mask.sum())
            if n == 0:
                return "Selection is empty; nothing deleted."
            self._push_history(image_changes=True)
            if antialias:
                soft = ndimage.gaussian_filter(
                    self.mask.astype(np.float32), sigma=0.75
                )
                np.clip(soft, 0.0, 1.0, out=soft)
                alpha = img[:, :, 3].astype(np.float32) * (1.0 - soft)
                img[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
            else:
                img[:, :, 3][self.mask] = 0
            self._last_wand = None
            self._bump(f"Deleted {n:,} px to transparency")
            return f"Deleted {n:,} px to transparency (antialias={antialias})."

    # ------------------------------------------------------------ rendering

    def _checkerboard(self, h: int, w: int) -> np.ndarray:
        yy, xx = np.indices((h, w))
        cells = ((yy // 16) + (xx // 16)) % 2
        board = np.where(cells[..., None] == 0, 255, 204).astype(np.uint8)
        return np.repeat(board, 3, axis=2) if board.shape[2] == 1 else board

    def _render_array(self, overlay: bool = True) -> np.ndarray:
        """Composite RGBA image over a checkerboard, plus selection overlay."""
        img = self._require_image()
        h, w = img.shape[:2]
        bg = self._checkerboard(h, w).astype(np.float32)
        rgb = img[:, :, :3].astype(np.float32)
        a = (img[:, :, 3:4].astype(np.float32)) / 255.0
        out = rgb * a + bg * (1.0 - a)
        if overlay and self.mask is not None and self.mask.any():
            tint = np.array([255.0, 40.0, 40.0])
            m = self.mask
            out[m] = out[m] * 0.55 + tint * 0.45
            edge = m ^ ndimage.binary_erosion(m, structure=_STRUCTURE)
            edge = ndimage.binary_dilation(edge, structure=_STRUCTURE)
            out[edge] = np.array([255.0, 230.0, 0.0])
        return out.astype(np.uint8)

    def _draw_seeds(self, pil: Image.Image, scale: float) -> None:
        draw = ImageDraw.Draw(pil)
        r = 7
        for sx, sy in self.seeds[-8:]:
            cx, cy = sx * scale, sy * scale
            draw.line([(cx - r, cy), (cx + r, cy)], fill=(0, 0, 0), width=3)
            draw.line([(cx, cy - r), (cx, cy + r)], fill=(0, 0, 0), width=3)
            draw.line([(cx - r, cy), (cx + r, cy)], fill=(0, 255, 255), width=1)
            draw.line([(cx, cy - r), (cx, cy + r)], fill=(0, 255, 255), width=1)

    def render_view(
        self,
        max_w: int = 1024,
        max_h: int = 1024,
        overlay: bool = True,
        seeds: bool = True,
    ) -> tuple[Image.Image, ViewMeta]:
        with self.lock:
            img = self._require_image()
            h, w = img.shape[:2]
            pil = Image.fromarray(self._render_array(overlay=overlay), "RGB")
            scale = min(max_w / w, max_h / h, 1.0)
            if scale < 1.0:
                pil = pil.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    Image.LANCZOS,
                )
            if seeds and self.seeds:
                self._draw_seeds(pil, scale)
            n = int(self.mask.sum())
            meta = ViewMeta(
                width=w,
                height=h,
                scale=scale,
                selected_px=n,
                selected_pct=100.0 * n / (w * h),
                tolerance=self.tolerance,
            )
            return pil, meta

    def render_inspect(
        self, x: int, y: int, width: int, height: int, out_size: int = 512
    ) -> tuple[Image.Image, str]:
        """Zoomed crop (nearest-neighbor) for pixel-level edge checking."""
        with self.lock:
            img = self._require_image()
            h, w = img.shape[:2]
            x0 = max(0, min(int(x), w - 1))
            y0 = max(0, min(int(y), h - 1))
            x1 = max(x0 + 1, min(x0 + int(width), w))
            y1 = max(y0 + 1, min(y0 + int(height), h))
            arr = self._render_array(overlay=True)[y0:y1, x0:x1]
            pil = Image.fromarray(arr, "RGB")
            zoom = max(1, out_size // max(pil.width, pil.height))
            if zoom > 1:
                pil = pil.resize((pil.width * zoom, pil.height * zoom), Image.NEAREST)
            desc = (
                f"Inspect region ({x0},{y0})-({x1},{y1}) of {w}x{h} image, "
                f"shown at {zoom}x zoom"
            )
            return pil, desc

    def view_png(self, **kwargs) -> tuple[bytes, ViewMeta]:
        pil, meta = self.render_view(**kwargs)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue(), meta
