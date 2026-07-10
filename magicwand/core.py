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
        self.original: np.ndarray | None = None  # pristine copy from open()
        self.paper: np.ndarray | None = None  # estimated background RGB
        self.mask: np.ndarray | None = None  # (H, W) bool
        self.tolerance: float = 25.0
        self.path: str | None = None
        self.version: int = 0
        self.status: str = "No image loaded. Open one to start."
        self.seeds: list[tuple[int, int]] = []
        self.last_seed_color: np.ndarray | None = None  # RGBA of last wand seed
        self.show_requested: bool = False  # GUI poll re-shows a hidden window
        self._history: list[tuple[np.ndarray, np.ndarray | None, str]] = []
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

    def _push_history(self, label: str, image_changes: bool) -> None:
        assert self.mask is not None and self.image is not None
        entry = (
            self.mask.copy(),
            self.image.copy() if image_changes else None,
            label,
        )
        self._history.append(entry)
        if len(self._history) > MAX_HISTORY:
            self._history.pop(0)

    @staticmethod
    def _mask_report(before: np.ndarray, after: np.ndarray) -> str:
        """Human/agent-readable delta of a selection change."""
        added = int((after & ~before).sum())
        removed = int((before & ~after).sum())
        changed = before ^ after
        if not changed.any():
            return "no change"
        ys, xs = np.nonzero(changed)
        parts = []
        if added:
            parts.append(f"+{added:,} px")
        if removed:
            parts.append(f"-{removed:,} px")
        parts.append(
            f"changed region ({xs.min()},{ys.min()})-({xs.max()},{ys.max()})"
        )
        return ", ".join(parts)

    def open(self, path: str) -> None:
        img = Image.open(path).convert("RGBA")
        with self.lock:
            self.image = np.asarray(img, dtype=np.uint8).copy()
            self.original = self.image.copy()
            border = np.concatenate(
                [
                    self.image[:8, :, :3].reshape(-1, 3),
                    self.image[-8:, :, :3].reshape(-1, 3),
                    self.image[:, :8, :3].reshape(-1, 3),
                    self.image[:, -8:, :3].reshape(-1, 3),
                ]
            )
            self.paper = np.median(border.astype(np.float32), axis=0)
            self.mask = np.zeros(self.image.shape[:2], dtype=bool)
            self.path = path
            self.seeds = []
            self.last_seed_color = None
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
            mask, image, label = self._history.pop()
            report = self._mask_report(self.mask, mask)
            self.mask = mask
            if image is not None:
                self.image = image
            self._last_wand = None
            self.seeds = []
            msg = f"Undone: {label} (selection {report})"
            self._bump(msg)
            return msg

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
        within: tuple[int, int, int, int] | None = None,
        max_region_px: int | None = None,
    ) -> None:
        if mode not in ("contiguous", "global"):
            raise ValueError(f"Unknown mode {mode!r} (use contiguous/global).")
        with self.lock:
            self._require_image()
            tol = self.tolerance if tolerance is None else float(tolerance)
            tol = min(max(tol, 0.0), 100.0)
            baseline = self.mask.copy()
            new = self._wand_mask(int(x), int(y), tol, mode)
            if within is not None:
                x0, y0, x1, y1 = (int(v) for v in within)
                clip = np.zeros_like(new)
                clip[max(0, y0) : y1, max(0, x0) : x1] = True
                new &= clip
            if max_region_px is not None:
                labels, n = ndimage.label(new, structure=_STRUCTURE)
                if n:
                    sizes = ndimage.sum(new, labels, range(1, n + 1))
                    keep = np.zeros(n + 1, dtype=bool)
                    keep[1:] = sizes <= int(max_region_px)
                    keep[labels[int(y), int(x)]] = True  # never drop the seed's region
                    new = keep[labels]
            self._push_history(f"wand ({x},{y}) {mode}/{op}", image_changes=False)
            self.mask = self._combine(baseline, new, op)
            self.tolerance = tol
            self.last_seed_color = self.image[int(y), int(x)].copy()
            self._last_wand = LastWand(int(x), int(y), mode, op, baseline)
            if op == "replace":
                self.seeds = [(int(x), int(y))]
            else:
                self.seeds.append((int(x), int(y)))
            self._bump(
                f"Wand ({x},{y}) tol {tol:g} {mode}/{op} -> "
                f"{self._mask_report(baseline, self.mask)}; "
                f"total {int(self.mask.sum()):,} px selected"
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
            self._push_history("clear_selection", image_changes=False)
            self.mask = np.zeros_like(self.mask)
            self.seeds = []
            self._last_wand = None
            self._bump("Selection cleared")

    def invert_selection(self) -> None:
        with self.lock:
            self._require_image()
            self._push_history("invert_selection", image_changes=False)
            self.mask = ~self.mask
            self._last_wand = None
            self._bump(f"Selection inverted -> {int(self.mask.sum()):,} px")

    def grow_selection(self, pixels: int) -> None:
        """Positive pixels grows (dilate), negative shrinks (erode)."""
        with self.lock:
            self._require_image()
            if pixels == 0:
                return
            self._push_history(f"grow_selection {pixels}", image_changes=False)
            before = self.mask.copy()
            if pixels > 0:
                self.mask = ndimage.binary_dilation(self.mask, iterations=pixels)
                verb = "grown"
            else:
                self.mask = ndimage.binary_erosion(self.mask, iterations=-pixels)
                verb = "shrunk"
            self._last_wand = None
            self._bump(
                f"Selection {verb} by {abs(pixels)} px "
                f"({self._mask_report(before, self.mask)}) -> "
                f"{int(self.mask.sum()):,} px"
            )

    def sweep_paper(
        self,
        max_px: int,
        tolerance: float | None = None,
        exclude: list[tuple[int, int, int, int]] | None = None,
        max_median_dist: float | None = None,
    ) -> str:
        """Add to the selection every UNSELECTED region that matches the paper
        color estimate and is no larger than max_px.

        This is how trapped paper pockets (bounded by artwork, unreachable by
        contiguous flood) get swept in one call. The size cap plus the
        paper-color match keep it away from large pale artwork; regions over
        the cap are reported with centroids instead of selected, so the
        caller can judge them individually.
        """
        with self.lock:
            img = self._require_image()
            if max_px <= 0:
                raise ValueError("max_px must be positive.")
            if self.paper is None:
                raise ValueError("No paper color estimate (open an image first).")
            tol = self.tolerance if tolerance is None else float(tolerance)
            tol = min(max(tol, 0.0), 100.0)
            seed = np.array([*self.paper, 255.0], dtype=np.float32)
            cand = (
                self._within_tolerance(seed, tol)
                & ~self.mask
                & (img[:, :, 3] > 0)
            )
            if exclude:
                for rect in exclude:
                    x0, y0, x1, y1 = (int(v) for v in rect)
                    cand[max(0, y0) : y1, max(0, x0) : x1] = False
            labels, n = ndimage.label(cand, structure=_STRUCTURE)
            if n == 0:
                msg = f"No unselected paper-colored regions at tolerance {tol:g}."
                self._bump(msg)
                return msg
            sizes = ndimage.sum(cand, labels, range(1, n + 1))
            # per-region median distance from the paper color, in tolerance
            # units: true paper sits near 0-1.5, pale PAINT reads higher.
            scale = 2.0 * 255.0
            dist = (
                100.0
                / scale
                * np.sqrt(
                    (
                        (img[:, :, :3].astype(np.float32) - self.paper) ** 2
                    ).sum(axis=2)
                )
            )
            medians = ndimage.labeled_comprehension(
                dist, labels, range(1, n + 1), np.median, float, 0.0
            )

            keep_ids, skip_big, skip_paint = [], [], []
            for i in range(n):
                if sizes[i] > max_px:
                    skip_big.append(i + 1)
                elif (
                    max_median_dist is not None
                    and medians[i] > max_median_dist
                ):
                    skip_paint.append(i + 1)
                else:
                    keep_ids.append(i + 1)

            def spots(ids: list[int], limit: int = 8) -> str:
                ids = sorted(ids, key=lambda i: -sizes[i - 1])[:limit]
                cents = ndimage.center_of_mass(cand, labels, ids)
                return ", ".join(
                    f"{int(sizes[i - 1]):,}px at ({int(cx)},{int(cy)}) "
                    f"median-dist {medians[i - 1]:.1f}"
                    for i, (cy, cx) in zip(ids, cents)
                )

            notes = []
            if skip_big:
                notes.append(
                    f"{len(skip_big)} region(s) over the {max_px}px cap NOT "
                    f"selected — check them: {spots(skip_big)}"
                )
            if skip_paint:
                notes.append(
                    f"{len(skip_paint)} region(s) skipped as likely PAINT "
                    f"(median-dist > {max_median_dist:g}): {spots(skip_paint)}"
                )
            note = (" | " + " | ".join(notes)) if notes else ""
            if not keep_ids:
                msg = f"Nothing swept.{note}" if note else (
                    f"No paper-colored regions <= {max_px} px."
                )
                self._bump(msg)
                return msg
            self._push_history(
                f"sweep_paper <= {max_px}px tol {tol:g}", image_changes=False
            )
            add = np.isin(labels, keep_ids)
            self.mask = self.mask | add
            self._last_wand = None
            msg = (
                f"Swept {len(keep_ids)} paper region(s), +{int(add.sum()):,} px: "
                f"{spots(keep_ids)}"
                + ("" if len(keep_ids) <= 8 else f" (+{len(keep_ids) - 8} more)")
                + note
            )
            self._bump(msg)
            return msg

    def peel_paper(
        self,
        max_rounds: int = 8,
        min_border_pct: float = 5.0,
        pool_px: int = 150,
        tolerance: float | None = None,
        max_median_dist: float = 2.0,
        exclude: list[tuple[int, int, int, int]] | None = None,
        antialias: bool = True,
    ) -> str:
        """Iteratively remove leftover paper AFTER the main delete.

        Each round finds opaque paper-colored regions and deletes the ones a
        viewer would see: regions whose border touches transparency (always
        visible) and pools >= pool_px (a large white pool reads as background
        even when fully ink-bounded). Deleting exposes new borders, so it
        repeats until nothing qualifies. Small embedded specks are left —
        they blend into surrounding artwork exactly like a human's cut.
        """
        with self.lock:
            img = self._require_image()
            if self.paper is None:
                raise ValueError("No paper color estimate (open an image first).")
            tol = self.tolerance if tolerance is None else float(tolerance)
            tol = min(max(tol, 0.0), 100.0)
            seed = np.array([*self.paper, 255.0], dtype=np.float32)
            scale = 2.0 * 255.0
            rounds = []
            total = 0
            for _ in range(max_rounds):
                alpha = img[:, :, 3]
                cand = (
                    self._within_tolerance(seed, tol)
                    & (alpha == 255)
                )
                if exclude:
                    for rect in exclude:
                        x0, y0, x1, y1 = (int(v) for v in rect)
                        cand[max(0, y0) : y1, max(0, x0) : x1] = False
                labels, n = ndimage.label(cand, structure=_STRUCTURE)
                if n == 0:
                    break
                dist = (
                    100.0
                    / scale
                    * np.sqrt(
                        (
                            (img[:, :, :3].astype(np.float32) - self.paper) ** 2
                        ).sum(axis=2)
                    )
                )
                medians = ndimage.labeled_comprehension(
                    dist, labels, range(1, n + 1), np.median, float, 0.0
                )
                sizes = ndimage.sum(cand, labels, range(1, n + 1))
                near_transparent = ndimage.binary_dilation(
                    alpha < 128, iterations=3
                )
                doomed = np.zeros_like(cand)
                picked = 0
                for i in range(1, n + 1):
                    if medians[i - 1] > max_median_dist:
                        continue
                    reg = labels == i
                    if sizes[i - 1] < pool_px:
                        ring = ndimage.binary_dilation(reg, iterations=2) & ~reg
                        ring_n = int(ring.sum())
                        if ring_n == 0:
                            continue
                        pct = 100.0 * float((ring & near_transparent).sum()) / ring_n
                        if pct < min_border_pct:
                            continue
                    doomed |= reg
                    picked += 1
                if not picked:
                    break
                n_px = int(doomed.sum())
                self._push_history(
                    f"peel_paper round {len(rounds) + 1} ({n_px:,} px)",
                    image_changes=True,
                )
                if antialias:
                    soft = ndimage.gaussian_filter(
                        doomed.astype(np.float32), sigma=0.75
                    )
                    np.clip(soft, 0.0, 1.0, out=soft)
                    new_alpha = img[:, :, 3].astype(np.float32) * (1.0 - soft)
                    img[:, :, 3] = np.clip(new_alpha, 0, 255).astype(np.uint8)
                else:
                    img[:, :, 3][doomed] = 0
                rounds.append((picked, n_px))
                total += n_px
                self._bump(
                    f"peel_paper round {len(rounds)}: removed {picked} region(s), "
                    f"{n_px:,} px"
                )
            if not rounds:
                msg = "peel_paper: nothing to remove (no visible paper regions)."
            else:
                detail = "; ".join(
                    f"round {i + 1}: {c} region(s), {p:,} px"
                    for i, (c, p) in enumerate(rounds)
                )
                msg = (
                    f"peel_paper: removed {total:,} px over {len(rounds)} "
                    f"round(s) ({detail}). Each round is separately undoable."
                )
            self._bump(msg)
            return msg

    def unselect_region(self, x: int, y: int) -> str:
        """Remove from the selection the connected selected component that
        contains (x,y) — the precise undo for one wrongly-swept region."""
        with self.lock:
            self._require_image()
            h, w = self.mask.shape
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"Point ({x},{y}) is outside the {w}x{h} image.")
            if not self.mask[int(y), int(x)]:
                return f"({x},{y}) is not selected; nothing to remove."
            labels, _ = ndimage.label(self.mask, structure=_STRUCTURE)
            region = labels == labels[int(y), int(x)]
            self._push_history(f"unselect_region ({x},{y})", image_changes=False)
            self.mask = self.mask & ~region
            self._last_wand = None
            msg = (
                f"Unselected the region at ({x},{y}): -{int(region.sum()):,} px; "
                f"total {int(self.mask.sum()):,} px selected"
            )
            self._bump(msg)
            return msg

    def probe(self, x: int, y: int) -> str:
        """Report what is at a pixel: color, selection state, and how close it
        is to the last wand seed color and the paper estimate."""
        with self.lock:
            img = self._require_image()
            h, w = img.shape[:2]
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"Point ({x},{y}) is outside the {w}x{h} image.")
            px = img[int(y), int(x)]
            parts = [
                f"({x},{y}): RGBA {tuple(int(v) for v in px)}",
                "SELECTED" if self.mask[int(y), int(x)] else "not selected",
            ]
            # distances on the same 0-100 scale the tolerance uses
            scale = 2.0 * 255.0
            if self.last_seed_color is not None:
                d = float(
                    np.sqrt(
                        (
                            (px.astype(np.float32) - self.last_seed_color.astype(np.float32))
                            ** 2
                        ).sum()
                    )
                )
                parts.append(f"distance from last seed: {100.0 * d / scale:.1f} (tolerance units)")
            if self.paper is not None:
                d = float(
                    np.sqrt(
                        ((px[:3].astype(np.float32) - self.paper) ** 2).sum()
                    )
                )
                parts.append(f"distance from paper estimate: {100.0 * d / scale:.1f}")
            return " | ".join(parts)

    # --------------------------------------------------------- destructive

    def delete_selection(self, antialias: bool = True) -> str:
        with self.lock:
            img = self._require_image()
            n = int(self.mask.sum())
            if n == 0:
                return "Selection is empty; nothing deleted."

            # Sanity signals BEFORE deleting: a background selection is normally
            # one dominant color mass. Many components or color outliers hint
            # that artwork got selected — surfaced so the caller can undo.
            _, ncomp = ndimage.label(self.mask, structure=_STRUCTURE)
            sel_rgb = img[:, :, :3][self.mask].astype(np.float32)
            typical = np.median(sel_rgb, axis=0)
            dist = np.sqrt(((sel_rgb - typical) ** 2).sum(axis=1))
            outliers = int((dist > 80.0).sum())

            self._push_history(f"delete_selection ({n:,} px)", image_changes=True)
            if antialias:
                soft = ndimage.gaussian_filter(
                    self.mask.astype(np.float32), sigma=0.75
                )
                np.clip(soft, 0.0, 1.0, out=soft)
                alpha = img[:, :, 3].astype(np.float32) * (1.0 - soft)
                img[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
            else:
                img[:, :, 3][self.mask] = 0
            # The selection has done its job; clear it so the view shows the
            # actual result instead of a stale outline over transparency.
            self.mask = np.zeros_like(self.mask)
            self.seeds = []
            self._last_wand = None

            msg = f"Deleted {n:,} px to transparency (antialias={antialias}); selection cleared."
            warnings = []
            if ncomp > 1:
                warnings.append(f"selection spanned {ncomp} disconnected regions")
            if outliers:
                warnings.append(
                    f"{outliers:,} deleted px differed strongly from the typical "
                    "selected color — possible artwork loss; run qa_check or undo"
                )
            if warnings:
                msg += " WARNING: " + "; ".join(warnings) + "."
            self._bump(msg)
            return msg

    def qa_check(self) -> str:
        """Compare the canvas against the pristine original: find leftover
        paper (still-opaque pixels that look like background) and artwork loss
        (transparent pixels that didn't look like background)."""
        with self.lock:
            img = self._require_image()
            if self.original is None or self.paper is None:
                return "No original snapshot available (image predates open?)."
            alpha = img[:, :, 3]
            orig_rgb = self.original[:, :, :3].astype(np.float32)
            dist = np.sqrt(((orig_rgb - self.paper) ** 2).sum(axis=2))

            near_transparent = ndimage.binary_dilation(alpha < 128, iterations=3)

            def regions(
                mask: np.ndarray, min_px: int = 40, classify: bool = False
            ) -> tuple[int, list[str]]:
                labels, n = ndimage.label(mask, structure=_STRUCTURE)
                out = []
                if n:
                    sizes = ndimage.sum(mask, labels, range(1, n + 1))
                    ids = [i + 1 for i, s in enumerate(sizes) if s >= min_px]
                    ids.sort(key=lambda i: -sizes[i - 1])
                    for i in ids[:8]:
                        reg = labels == i
                        ys, xs = np.nonzero(reg)
                        desc = (
                            f"{int(sizes[i - 1]):,} px at ({int(xs.mean())},{int(ys.mean())}) "
                            f"bbox ({xs.min()},{ys.min()})-({xs.max()},{ys.max()})"
                        )
                        if classify:
                            ring = ndimage.binary_dilation(reg, iterations=2) & ~reg
                            pct = (
                                100.0
                                * float((ring & near_transparent).sum())
                                / max(1, int(ring.sum()))
                            )
                            if pct >= 5.0:
                                verdict = "VISIBLE, borders transparency"
                            elif sizes[i - 1] >= 150:
                                verdict = "VISIBLE, large pool"
                            else:
                                verdict = "embedded speck, likely blends in"
                            desc += f" [{verdict}]"
                        out.append(desc)
                return int(mask.sum()), out

            leftover_n, leftover_spots = regions(
                (alpha == 255) & (dist < 12.0), classify=True
            )
            loss_n, loss_spots = regions((alpha == 0) & (dist > 60.0))
            # pale-art advisory: fully-transparent INTERIOR (2px eroded, so
            # antialiased edges don't count) whose original color was not
            # quite paper — catches deleted pale petals/highlights that the
            # hard >60 threshold is blind to.
            core = ndimage.binary_erosion((alpha == 0), iterations=2)
            pale_n, pale_spots = regions(core & (dist > 15.0) & (dist <= 60.0))

            if alpha.min() == 255:
                verdict = "Nothing deleted yet — QA is meant for after delete_selection."
            elif leftover_spots or loss_spots or pale_spots:
                verdict = "ISSUES FOUND."
            else:
                verdict = "Looks clean."
            lines = [verdict]
            lines.append(
                f"Pale artwork possibly deleted (advisory): {pale_n:,} px"
                + (" — regions: " + "; ".join(pale_spots) if pale_spots else "")
                + " | NOTE: paint that exactly matches paper color is invisible"
                " to all these checks — visually compare flower/highlight areas"
                " against the original before saving."
            )
            lines.append(
                f"Leftover paper (opaque, paper-colored): {leftover_n:,} px"
                + (
                    " — regions: " + "; ".join(leftover_spots)
                    if leftover_spots
                    else ""
                )
            )
            lines.append(
                f"Possible artwork loss (transparent, non-paper): {loss_n:,} px"
                + (" — regions: " + "; ".join(loss_spots) if loss_spots else "")
            )
            lines.append(
                f"Transparent: {100.0 * (alpha == 0).mean():.1f}% | corners alpha: "
                + ",".join(
                    str(int(alpha[yy, xx]))
                    for yy, xx in ((0, 0), (0, -1), (-1, 0), (-1, -1))
                )
            )
            return "\n".join(lines)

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
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        out_size: int = 512,
        grid: bool = True,
        highlight_match: bool = False,
    ) -> tuple[Image.Image, str]:
        """Zoomed crop (nearest-neighbor) for pixel-level edge checking.

        grid: draw tick labels in ORIGINAL image coordinates so wand clicks
        can be aimed without doing zoom arithmetic.
        highlight_match: tint UNSELECTED pixels whose color is within the
        current tolerance of the last wand seed in blue — shows exactly what
        paper remains (or what artwork a click at this tolerance would leak
        into) without changing the selection.
        """
        with self.lock:
            img = self._require_image()
            h, w = img.shape[:2]
            x0 = max(0, min(int(x), w - 1))
            y0 = max(0, min(int(y), h - 1))
            x1 = max(x0 + 1, min(x0 + int(width), w))
            y1 = max(y0 + 1, min(y0 + int(height), h))
            arr = self._render_array(overlay=True)[y0:y1, x0:x1].astype(np.float32)
            matched = 0
            if highlight_match and self.last_seed_color is not None:
                within = self._within_tolerance(self.last_seed_color, self.tolerance)
                blue = within & ~self.mask & (img[:, :, 3] > 0)
                crop = blue[y0:y1, x0:x1]
                matched = int(crop.sum())
                tint = np.array([40.0, 90.0, 255.0])
                arr[crop] = arr[crop] * 0.45 + tint * 0.55
            pil = Image.fromarray(arr.astype(np.uint8), "RGB")
            zoom = max(1, out_size // max(pil.width, pil.height))
            if zoom > 1:
                pil = pil.resize((pil.width * zoom, pil.height * zoom), Image.NEAREST)
            if grid:
                self._draw_grid(pil, x0, y0, zoom)
            desc = (
                f"Inspect region ({x0},{y0})-({x1},{y1}) of {w}x{h} image, "
                f"shown at {zoom}x zoom; grid labels are ORIGINAL image coordinates"
            )
            if highlight_match and self.last_seed_color is not None:
                desc += (
                    f" | blue tint = unselected px within tolerance "
                    f"{self.tolerance:g} of last seed ({matched:,} px in crop)"
                )
            return pil, desc

    @staticmethod
    def _draw_grid(pil: Image.Image, x0: int, y0: int, zoom: int) -> None:
        """Tick lines + labels every 'nice' step, labeled in original coords."""
        draw = ImageDraw.Draw(pil)
        target = 80  # aim for a label roughly every 80 display px
        step = max(1, round(target / zoom))
        nice = (1, 2, 5, 10, 20, 25, 50, 100, 200, 500)
        step = min(nice, key=lambda v: abs(v - step))
        img_w = pil.width // zoom
        img_h = pil.height // zoom
        for gx in range(((x0 // step) + 1) * step, x0 + img_w, step):
            dx = (gx - x0) * zoom
            draw.line([(dx, 0), (dx, pil.height)], fill=(255, 140, 0), width=1)
            draw.text((dx + 3, 2), str(gx), fill=(255, 140, 0))
        for gy in range(((y0 // step) + 1) * step, y0 + img_h, step):
            dy = (gy - y0) * zoom
            draw.line([(0, dy), (pil.width, dy)], fill=(255, 140, 0), width=1)
            draw.text((3, dy + 2), str(gy), fill=(255, 140, 0))

    def view_png(self, **kwargs) -> tuple[bytes, ViewMeta]:
        pil, meta = self.render_view(**kwargs)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue(), meta


class CanvasRegistry:
    """Named canvases, one WandModel each, so several agents (and several
    viewer windows) can work on different images at the same time.

    The GUI polls `version` to notice canvases appearing/disappearing.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.canvases: dict[str, WandModel] = {}
        self.version = 0

    def ensure(self, name: str) -> WandModel:
        """Get or create the canvas with this name (created empty)."""
        with self.lock:
            model = self.canvases.get(name)
            if model is None:
                model = WandModel()
                self.canvases[name] = model
                self.version += 1
            return model

    def resolve(self, name: str | None) -> WandModel:
        """Find a canvas. name=None is allowed only when exactly one exists."""
        with self.lock:
            if name is None:
                if len(self.canvases) == 1:
                    return next(iter(self.canvases.values()))
                if not self.canvases:
                    raise ValueError("No canvases open. Use open_image first.")
                raise ValueError(
                    "Several canvases are open "
                    f"({', '.join(sorted(self.canvases))}); "
                    "pass canvas=<name> to say which one you mean."
                )
            model = self.canvases.get(name)
            if model is None:
                names = ", ".join(sorted(self.canvases)) or "none"
                raise ValueError(
                    f"No canvas named {name!r}. Open canvases: {names}. "
                    "open_image creates one (named after the file by default)."
                )
            return model

    def close(self, name: str) -> None:
        with self.lock:
            if name not in self.canvases:
                raise ValueError(f"No canvas named {name!r} to close.")
            del self.canvases[name]
            self.version += 1

    def names(self) -> list[str]:
        with self.lock:
            return sorted(self.canvases)

    def items(self) -> list[tuple[str, WandModel]]:
        with self.lock:
            return sorted(self.canvases.items())
