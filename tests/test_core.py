"""Headless sanity tests for the wand algorithm and delete/undo/save."""

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from magicwand.core import WandModel

HERE = os.path.dirname(__file__)
INPUT = os.path.join(HERE, "test_input.png")


def main():
    m = WandModel()
    m.open(INPUT)
    h, w = m.image.shape[:2]
    assert (w, h) == (800, 600)

    # wand the top-left background corner; low tolerance shouldn't reach the blob
    m.wand(10, 10, tolerance=6, mode="contiguous")
    sel1 = int(m.mask.sum())
    assert sel1 > 0
    assert not m.mask[290, 430], "low tolerance must not select the red blob"

    # slider drag: higher tolerance should select more
    m.rewand(14)
    sel2 = int(m.mask.sum())
    assert sel2 > sel1, f"raising tolerance should grow selection ({sel1} -> {sel2})"
    assert not m.mask[290, 430], "blob still must not be selected"

    # global mode from same seed should select at least as much as contiguous
    m.wand(10, 10, tolerance=14, mode="global")
    sel3 = int(m.mask.sum())
    assert sel3 >= sel2

    # add op grows, subtract shrinks
    m.wand(790, 590, tolerance=10, mode="contiguous", op="add")
    sel4 = int(m.mask.sum())
    assert sel4 >= sel3
    m.wand(790, 590, tolerance=10, mode="contiguous", op="subtract")
    assert int(m.mask.sum()) < sel4

    # delete + undo round trip
    m.wand(10, 10, tolerance=20, mode="global")
    before = m.image.copy()
    n_hist = len(m._history)
    m.delete_selection(antialias=False)
    assert m.image[10, 10, 3] == 0, "deleted background pixel should be transparent"
    assert m.image[290, 430, 3] == 255, "blob must stay opaque"
    m.undo()
    assert np.array_equal(m.image, before), "undo must restore pixels"
    assert len(m._history) == n_hist

    # save with trim
    m.wand(10, 10, tolerance=20, mode="global")
    m.delete_selection(antialias=True)
    out = os.path.join(HERE, "out_core.png")
    m.save(out, trim=False)
    reread = np.asarray(Image.open(out).convert("RGBA"))
    assert reread[5, 5, 3] < 10, "saved corner should be (near) transparent"
    assert reread[290, 430, 3] == 255

    print("all core tests passed")


if __name__ == "__main__":
    main()
