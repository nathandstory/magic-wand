# Magic Wand

Paint.NET-style magic wand background remover with a **live viewer window** and an
**MCP interface**, so Claude can do wand-select background removal with vision at
every step — and you can watch it happen (or grab the mouse and do it yourself).

No Paint.NET required. The wand is a tolerance-based flood fill, same idea as
Paint.NET's: click a point, everything within the color tolerance gets selected
(contiguous or global), drag the slider and the selection re-flows live.

## Why

Fully-automatic AI background removers (rembg / U2Net etc.) fail where a human
with the wand doesn't. The accuracy of manual wand removal comes from the
*judgment loop* — look at the selection, adjust tolerance, add/subtract seeds,
verify, then delete. This tool gives Claude that same loop: every MCP tool call
returns a rendered view of the canvas (selection tinted red, yellow outline,
seed crosshairs), so nothing gets deleted blind.

## Requirements

- Python 3.12+ with: `numpy`, `scipy`, `pillow`, `mcp` (tkinter ships with Python)

## Run standalone (just the app)

```
python main.py [optional-image.png]
```

Click = select, Ctrl+click = add, Alt+click = subtract, slider = live tolerance,
`Del` = delete to transparency, `Ctrl+Z` = undo, `Ctrl+S` = save PNG.

## Register as an MCP server for Claude Code

```
claude mcp add magic-wand -s user -- python C:\Users\nateh\Desktop\projects\current\magic-wand\main.py
```

When a Claude session starts the server, the viewer window opens automatically.
Closing the window just hides it (the `show_window` tool brings it back);
the app exits when the Claude session disconnects.

## MCP tools

| Tool | What it does |
|---|---|
| `open_image(path)` | load an image, returns view |
| `view()` | current canvas + selection overlay |
| `inspect(x, y, w, h)` | pixel-level zoom of a region (edge checking) |
| `wand(x, y, tolerance?, mode, op)` | wand select; mode `contiguous`/`global`, op `replace`/`add`/`subtract` |
| `set_tolerance(t)` | move the slider; re-runs the last wand live |
| `grow_selection(n)` | dilate (+n) / erode (−n) the selection |
| `invert_selection()` / `clear_selection()` | selection utilities |
| `delete_selection(antialias=True)` | selected pixels → transparent, soft edge |
| `undo()` | undo anything, including deletes |
| `save_png(path, trim=False)` | save RGBA PNG; `trim` crops to content |
| `show_window()` | re-show a hidden viewer window |

All coordinates are original-image pixels (x = column, y = row); views report
their scale factor when downscaled.

## Tests

```
python tests\make_test_image.py   # generates tests\test_input.png
python tests\test_core.py         # headless algorithm tests
python tests\drive_mcp.py --outdir out --steps steps.json   # real MCP stdio E2E
```
