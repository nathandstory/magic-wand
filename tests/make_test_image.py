"""Generate a test image: red blob subject on a subtly-gradiented background.

The gradient background is the interesting case — it defeats naive
"select exact color" approaches and needs a sensible tolerance, which is
exactly what the wand + slider workflow is for.
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 800, 600

# background: light blue-gray with a gentle diagonal gradient (~18 units)
yy, xx = np.indices((H, W)).astype(np.float32)
g = (xx / W + yy / H) / 2.0
bg = np.zeros((H, W, 3), np.float32)
bg[:, :, 0] = 208 + 18 * g
bg[:, :, 1] = 216 + 14 * g
bg[:, :, 2] = 228 + 10 * g

img = Image.fromarray(bg.astype(np.uint8), "RGB").convert("RGBA")

# subject: red blob with dark outline, drawn antialiased via supersampling
big = Image.new("RGBA", (W * 4, H * 4), (0, 0, 0, 0))
d = ImageDraw.Draw(big)
d.ellipse([300 * 4, 150 * 4, 560 * 4, 430 * 4], fill=(196, 40, 44, 255),
          outline=(60, 12, 14, 255), width=24)
d.ellipse([250 * 4, 300 * 4, 420 * 4, 470 * 4], fill=(196, 40, 44, 255),
          outline=(60, 12, 14, 255), width=24)
d.ellipse([360 * 4, 200 * 4, 440 * 4, 280 * 4], fill=(255, 190, 190, 255))
subject = big.resize((W, H), Image.LANCZOS)

# soft drop shadow — the classic thing that trips up naive removers
shadow = Image.new("L", (W, H), 0)
sd = ImageDraw.Draw(shadow)
sd.ellipse([280, 380, 580, 480], fill=90)
shadow = shadow.filter(ImageFilter.GaussianBlur(18))
img = Image.composite(Image.new("RGBA", (W, H), (70, 70, 90, 255)), img,
                      shadow.point(lambda v: v))
img.alpha_composite(subject)

out = os.path.join(os.path.dirname(__file__), "test_input.png")
img.convert("RGBA").save(out)
print("wrote", out)
