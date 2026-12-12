# -*- coding: utf-8 -*-
"""把主图合成为多尺寸 app_icon.ico（16/24/32/48/64/128/256）。"""
from PIL import Image

SRC = "assets/app_icon_master.png"
DST = "assets/app_icon.ico"
SIZES = [16, 24, 32, 48, 64, 128, 256]

img = Image.open(SRC).convert("RGBA")
img.save(DST, format="ICO", sizes=[(s, s) for s in SIZES])
print("OK:", DST)

# 校验 ICO 内含的尺寸
from PIL import IcoImagePlugin
with open(DST, "rb") as f:
    ico = IcoImagePlugin.IcoFile(f)
    print("entries:", sorted(ico.sizes()))
