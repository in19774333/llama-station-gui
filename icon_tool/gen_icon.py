# -*- coding: utf-8 -*-
"""
llama-station 应用图标生成器
- 主图形：圆角方形靛紫渐变底 + 白色羊驼（llama）头剪影
- 输出：assets/app_icon_256.png（窗口/任务栏用）、assets/app_icon_master.png（1024 主图）
"""
import math
from PIL import Image, ImageDraw, ImageFilter

S = 4          # 超采样倍数（绘制在 4x 画布再缩小，保证边缘平滑）
BASE = 1024    # 设计基准坐标
N = BASE * S   # 实际画布

# 主题色（与代码 load_icon 的 [100,85,220] 一致，做渐变）
C_TOP = (118, 100, 232)
C_BOT = (74, 58, 182)
C_WHITE = (255, 255, 255)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def gradient_color(y, y0=0.0, y1=float(BASE)):
    t = max(0.0, min(1.0, (y - y0) / (y1 - y0)))
    return lerp(C_TOP, C_BOT, t)


def rot_ellipse_pts(cx, cy, rx, ry, angle_deg, steps=160):
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    pts = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append(((cx + x * ca - y * sa) * S, (cy + x * sa + y * ca) * S))
    return pts


def draw_rot_ellipse(draw, cx, cy, rx, ry, angle_deg, fill):
    draw.polygon(rot_ellipse_pts(cx, cy, rx, ry, angle_deg), fill=fill)


def build():
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # 1) 圆角方形底：逐行渐变（用垂直渐变，再叠加轻微斜向高光）
    radius = 190 * S
    # 先画一个不透明的圆角矩形，再填充渐变像素
    mask = Image.new("L", (N, N), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, N - 1, N - 1], radius=radius, fill=255)

    grad = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(0, N, 2):
        col = gradient_color(y / S)
        gd.line([(0, y), (N, y)], fill=col + (255,), width=2)
    # 斜向柔和高光（左上 → 右下，透明度低）
    hl = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hl)
    hd.polygon([(0, 0), (N, 0), (0, N)], fill=(255, 255, 255, 34))
    hl = hl.filter(ImageFilter.GaussianBlur(60 * S))
    grad = Image.alpha_composite(grad, hl)
    grad.putalpha(mask)
    img = Image.alpha_composite(img, grad)

    # 2) 白色羊驼头剪影（侧脸朝左）
    white = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    wd = ImageDraw.Draw(white)
    # 2.1 颈部（上窄下宽的梯形，底部融进底边）
    neck = [(520, BASE), (556, 560), (700, 560), (708, BASE)]
    wd.polygon([(x * S, y * S) for x, y in neck], fill=C_WHITE + (255,))
    # 2.2 头部（大椭圆）
    d_ell(wd, 600, 442, 188, 158)
    # 2.3 口鼻部（向左伸出）
    d_ell(wd, 432, 486, 122, 84)
    # 2.4 下颌（填补头与口鼻之间）
    d_ell(wd, 474, 536, 96, 62)
    # 2.5 头顶绒毛（耳间蓬松，右缘收在头部弧线内，避免轮廓凸起）
    d_ell(wd, 575, 300, 110, 58)
    # 2.6 后耳（右侧，稍后倾）
    draw_rot_ellipse(wd, 692, 228, 44, 120, -10, C_WHITE + (255,))
    # 2.7 前耳（左侧，更前倾，略大，遮住后耳根部）
    draw_rot_ellipse(wd, 498, 228, 56, 138, 14, C_WHITE + (255,))
    img = Image.alpha_composite(img, white)

    # 3) 眼睛与鼻孔（用底色深一档，形成镂空细节）
    detail = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    dd = ImageDraw.Draw(detail)
    eye_col = lerp(C_TOP, C_BOT, 0.72)
    dd.ellipse([(584 - 15) * S, (408 - 15) * S, (584 + 15) * S, (408 + 15) * S], fill=eye_col + (255,))
    dd.ellipse([(412 - 10) * S, (474 - 10) * S, (412 + 10) * S, (474 + 10) * S], fill=eye_col + (255,))
    img = Image.alpha_composite(img, detail)

    return img


def d_ell(draw, cx, cy, rx, ry):
    draw.ellipse([(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S], fill=C_WHITE + (255,))


def main():
    img = build()
    master = img.resize((BASE, BASE), Image.LANCZOS)
    # 轻微锐化补偿缩小损失
    master = master.filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=2))
    master.save("assets/app_icon_master.png")
    small = master.resize((256, 256), Image.LANCZOS)
    small.save("assets/app_icon_256.png")
    print("OK: assets/app_icon_master.png (1024), assets/app_icon_256.png (256)")


if __name__ == "__main__":
    main()
