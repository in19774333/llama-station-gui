# -*- coding: utf-8 -*-
"""启动 llama-station，PrintWindow 截取主窗口 PNG，验证侧边栏品牌图标。"""
import ctypes
import ctypes.wintypes as wt
import subprocess
import time

EXE = r"D:\WorkBuddy\2026-12-08-16-16-15\llama-station.exe"
OUT = r"D:\WorkBuddy\2026-12-08-16-16-15\llama-station-gui\icon_tool\window_shot.png"

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


def main():
    proc = subprocess.Popen([EXE, "--page", "dashboard"])
    time.sleep(4.5)
    pid = proc.pid

    hwnds = []
    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, lparam):
        wpid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid and user32.IsWindowVisible(hwnd):
            hwnds.append(hwnd)
        return True
    user32.EnumWindows(cb, 0)
    if not hwnds:
        print("no window"); proc.kill(); return
    hwnd = hwnds[0]

    class RECT(ctypes.Structure):
        _fields_ = [("l", wt.LONG), ("t", wt.LONG), ("r", wt.LONG), ("b", wt.LONG)]
    r = RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    w, h = r.r - r.l, r.b - r.t
    print("window size:", w, h)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]
    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]

    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0

    hdc = user32.GetDC(0)
    bits = ctypes.c_void_p()
    dib = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), 0, 0)
    mem = gdi32.CreateCompatibleDC(hdc)
    old = gdi32.SelectObject(mem, dib)
    # PrintWindow 渲染整个窗口（含子窗口）
    user32.PrintWindow(hwnd, mem, 2)  # PW_RENDERFULLCONTENT
    gdi32.GdiFlush()

    raw = ctypes.string_at(bits, w * h * 4)
    rgba = bytearray(w * h * 4)
    for i in range(w * h):
        rgba[i * 4] = raw[i * 4 + 2]
        rgba[i * 4 + 1] = raw[i * 4 + 1]
        rgba[i * 4 + 2] = raw[i * 4]
        rgba[i * 4 + 3] = 255
    from PIL import Image
    img = Image.frombytes("RGBA", (w, h), bytes(rgba))
    # 只保留左侧侧边栏（宽 220px）放大，便于看清品牌图标
    left = img.crop((0, 0, 230, h))
    left.save(OUT)
    img.save(OUT.replace("window_shot.png", "window_full.png"))
    print("saved:", OUT, "| full:", OUT.replace("window_shot.png", "window_full.png"))

    gdi32.SelectObject(mem, old)
    gdi32.DeleteDC(mem)
    gdi32.DeleteObject(dib)
    user32.ReleaseDC(0, hdc)
    user32.PostMessageW(hwnd, 0x0010, 0, 0)
    time.sleep(1.2)
    if proc.poll() is None:
        proc.kill()


if __name__ == "__main__":
    main()
