# -*- coding: utf-8 -*-
"""启动 llama-station，运行时提取主窗口图标（WM_GETICON），保存 PNG 验证窗口/任务栏图标。"""
import ctypes
import ctypes.wintypes as wt
import subprocess
import time

EXE = r"D:\WorkBuddy\2026-12-08-16-16-15\llama-station.exe"
OUT = r"D:\WorkBuddy\2026-12-08-16-16-15\llama-station-gui\icon_tool\window_icon.png"

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

WM_GETICON = 0x007F
ICON_BIG = 1
GCL_HICON = -14


def main():
    proc = subprocess.Popen([EXE, "--page", "dashboard"])
    time.sleep(4.0)  # 等窗口创建

    pid = proc.pid

    # 找到该进程的主窗口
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
        print("NO window found for pid", pid)
        proc.kill()
        return
    hwnd = hwnds[0]
    title = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, title, 256)
    print("window:", hwnd, "| title:", title.value)

    # WM_GETICON(ICON_BIG)，失败退回类图标
    hic = user32.SendMessageW(hwnd, WM_GETICON, ICON_BIG, 0)
    if not hic:
        hic = user32.GetClassLongPtrW(hwnd, GCL_HICON)
    print("hicon:", hex(hic or 0))
    if not hic:
        print("NO icon handle")
        proc.kill()
        return

    SIZE = 256
    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]
    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]

    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = SIZE
    bmi.bmiHeader.biHeight = -SIZE
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0

    hdc = user32.GetDC(0)
    bits = ctypes.c_void_p()
    dib = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), 0, 0)
    mem = gdi32.CreateCompatibleDC(hdc)
    old = gdi32.SelectObject(mem, dib)
    gdi32.PatBlt(mem, 0, 0, SIZE, SIZE, 0)  # 透明黑
    user32.DrawIconEx(mem, 0, 0, hic, SIZE, SIZE, 0, 0, 0x0003)
    gdi32.GdiFlush()

    raw = ctypes.string_at(bits, SIZE * SIZE * 4)
    rgba = bytearray(SIZE * SIZE * 4)
    for i in range(SIZE * SIZE):
        rgba[i * 4] = raw[i * 4 + 2]
        rgba[i * 4 + 1] = raw[i * 4 + 1]
        rgba[i * 4 + 2] = raw[i * 4]
        rgba[i * 4 + 3] = raw[i * 4 + 3]
    from PIL import Image
    Image.frombytes("RGBA", (SIZE, SIZE), bytes(rgba)).save(OUT)
    print("saved:", OUT)

    gdi32.SelectObject(mem, old)
    gdi32.DeleteDC(mem)
    gdi32.DeleteObject(dib)
    user32.ReleaseDC(0, hdc)

    # 干净退出
    user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
    time.sleep(1.5)
    if proc.poll() is None:
        proc.kill()


if __name__ == "__main__":
    main()
