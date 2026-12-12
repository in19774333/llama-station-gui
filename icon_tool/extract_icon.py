# -*- coding: utf-8 -*-
"""从 exe 提取关联图标（Win32 DrawIconEx 绘制到 DIB），保存 PNG 供视觉验证。"""
import ctypes
import ctypes.wintypes as wt

EXE = r"D:\WorkBuddy\2026-12-08-16-16-15\llama-station.exe"
OUT = r"D:\WorkBuddy\2026-12-08-16-16-15\llama-station-gui\icon_tool\extracted_icon.png"

shell32 = ctypes.windll.shell32
user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

SIZE = 256


def extract():
    shell32.ExtractIconExW.argtypes = [wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(wt.HICON),
                                       ctypes.POINTER(wt.HICON), ctypes.c_uint]
    user32.GetIconInfo.argtypes = [wt.HICON, ctypes.c_void_p]
    user32.GetIconInfo.restype = wt.BOOL
    user32.DestroyIcon.argtypes = [wt.HICON]
    gdi32.DeleteObject.argtypes = [wt.HANDLE]

    large = wt.HICON()
    small = wt.HICON()
    n = shell32.ExtractIconExW(EXE, 0, ctypes.byref(large), ctypes.byref(small), 1)
    if n == 0 or not large.value:
        raise SystemExit("ExtractIconExW returned 0 icons")
    print("large icon handle:", hex(large.value or 0))

    # 用 GetIconInfo 拿图标实际尺寸
    class ICONINFO(ctypes.Structure):
        _fields_ = [("fIcon", wt.BOOL), ("xHotspot", wt.DWORD), ("yHotspot", wt.DWORD),
                    ("hbmMask", wt.HANDLE), ("hbmColor", wt.HANDLE)]

    info = ICONINFO()
    user32.GetIconInfo(large, ctypes.byref(info))
    print("has color bitmap:", bool(info.hbmColor))

    # 目标 DIB（32bpp, top-down）
    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD)]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]

    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = SIZE
    bmi.bmiHeader.biHeight = -SIZE
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0  # BI_RGB

    hdc = user32.GetDC(0)
    bits = ctypes.c_void_p()
    dib = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), 0, 0)
    if not dib:
        raise SystemExit("CreateDIBSection failed")

    mem = gdi32.CreateCompatibleDC(hdc)
    old = gdi32.SelectObject(mem, dib)
    # 透明底
    gdi32.PatBlt(mem, 0, 0, SIZE, SIZE, 0x00AC0029)  # BLACKNESS? 用 0 填充
    user32.DrawIconEx(mem, 0, 0, large, SIZE, SIZE, 0, 0, 0x0003)  # DI_NORMAL
    gdi32.GdiFlush()

    raw = ctypes.string_at(bits, SIZE * SIZE * 4)  # BGRA, top-down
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
    user32.DestroyIcon(large)
    if info.hbmColor:
        gdi32.DeleteObject(info.hbmColor)
    if info.hbmMask:
        gdi32.DeleteObject(info.hbmMask)


if __name__ == "__main__":
    extract()
