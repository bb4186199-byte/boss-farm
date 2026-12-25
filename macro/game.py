"""The Roblox window: finding it, capturing it, sending mouse/keyboard input, hotkeys."""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

import mss
import numpy as np
import pyautogui
import win32api
import win32con
import win32gui
import win32process
import win32ui

pyautogui.PAUSE = 0
user32 = ctypes.windll.user32

# Named keys -> virtual key code. Letters and digits use their ASCII code.
VK = {"left": 0x25, "right": 0x27, "space": 0x20, "esc": 0x1B, "enter": 0x0D,
      **{f"f{i}": 0x6F + i for i in range(1, 13)}}
_EXTENDED = {"left", "right"}


def vk_code(key: str) -> int:
    key = key.lower()
    if key in VK:
        return VK[key]
    if len(key) == 1 and key.isalnum():
        return ord(key.upper())
    raise ValueError(f"Unsupported key: {key!r}")


class WindowMissing(RuntimeError):
    """Roblox isn't running, or is minimised."""


def find_window(process_name: str) -> int | None:
    found = []

    def visit(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd):
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            try:
                handle = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                exe = win32process.GetModuleFileNameEx(handle, 0)
                win32api.CloseHandle(handle)
            except win32api.error:
                return True
            if exe.lower().endswith("\\" + process_name.lower()):
                found.append(hwnd)
        return True

    win32gui.EnumWindows(visit, None)
    return found[0] if found else None


class RobloxGame:
    """Everything the engine needs from the outside world. Tests swap in a simulator."""

    def __init__(self, process_name: str):
        self.process_name = process_name
        self.hwnd: int | None = None
        self._down: set[str] = set()
        self._lock = threading.Lock()
        self._local = threading.local()      # mss objects can't cross threads
        self._blocked = False

    # ---- time ----
    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)

    # ---- window ----
    def rect(self) -> tuple[int, int, int, int]:
        if not self.hwnd or not win32gui.IsWindow(self.hwnd):
            self.hwnd = find_window(self.process_name)
        if not self.hwnd:
            raise WindowMissing("Roblox window not found - open the game first")
        if win32gui.IsIconic(self.hwnd):
            raise WindowMissing("Roblox is minimised")
        _, _, w, h = win32gui.GetClientRect(self.hwnd)
        x, y = win32gui.ClientToScreen(self.hwnd, (0, 0))
        if w < 200 or h < 200:
            raise WindowMissing("Roblox window is too small")
        return x, y, w, h

    def focused(self) -> bool:
        return bool(self.hwnd) and win32gui.GetForegroundWindow() == self.hwnd

    def focus(self) -> None:
        if not self.hwnd or not win32gui.IsWindow(self.hwnd):
            self.hwnd = find_window(self.process_name)
        if not self.hwnd:
            return
        try:
            if win32gui.IsIconic(self.hwnd):
                win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(self.hwnd)
        except win32gui.error:
            pass                             # Windows may refuse; the caller re-checks focused()

    def grab(self) -> np.ndarray:
        x, y, w, h = self.rect()
        if not hasattr(self._local, "sct"):
            self._local.sct = mss.mss()
        shot = self._local.sct.grab({"left": x, "top": y, "width": w, "height": h})
        return np.asarray(shot)[:, :, :3].copy()

    def grab_background(self) -> np.ndarray:
        """Picture of the Roblox window itself, even when other windows cover it."""
        _, _, w, h = self.rect()
        window_dc = win32gui.GetDC(self.hwnd)
        source = win32ui.CreateDCFromHandle(window_dc)
        memory = source.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        try:
            bitmap.CreateCompatibleBitmap(source, w, h)
            memory.SelectObject(bitmap)
            if not user32.PrintWindow(self.hwnd, memory.GetSafeHdc(), 3):
                raise WindowMissing("Could not read the Roblox window")
            pixels = np.frombuffer(bitmap.GetBitmapBits(True), np.uint8)
            return pixels.reshape(h, w, 4)[:, :, :3].copy()
        finally:
            memory.DeleteDC()
            win32gui.DeleteObject(bitmap.GetHandle())
            win32gui.ReleaseDC(self.hwnd, window_dc)

    # ---- input ----
    def block_input(self, blocked: bool) -> None:
        """Stop/pause sets this so nothing can be pressed after the hotkey."""
        with self._lock:
            self._blocked = blocked
            if blocked:
                self._release_locked()

    def _send_key(self, key: str, up: bool) -> None:
        # Games read scan codes, which pyautogui's key functions leave at 0.
        code = vk_code(key)
        flags = (win32con.KEYEVENTF_KEYUP if up else 0) | (
            win32con.KEYEVENTF_EXTENDEDKEY if key in _EXTENDED else 0)
        win32api.keybd_event(code, win32api.MapVirtualKey(code, 0), flags, 0)

    def key_down(self, key: str) -> None:
        with self._lock:
            if not self._blocked:
                self._send_key(key, up=False)
                self._down.add(key)

    def key_up(self, key: str) -> None:
        with self._lock:
            if key in self._down:
                self._send_key(key, up=True)
                self._down.discard(key)

    def _release_locked(self) -> None:
        for key in list(self._down):
            self._send_key(key, up=True)
        self._down.clear()

    def release_all(self) -> None:
        with self._lock:
            self._release_locked()

    def click(self, x: int, y: int) -> None:
        """Click a point given in window coordinates."""
        wx, wy, _, _ = self.rect()
        with self._lock:
            if self._blocked:
                return
            pyautogui.moveTo(wx + x - 3, wy + y, duration=0.12)
            # Roblox buttons ignore a click unless they first see the mouse move.
            win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, 3, 0, 0, 0)
            time.sleep(0.08)
            pyautogui.moveTo(wx + x, wy + y)
            pyautogui.mouseDown()
            time.sleep(0.06)
            pyautogui.mouseUp()


    def drag_camera(self, pixels: int) -> None:
        """Turn the camera by dragging with the right mouse button (positive = right)."""
        wx, wy, w, h = self.rect()
        with self._lock:
            if self._blocked:
                return
            pyautogui.moveTo(wx + w // 2, wy + int(h * 0.45))
            win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
            try:
                time.sleep(0.04)
                left = abs(pixels)
                while left > 0:
                    step = min(10, left)
                    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE,
                                         step if pixels > 0 else -step, 0, 0, 0)
                    left -= step
                    time.sleep(0.008)
                time.sleep(0.03)
            finally:
                win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)


class Hotkeys(threading.Thread):
    """System-wide hotkeys through RegisterHotKey, so they work while Roblox has focus."""

    def __init__(self, bindings: dict, on_error):
        super().__init__(daemon=True, name="hotkeys")
        self.bindings, self.on_error = bindings, on_error

    def run(self) -> None:
        MOD_NOREPEAT, WM_HOTKEY = 0x4000, 0x0312
        actions = {}
        for i, (key, action) in enumerate(self.bindings.items(), 1):
            if user32.RegisterHotKey(None, i, MOD_NOREPEAT, vk_code(key)):
                actions[i] = action
            else:
                self.on_error(f"Hotkey {key} is taken by another program - change it in config.json")
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam in actions:
                actions[msg.wParam]()


class _BitmapInfo(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("width", ctypes.c_int32), ("height", ctypes.c_int32),
                ("planes", ctypes.c_uint16), ("bits", ctypes.c_uint16), ("rest", ctypes.c_uint32 * 7)]


class LiveCapture:
    """Fast repeated pictures of the Roblox window, for streaming. Use it from one thread only.

    Windows draws straight into memory that numpy reads, so nothing is copied or set up again."""

    def __init__(self, game: RobloxGame):
        self.game = game
        self._dc = self._bitmap = self._old = None
        self._size = (0, 0)
        self._pixels: np.ndarray | None = None

    def grab(self) -> np.ndarray:
        """BGRA picture. It is overwritten by the next call."""
        _, _, w, h = self.game.rect()
        if (w, h) != self._size:
            self._open(w, h)
        if not user32.PrintWindow(self.game.hwnd, ctypes.c_void_p(self._dc), 3):
            raise WindowMissing("Could not read the Roblox window")
        ctypes.windll.gdi32.GdiFlush()
        return self._pixels

    def _open(self, w: int, h: int) -> None:
        self.close()
        gdi = ctypes.windll.gdi32
        gdi.CreateCompatibleDC.restype = gdi.CreateDIBSection.restype = ctypes.c_void_p
        gdi.SelectObject.restype = ctypes.c_void_p
        info = _BitmapInfo(40, w, -h, 1, 32)                   # negative height: top row first
        memory = ctypes.c_void_p()
        self._dc = gdi.CreateCompatibleDC(None)
        self._bitmap = gdi.CreateDIBSection(ctypes.c_void_p(self._dc), ctypes.byref(info), 0,
                                            ctypes.byref(memory), None, 0)
        if not self._bitmap or not memory.value:
            self.close()
            raise WindowMissing("Could not read the Roblox window")
        self._old = gdi.SelectObject(ctypes.c_void_p(self._dc), ctypes.c_void_p(self._bitmap))
        buffer = (ctypes.c_uint8 * (w * h * 4)).from_address(memory.value)
        self._pixels = np.frombuffer(buffer, np.uint8).reshape(h, w, 4)
        self._size = (w, h)

    def close(self) -> None:
        gdi = ctypes.windll.gdi32
        self._pixels, self._size = None, (0, 0)                # before its memory goes away
        if self._old:
            gdi.SelectObject(ctypes.c_void_p(self._dc), ctypes.c_void_p(self._old))
        if self._bitmap:
            gdi.DeleteObject(ctypes.c_void_p(self._bitmap))
        if self._dc:
            gdi.DeleteDC(ctypes.c_void_p(self._dc))
        self._dc = self._bitmap = self._old = None
