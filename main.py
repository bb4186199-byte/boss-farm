"""Anime Champions X boss farming macro. Run:  python main.py"""
import ctypes
import sys

try:                                         # before any window exists, so pixels line up
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except OSError:
    pass

from macro.gui import App

if __name__ == "__main__":
    app = App()
    if "--start" in sys.argv:
        app.after(500, app.start)
    if "--afk" in sys.argv:
        app.tabs.set("AFK counter")
        app.after(500, app.toggle_afk)
    if "--phone" in sys.argv:
        app.tabs.set("Phone")
        app.after(500, app.toggle_phone)
    app.mainloop()
