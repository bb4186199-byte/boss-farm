"""Anime Champions X boss farming macro. Run:  python main.py"""
import ctypes
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # otherwise it reserves memory per thread

try:                                         # before any window exists, so pixels line up
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except OSError:
    pass

if getattr(sys, "frozen", False):            # the installed program has no console
    from macro.config import DEBUG_DIR
    DEBUG_DIR.mkdir(exist_ok=True)
    sys.stdout = sys.stderr = open(DEBUG_DIR / "console.txt", "w", encoding="utf-8", buffering=1)

from macro.gui import App



def check(picture: str) -> None:
    """Self-check for an installed copy: read one picture and write down what was found."""
    import cv2
    from macro.config import APP, ROOT, Config
    from macro.vision import Vision, make_ocr
    cfg = Config.load()
    vision = Vision(cfg, make_ocr(cfg))
    frame = cv2.imread(picture)
    texts = [b.text for b in vision.read(frame, None, 1280, masked=False)]
    (ROOT / "check.txt").write_text(
        f"program {APP}\ndata {ROOT}\ngraphics card {vision.ocr.reader.gpu}\nportals {vision.portals}\n"
        f"portal seen {vision.find_portal(frame) is not None}\ntexts {texts}\n", encoding="utf-8")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check(sys.argv[sys.argv.index("--check") + 1])
        sys.exit()
    app = App()
    if "--start" in sys.argv:
        app.after(500, app.start)
    if "--afk" in sys.argv:
        app.tabs.set("AFK counter")
        app.after(500, app.toggle_afk)
    if "--phone" in sys.argv:
        app.tabs.set("Phone")
        if "--away" in sys.argv:
            app.phone_place.set("Away from home")
        app.after(500, app.toggle_phone)
    app.mainloop()
