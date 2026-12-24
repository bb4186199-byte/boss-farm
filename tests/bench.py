"""How long one screen read takes on this PC."""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parent
sys.path[:0] = [str(R.parent), str(R)]
import torch
from macro.config import Config
from macro.vision import make_ocr
from sim import SimGame
print("cuda", torch.cuda.is_available(), "threads", torch.get_num_threads())
g = SimGame(); f = g.grab(); ocr = make_ocr(Config())
for canvas in (1280, 960, 640):
    ocr.cfg.ocr_canvas = canvas
    ocr.read(f)
    t = time.perf_counter(); b = ocr.read(f)
    print(canvas, round(time.perf_counter() - t, 2), [x.text for x in b])
