"""Screen understanding: OCR, text matching, template matching and boss HP reading."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import TEMPLATE_DIRS, Config


@dataclass
class Box:
    text: str
    conf: float
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


# ---------------------------------------------------------------- text matching
_LOOKALIKE = str.maketrans({"0": "O", "5": "S", "8": "B", "1": "I", "$": "S", "|": "I"})


def normalize(text: str) -> str:
    """Upper-case, undo common OCR digit/letter swaps, strip punctuation."""
    text = text.upper().translate(_LOOKALIKE)
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z ]+", " ", text)).strip()


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similar(a: str, b: str) -> bool:
    """Exact for short words; one OCR slip allowed from 7 letters up."""
    if a == b:
        return True
    return len(b) >= 7 and abs(len(a) - len(b)) <= 1 and _edit_distance(a, b) <= 1


def find_word(boxes: list[Box], word: str) -> list[Box]:
    """Boxes narrowed to `word` as a whole word. Standalone hits first, then larger."""
    word = normalize(word)
    hits = []
    for box in boxes:
        tokens = list(re.finditer(r"\S+", box.text))
        for tok in tokens:
            if similar(normalize(tok.group()), word):
                # OCR returns one box per line, so estimate where the word sits in it.
                n = max(len(box.text), 1)
                x = box.x + int(box.w * tok.start() / n)
                w = max(1, int(box.w * (tok.end() - tok.start()) / n))
                hits.append((len(tokens) > 1, -box.h, Box(tok.group(), box.conf, x, box.y, w, box.h)))
    return [h[2] for h in sorted(hits, key=lambda h: h[:2])]


def has_phrase(box: Box, phrase: str) -> bool:
    """The phrase's words in order, allowing extras such as an icon read as a letter."""
    return f" {normalize(phrase)} " in f" {normalize(box.text)} "


def find_line(boxes: list[Box], phrases: list[str]) -> Box | None:
    """First box whose entire text equals one of the phrases."""
    for phrase in phrases:
        want = normalize(phrase).replace(" ", "")      # OCR often drops the spaces
        for box in boxes:
            text = normalize(box.text).replace(" ", "")
            if similar(text, want) or (
                    # Small grey text such as "Click to continue..." often has two slips.
                    len(want) >= 12 and abs(len(text) - len(want)) <= 2 and _edit_distance(text, want) <= 2):
                return box
    return None


# ------------------------------------------------------------------ HP reading
_NUM = r"(\d[\d.,]*)\s*([KMBT]?)"
_HP_PAIR = re.compile(_NUM + r"\s*(?:/|\bOF\b)\s*" + _NUM + r"(?:\s*HP)?", re.I)
_HP_ONE = re.compile(_NUM + r"\s*HP\b", re.I)
_MULT = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def _number(digits: str, suffix: str) -> float:
    suffix = suffix.upper()
    digits = digits.strip(".,")
    if suffix:                               # 1.25M: the dot is a decimal point
        digits = digits.replace(",", "")
        if digits.count(".") > 1:
            digits = digits.replace(".", "")
    else:                                    # 1.254 / 1,254: OCR mixes separators
        digits = re.sub(r"[.,]", "", digits)
    return float(digits or 0) * _MULT[suffix]


def parse_hp(text: str) -> tuple[float, float | None] | None:
    """'39 / 1,254 HP' -> (39, 1254); '500,569 HP' -> (500569, None)."""
    m = _HP_PAIR.search(text)
    if m:
        cur, top = _number(m[1], m[2]), _number(m[3], m[4])
        if top >= 100 and cur <= top * 1.001:       # "1/1" is the floor counter, not HP
            return cur, top
        return None
    m = _HP_ONE.search(text)
    return (_number(m[1], m[2]), None) if m else None


def parse_boss_hp(boxes: list[Box]) -> tuple[float, float | None] | None:
    """Largest-maximum HP reading, so the boss wins over any player HP text."""
    readings = []
    for box in boxes:
        reading = parse_hp(box.text)
        if reading and reading[1] is None:   # "813 / 1,254 HP" may come as "813" and "1,254 HP"
            for left in boxes:
                gap = box.x - (left.x + left.w)
                if -box.h * 0.5 < gap < box.h * 2 and abs(left.center[1] - box.center[1]) < box.h * 0.5 \
                        and re.fullmatch(r"\d[\d.,]*\s*[KMBT]?\s*/?", left.text.strip(), re.I):
                    reading = parse_hp(f"{left.text.strip().rstrip('/')} / {box.text}") or reading
        if reading:
            readings.append(reading)
    return max(readings, key=lambda r: r[1] or r[0], default=None)


# ----------------------------------------------------------------- OCR engines
class SmallOcr:
    """EasyOCR's models without PyTorch: the same text for less than half the memory."""

    def __init__(self, cfg: Config):
        from .reader import Reader
        self.cfg = cfg
        self.lock = threading.Lock()         # the macro and the counter tabs share this
        self.reader = Reader()

    def read(self, img: np.ndarray, canvas: int | None = None) -> list[Box]:
        with self.lock:
            found = self.reader.read(img, canvas or self.cfg.ocr_canvas)
        out = []
        for corners, text, conf in found:
            pts = np.array(corners)
            (x, y), (x2, y2) = pts.min(axis=0), pts.max(axis=0)
            out.append(Box(text, conf, int(x), int(y), int(x2 - x), int(y2 - y)))
        return out


class EasyOcr:
    def __init__(self, cfg: Config):
        import easyocr
        import torch
        self.cfg = cfg
        self.lock = threading.Lock()         # the macro and the counter tab share this
        gpu = torch.cuda.is_available()
        self.batch = 32 if gpu else 1        # the graphics card reads many words at once
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, img: np.ndarray, canvas: int | None = None) -> list[Box]:
        out = []
        canvas = canvas or self.cfg.ocr_canvas
        with self.lock:
            found = self.reader.readtext(img, canvas_size=canvas, batch_size=self.batch)
        for quad, text, conf in found:
            pts = np.array(quad)
            x, y = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            out.append(Box(text, float(conf), int(x), int(y), int(x2 - x), int(y2 - y)))
        return out


class TesseractOcr:
    def __init__(self, cfg: Config):
        import pytesseract
        if not Path(cfg.tesseract_path).exists():
            raise FileNotFoundError(f"Tesseract not found at {cfg.tesseract_path}")
        pytesseract.pytesseract.tesseract_cmd = cfg.tesseract_path
        self.t = pytesseract

    def read(self, img: np.ndarray, canvas: int | None = None) -> list[Box]:
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2)
        d = self.t.image_to_data(gray, config="--psm 11", output_type=self.t.Output.DICT)
        lines: dict[tuple, list[int]] = {}
        for i, word in enumerate(d["text"]):
            if word.strip() and float(d["conf"][i]) > 0:
                lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
        out = []
        for idx in lines.values():
            x = min(d["left"][i] for i in idx)
            y = min(d["top"][i] for i in idx)
            x2 = max(d["left"][i] + d["width"][i] for i in idx)
            y2 = max(d["top"][i] + d["height"][i] for i in idx)
            conf = sum(float(d["conf"][i]) for i in idx) / len(idx) / 100
            out.append(Box(" ".join(d["text"][i] for i in idx), conf,
                           x // 2, y // 2, (x2 - x) // 2, (y2 - y) // 2))
        return out


def make_ocr(cfg: Config):
    engines = {"easyocr": SmallOcr, "easyocr-torch": EasyOcr, "tesseract": TesseractOcr}
    if cfg.ocr_engine not in engines:
        raise ValueError(f"ocr_engine must be one of {list(engines)}, not {cfg.ocr_engine!r}")
    return engines[cfg.ocr_engine](cfg)


# ---------------------------------------------------------------------- vision
class Vision:
    TEMPLATES = ("boss_icon", "portal", "auto_attack_off", "auto_ability_off")

    def __init__(self, cfg: Config, ocr, template_dir: Path | None = None):
        self.cfg, self.ocr = cfg, ocr
        self.templates: dict[str, np.ndarray] = {}
        # Every world has its own portal: portal.png, portal_2.png, portal_3.png ...
        folders = [template_dir] if template_dir else list(dict.fromkeys(TEMPLATE_DIRS))
        portals = sorted({p.stem for folder in folders for p in folder.glob("portal_*.png")})
        for name in (*self.TEMPLATES, *portals):
            path = next((f / f"{name}.png" for f in reversed(folders) if (f / f"{name}.png").exists()), None)
            if path:
                # imdecode, not imread: imread can't open non-ASCII Windows paths
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    self.templates[name] = img
        self.portals = [n for n in ("portal", *portals) if n in self.templates]

    def read(self, frame: np.ndarray, region: list | None = None,
             canvas: int | None = None, masked: bool = True) -> list[Box]:
        """OCR the frame, or a fractional region; boxes are in frame coordinates."""
        h, w = frame.shape[:2]
        x0 = y0 = 0
        img = frame
        if masked and self.cfg.ignore_regions:          # blank them first: less text to read
            img = frame = frame.copy()
            for l, t, r, b in self.cfg.ignore_regions:
                frame[int(t * h):int(b * h), int(l * w):int(r * w)] = 0
        if region:
            x0, y0 = int(region[0] * w), int(region[1] * h)
            img = frame[y0:int(region[3] * h), x0:int(region[2] * w)]
        boxes = []
        for b in self.ocr.read(img, canvas):
            b.x += x0
            b.y += y0
            if b.conf >= self.cfg.ocr_min_confidence:
                boxes.append(b)
        return boxes

    def find_portal(self, frame: np.ndarray) -> Box | None:
        """The portal of any known world. The one seen last is tried first."""
        small = _shrink(frame, 0.25)
        for name in list(self.portals):
            limit = self.cfg.portal_threshold if name == "portal" else self.cfg.portal_threshold_added
            hit = self._find_portal(small, self.templates[name], limit)
            if hit:
                if name != self.portals[0]:
                    self.portals.remove(name)
                    self.portals.insert(0, name)
                return hit
        return None

    def _find_portal(self, small: np.ndarray, tpl: np.ndarray, limit: float) -> Box | None:
        """The portal grows as we approach, so try many sizes on a quarter-size frame."""
        best = None
        for scale in np.geomspace(0.35, 2.4, 26):
            t = _shrink(tpl, 0.25 * scale)
            if min(t.shape[:2]) < 12 or t.shape[0] > small.shape[0] or t.shape[1] > small.shape[1]:
                continue
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED))
            if score >= limit and (best is None or score > best.conf):
                best = Box("portal", float(score), loc[0] * 4, loc[1] * 4,
                           t.shape[1] * 4, t.shape[0] * 4)
        return best

    def auto_attack(self, frame: np.ndarray) -> bool | None:
        """True = on, False = off, None = the button isn't visible or not calibrated.
        Shape finds the button; colour tells the grey "off" picture from anything else."""
        tpl = self.templates.get("auto_attack_off")
        if tpl is None:
            return None
        low = frame[int(frame.shape[0] * 0.7):]
        if low.shape[0] < tpl.shape[0] or low.shape[1] < tpl.shape[1]:
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(low, tpl, cv2.TM_CCOEFF_NORMED))
        if score < 0.7:
            return None
        patch = low[y:y + tpl.shape[0], x:x + tpl.shape[1]]
        return bool(cv2.absdiff(patch, tpl).mean() > 15)

    def match(self, frame: np.ndarray, name: str) -> Box | None:
        tpl = self.templates.get(name)
        if tpl is None or tpl.shape[0] > frame.shape[0] or tpl.shape[1] > frame.shape[1]:
            return None
        best = None
        for scale in (1.0, 0.75, 1.33):
            t = tpl if scale == 1.0 else cv2.resize(tpl, None, fx=scale, fy=scale)
            if min(t.shape[:2]) < 8 or t.shape[0] > frame.shape[0] or t.shape[1] > frame.shape[1]:
                continue
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(frame, t, cv2.TM_CCOEFF_NORMED))
            if score >= self.cfg.template_threshold and (best is None or score > best.conf):
                best = Box(name, float(score), loc[0], loc[1], t.shape[1], t.shape[0])
        return best


def _shrink(img: np.ndarray, scale: float) -> np.ndarray:
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def frame_change(a: np.ndarray, b: np.ndarray) -> float:
    """Mean grey-level difference of two frames (0 = identical)."""
    if a.shape != b.shape:
        return 255.0
    small = [cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY) for f in (a, b)]
    return float(cv2.absdiff(*small).mean())


def annotate(frame: np.ndarray, boxes: list[Box], cfg: Config) -> np.ndarray:
    """Debug picture: green = text read, blue = HP region, grey = ignored regions."""
    out = frame.copy()
    h, w = out.shape[:2]
    for region, colour in [(cfg.hp_region, (255, 140, 0)),
                           *((r, (130, 130, 130)) for r in cfg.ignore_regions)]:
        cv2.rectangle(out, (int(region[0] * w), int(region[1] * h)),
                      (int(region[2] * w), int(region[3] * h)), colour, 2)
    for b in boxes:
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 220, 0), 2)
        cv2.putText(out, f"{b.text} {b.conf:.2f}", (b.x, max(12, b.y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    return out
