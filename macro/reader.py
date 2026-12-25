"""Reads text in pictures with EasyOCR's models, without EasyOCR and PyTorch.

Those two need over 1 GB of memory just to be loaded. The same models run here on ONNX Runtime,
on any DirectX 12 graphics card or on the processor. The steps and numbers follow EasyOCR 1.7.2
(Apache License 2.0, JaidedAI) and its CRAFT text detector (MIT License, NAVER Corp.), so the
results are the same.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODELS = Path(__file__).resolve().parent.parent / "models"
TEXT, LINK, LOW = 0.7, 0.4, 0.4              # score limits for letters and the gaps between them
HEIGHT = 64                                  # line height the recognizer was trained on
BATCH = 16                                   # lines read at once
ROOM = 448                                   # pad lines to at least this: too little changes the result


class Reader:
    def __init__(self, models: Path = MODELS, gpu: bool = True):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)

        threads = max(2, min(6, (os.cpu_count() or 4) // 2))

        def load(name: str, graphics: bool, **sizes):
            options = ort.SessionOptions()
            for dimension, size in sizes.items():
                options.add_free_dimension_override_by_name(dimension, size)
            options.intra_op_num_threads = threads
            options.enable_mem_pattern = False                 # DirectML needs both of these
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_cpu_mem_arena = False               # give memory back between reads
            wanted = ["DmlExecutionProvider"] * graphics + ["CPUExecutionProvider"]
            return ort.InferenceSession(str(models / name), options, providers=wanted)

        self.gpu = gpu and "DmlExecutionProvider" in ort.get_available_providers()
        try:
            self.detector = load("detector.onnx", self.gpu)
        except Exception:                    # no usable graphics card
            if not self.gpu:
                raise
            self.gpu = False
            self.detector = load("detector.onnx", False)
        # A graphics card must prepare again for every new size, so it always gets the same one.
        # Longer lines are rare and go to the processor.
        self.recognizer = load("recognizer.onnx", False)
        self.fixed = load("recognizer.onnx", True, n=BATCH, w=ROOM) if self.gpu else None
        info = json.loads((models / "letters.json").read_text(encoding="utf-8"))
        self.letters = np.array([""] + list(info["letters"]))
        self.ignored = [info["letters"].index(c) + 1 for c in info["ignored"]]

    def read(self, picture: np.ndarray, canvas: int) -> list[tuple[list, str, float]]:
        """[(four corners, text, confidence)] for a BGR picture."""
        lines, slanted = group(self.find(picture, canvas))
        lines = [b for b in lines if max(b[1] - b[0], b[3] - b[2]) > 20]
        slanted = [b for b in slanted if max(np.ptp([c[0] for c in b]), np.ptp([c[1] for c in b])) > 20]
        crops = cut(lines, slanted, cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
        if not crops:
            return []
        results = self.recognize([c for _, c in crops])
        weak = [i for i, (_, conf) in enumerate(results) if conf < 0.1]
        if weak:                             # try those again with more contrast
            for i, new in zip(weak, self.recognize([more_contrast(crops[i][1]) for i in weak])):
                if results[i][1] <= new[1]:
                    results[i] = new
        return [(corners, text, conf) for (corners, _), (text, conf) in zip(crops, results)]

    # ------------------------------------------------------------------ where is text
    def find(self, picture: np.ndarray, canvas: int) -> list[np.ndarray]:
        h, w = picture.shape[:2]
        ratio = min(max(h, w), canvas) / max(h, w)
        th, tw = int(h * ratio), int(w * ratio)
        padded = np.zeros((-(-th // 32) * 32, -(-tw // 32) * 32, 3), np.uint8)
        padded[:th, :tw] = cv2.resize(picture, (tw, th), interpolation=cv2.INTER_LINEAR)
        scores = self.detector.run(None, {"picture": padded})[0]
        letters, links = scores[:, :, 0], scores[:, :, 1]
        text = (letters > LOW).astype(np.uint8)
        link = (links > LINK).astype(np.uint8)
        H, W = letters.shape
        boxes = []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(text | link, connectivity=4)
        for k in range(1, count):
            x, y, bw, bh, size = stats[k]
            if size < 10:
                continue
            part = labels[y:y + bh, x:x + bw] == k
            if letters[y:y + bh, x:x + bw][part].max() < TEXT:
                continue
            grow = int(math.sqrt(size * min(bw, bh) / (bw * bh)) * 2)
            x0, x1 = max(0, x - grow), min(W, x + bw + grow + 1)
            y0, y1 = max(0, y - grow), min(H, y + bh + grow + 1)
            mask = (labels[y0:y1, x0:x1] == k).astype(np.uint8)
            mask[(link[y0:y1, x0:x1] == 1) & (text[y0:y1, x0:x1] == 0)] = 0
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (1 + grow, 1 + grow)))
            points = np.argwhere(mask)[:, ::-1] + (x0, y0)
            box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.int32)))
            a, b = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])
            if abs(1 - max(a, b) / (min(a, b) + 1e-5)) <= 0.1:
                (l, t), (r, d) = points.min(0), points.max(0)
                box = np.array([[l, t], [r, t], [r, d], [l, d]], np.float32)
            box = np.roll(box, 4 - box.sum(axis=1).argmin(), 0)
            boxes.append((box * (2 / ratio)).astype(np.int32).reshape(-1))
        return boxes

    # ------------------------------------------------------------------- what does it say
    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        # Lines of about the same length go together, so short ones need little padding.
        widths = [max(ROOM, math.ceil(max(c.shape) / min(c.shape)) * HEIGHT) for c in crops]
        out: list = [None] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: widths[i])
        for width, same in itertools.groupby(order, key=lambda i: widths[i]):
            for i, result in self._recognize(crops, list(same), width):
                out[i] = result
        return out

    def _recognize(self, crops: list[np.ndarray], chosen: list[int], width: int):
        for i in range(0, len(chosen), BATCH):
            part = [crops[j] for j in chosen[i:i + BATCH]]
            fixed = self.fixed if width == ROOM else None
            lines = np.zeros((BATCH if fixed else len(part), 1, HEIGHT, width), np.float32)
            for row, crop in zip(lines[:, 0], part):
                h, w = crop.shape
                w = min(width, math.ceil(HEIGHT * w / h))
                if crop.shape != (HEIGHT, w):
                    crop = np.asarray(Image.fromarray(crop).resize((w, HEIGHT), Image.BICUBIC))
                row[:, :w] = crop.astype(np.float32) / 127.5 - 1
                row[:, w:] = row[:, w - 1:w]
            scores = (fixed or self.recognizer).run(None, {"lines": lines})[0][:len(part)]
            chance = np.exp(scores - scores.max(2, keepdims=True))
            chance /= chance.sum(2, keepdims=True)
            if self.ignored:
                chance[:, :, self.ignored] = 0
                chance /= chance.sum(2, keepdims=True)
            for j, best, sure in zip(chosen[i:i + BATCH], chance.argmax(2), chance.max(2)):
                new = np.insert(best[1:] != best[:-1], 0, True) & (best != 0)
                kept = sure[best != 0]
                yield j, ("".join(self.letters[best[new]]),
                          float(kept.prod() ** (2 / math.sqrt(len(kept)))) if len(kept) else 0.0)


def more_contrast(crop: np.ndarray) -> np.ndarray:
    high, low = np.percentile(crop, 90), np.percentile(crop, 10)
    if (high - low) / max(10, high + low) >= 0.5:
        return crop
    return np.clip((crop.astype(int) - low + 25) * (200 / max(10, high - low)), 0, 255).astype(np.uint8)


def group(boxes: list[np.ndarray]) -> tuple[list, list]:
    """Join word boxes on the same line: [x0, x1, y0, y1] each, and slanted ones by corners."""
    level, slanted = [], []
    for p in boxes:
        up = (p[3] - p[1]) / max(10, p[2] - p[0])
        down = (p[5] - p[7]) / max(10, p[4] - p[6])
        if max(abs(up), abs(down)) < 0.1:
            x0, x1, y0, y1 = min(p[::2]), max(p[::2]), min(p[1::2]), max(p[1::2])
            level.append([x0, x1, y0, y1, 0.5 * (y0 + y1), y1 - y0])
        else:
            tall = np.linalg.norm([p[6] - p[0], p[7] - p[1]])
            wide = np.linalg.norm([p[2] - p[0], p[3] - p[1]])
            m = int(1.44 * 0.1 * min(wide, tall))
            a = abs(np.arctan((p[1] - p[5]) / max(10, p[0] - p[4])))
            b = abs(np.arctan((p[3] - p[7]) / max(10, p[2] - p[6])))
            slanted.append([[p[0] - np.cos(a) * m, p[1] - np.sin(a) * m],
                            [p[2] + np.cos(b) * m, p[3] - np.sin(b) * m],
                            [p[4] + np.cos(a) * m, p[5] + np.sin(a) * m],
                            [p[6] - np.cos(b) * m, p[7] + np.sin(b) * m]])
    rows: list[list] = []
    for b in sorted(level, key=lambda b: b[4]):
        if rows and abs(np.mean([c[4] for c in rows[-1]]) - b[4]) < 0.5 * np.mean([c[5] for c in rows[-1]]):
            rows[-1].append(b)
        else:
            rows.append([b])
    lines = []
    for row in rows:
        joined: list[list] = []
        for b in sorted(row, key=lambda b: b[0]):
            if joined:
                tall = np.mean([c[5] for c in joined[-1]])
                if abs(tall - b[5]) < 0.5 * tall and b[0] - joined[-1][-1][1] < 0.5 * (b[3] - b[2]):
                    joined[-1].append(b)
                    continue
            joined.append([b])
        for words in joined:
            x0, x1 = min(b[0] for b in words), max(b[1] for b in words)
            y0, y1 = min(b[2] for b in words), max(b[3] for b in words)
            m = int(0.1 * min(x1 - x0, y1 - y0))
            lines.append([x0 - m, x1 + m, y0 - m, y1 + m])
    return lines, slanted


def cut(lines: list, slanted: list, gray: np.ndarray) -> list:
    """The pictures of the lines with their corners, all HEIGHT tall."""
    H, W = gray.shape
    parts = []
    for corners in slanted:
        tl, tr, br, bl = rect = np.array(corners, np.float32)
        w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
        h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
        if w and h:
            flat = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
            parts.append((corners, cv2.warpPerspective(gray, cv2.getPerspectiveTransform(rect, flat), (w, h))))
    for x0, x1, y0, y1 in lines:
        x0, x1, y0, y1 = max(0, x0), min(x1, W), max(0, y0), min(y1, H)
        if x1 > x0 and y1 > y0:
            parts.append(([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], gray[y0:y1, x0:x1]))
    crops = []
    for corners, part in parts:
        h, w = part.shape
        ratio = max(w / h, h / w)
        size = (int(HEIGHT * ratio), HEIGHT) if w >= h else (HEIGHT, int(HEIGHT * ratio))
        crops.append((corners, cv2.resize(part, size, interpolation=cv2.INTER_LINEAR)))
    return sorted(crops, key=lambda c: c[0][0][1])
