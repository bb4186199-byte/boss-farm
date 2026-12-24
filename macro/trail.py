"""Finds the white arrow trail that leads from the character to the chest.

The trail runs level from the character, so its arrows look smaller the further ahead they
are and bigger when they come back past the camera. Position plus size gives the direction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

NEAR_AREA = 1000                             # an arrow beside the character, on a 1920 wide screen
HALF_FOV = math.tan(math.radians(51.2))      # Roblox: 70 degrees vertical, 16:9


@dataclass
class Arrow:
    x: float
    y: float
    dx: float                                # unit vector the arrow points along
    dy: float
    width: float                             # size across that direction
    area: float


@dataclass
class Trail:
    angle: float                             # degrees to turn: 0 ahead, + right, 180 behind
    arrows: list[Arrow]


def find_arrows(frame: np.ndarray) -> list[Arrow]:
    h, w = frame.shape[:2]
    k = w / 1920
    top, low = frame.max(2).astype(np.int16), frame.min(2).astype(np.int16)
    blue, red = frame[..., 0].astype(np.int16), frame[..., 2].astype(np.int16)
    white = ((top > 215) & ((top - low) * 4 < top) & (blue >= red - 6)).astype(np.uint8)
    white[:int(.16 * h)] = 0                                   # title and banner
    white[int(.785 * h):] = 0                                  # hotbar
    white[int(.33 * h):int(.61 * h), :int(.125 * w)] = 0       # menu buttons
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    arrows = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 35 * k * k or area > 20000 * k * k or max(bw, bh) < 9 * k:
            continue
        pad = 4
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        part = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = cv2.dilate(part, np.ones((5, 5), np.uint8)) - cv2.dilate(part, np.ones((3, 3), np.uint8))
        if np.median(top[y0:y1, x0:x1][ring > 0]) < 60:        # black outline: a name tag letter
            continue
        points = np.column_stack(np.nonzero(part)[::-1]).astype(np.float32)
        hull = cv2.convexHull(points)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0 or not 0.3 < area / hull_area < 0.93:
            continue
        m = cv2.moments(hull)
        if not m["m00"]:
            continue
        # An arrowhead has its notch at the back, so its mass sits nearer the tip.
        mass = points.mean(0)
        vx, vy = mass[0] - m["m10"] / m["m00"], mass[1] - m["m01"] / m["m00"]
        size = math.hypot(vx, vy)
        if size < 0.02 * math.sqrt(hull_area):
            continue
        vx, vy = vx / size, vy / size
        across = points[:, 0] * -vy + points[:, 1] * vx
        arrows.append(Arrow(x0 + float(mass[0]), y0 + float(mass[1]), vx, vy,
                            float(across.max() - across.min()), float(area)))
    return arrows


def _between(ax, ay, bx, by) -> float:
    """Angle in degrees between two vectors."""
    n = math.hypot(ax, ay) * math.hypot(bx, by)
    return 180.0 if n == 0 else math.degrees(math.acos(max(-1, min(1, (ax * bx + ay * by) / n))))


def find_trail(frame: np.ndarray) -> Trail | None:
    h, w = frame.shape[:2]
    k = w / 1920
    cx, cy = w / 2, h * 0.46                                   # the character's head
    arrows = find_arrows(frame)
    best: list[Arrow] = []

    def extend(chain: list[Arrow]) -> None:
        nonlocal best
        if len(chain) > len(best):
            best = list(chain)
        if len(chain) >= 7:
            return
        last = chain[-1]
        options = []
        for a in arrows:
            if a in chain:
                continue
            sx, sy = a.x - last.x, a.y - last.y
            gap = math.hypot(sx, sy)
            ratio = a.area / last.area
            if gap > 420 * k or gap < 10 * k or not 0.12 < ratio < 12:
                continue
            if _between(sx, sy, last.dx, last.dy) > 38 or _between(sx, sy, a.dx, a.dy) > 38:
                continue
            if len(chain) > 1:
                px, py = last.x - chain[-2].x, last.y - chain[-2].y
                if _between(sx, sy, px, py) > 30 or not 0.35 < gap / math.hypot(px, py) < 3.2:
                    continue
            options.append((gap, a))
        for _, a in sorted(options, key=lambda o: o[0])[:3]:
            extend(chain + [a])

    for a in arrows:
        ox, oy = a.x - cx, a.y - cy
        away = math.hypot(ox, oy)
        if away < 380 * k and (away < 90 * k or _between(ox, oy, a.dx, a.dy) < 60):
            extend([a])
    if len(best) < 2:
        return None
    if len(best) == 2 and (math.hypot(best[0].x - cx, best[0].y - cy) > 200 * k
                           or best[1].area < 100 * k * k):
        return None                                            # too weak to trust
    # Depth from size, with the character at depth 1. The first arrows are often faded or
    # covered, so only the last one is measured, against the normal size.
    last = best[-1]
    depth = math.sqrt(NEAR_AREA * k * k / last.area)
    side = (last.x - cx) / ((w / 2) / HALF_FOV) * depth
    return Trail(math.degrees(math.atan2(side, depth - 1)), best)
