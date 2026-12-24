"""Daily counter: watches the Auto Raid screen and sends a Discord message when none are left.

The game never shows "0 left today": it shows "Daily limit reached" instead, so that counts as 0.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

import cv2
import numpy as np

from .config import ROOT, Config
from .vision import Box, normalize, similar

SETTINGS_PATH = ROOT / "discord.json"        # kept apart from config.json: the link is a secret
_LEFT = re.compile(r"(\d+|(?<![A-Z])[OQD](?![A-Z]))[\s.,']*LEFT\s*TODAY", re.I)


class DiscordError(RuntimeError):
    """A message the user can act on. Never contains the webhook link."""


def valid_webhook(url: str) -> bool:
    parts = urlparse(url.strip())
    return parts.scheme == "https" and parts.hostname in ("discord.com", "discordapp.com",
        "canary.discord.com", "ptb.discord.com") and \
        re.fullmatch(r"/api(/v\d+)?/webhooks/\d+/[\w-]+/?", parts.path) is not None


def parse_user_ids(text: str) -> list[str] | None:
    """IDs separated by commas or spaces; pasted <@123> also works. None if any is wrong."""
    ids = [re.sub(r"^<@!?(\d+)>$", r"\1", part) for part in re.split(r"[\s,;]+", text) if part]
    if not all(re.fullmatch(r"\d{17,20}", i) for i in ids):
        return None
    return list(dict.fromkeys(ids))


def load_settings() -> dict:
    data = {"webhook": "", "user_id": ""}
    if SETTINGS_PATH.exists():
        try:
            data.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except ValueError:
            pass                             # a broken file just means entering it again
    return data


def save_settings(webhook: str, user_id: str) -> None:
    SETTINGS_PATH.write_text(json.dumps({"webhook": webhook, "user_id": user_id}, indent=2),
                             encoding="utf-8")


def send_discord(webhook: str, text: str, user_ids: list[str] | None = None, png: bytes | None = None) -> None:
    """Post a message, with a picture if given. The picture only ever exists in memory."""
    user_ids = user_ids or []
    body = {"content": " ".join([*(f"<@{i}>" for i in user_ids), text]),
            "allowed_mentions": {"users": user_ids, "parse": []}}
    data, kind = json.dumps(body).encode(), "application/json"
    if png:
        edge = secrets.token_hex(16)
        data = (f'--{edge}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
                f"Content-Type: application/json\r\n\r\n").encode() + data + (
                f'\r\n--{edge}\r\nContent-Disposition: form-data; name="files[0]"; '
                f'filename="rewards.png"\r\nContent-Type: image/png\r\n\r\n').encode() + png + (
                f"\r\n--{edge}--\r\n").encode()
        kind = f"multipart/form-data; boundary={edge}"
    request = urllib.request.Request(
        webhook, data, {"Content-Type": kind, "User-Agent": "BossFarm/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=15):
            return
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            raise DiscordError("Discord rejected the webhook link - copy it again") from None
        raise DiscordError(f"Discord answered with error {exc.code}") from None
    except OSError:
        raise DiscordError("could not reach Discord - check the internet connection") from None


def group_lines(boxes: list[Box]) -> list[list[Box]]:
    """OCR may split "0 left today" into pieces: join neighbours on the same line."""
    lines: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: b.x):
        for line in lines:
            last = line[-1]
            height = max(last.h, box.h)
            if abs(last.center[1] - box.center[1]) < height * 0.5 \
                    and -height < box.x - (last.x + last.w) < height * 1.2:
                line.append(box)
                break
        else:
            lines.append([box])
    return lines


def join_lines(boxes: list[Box]) -> list[str]:
    return [" ".join(b.text for b in line) for line in group_lines(boxes)]


def parse_left(boxes: list[Box]) -> int | None:
    """The number in "N left today", or None if it isn't readable on screen."""
    for text in join_lines(boxes):
        m = _LEFT.search(text)
        if m:
            return int(m[1]) if m[1].isdigit() else 0          # a lone O is a zero
    return None


def read_left(vision, frame, region: list) -> int | None:
    """Read the counter, trying other sizes if the words are there but the number isn't."""
    for canvas in (1280, 960, 1920, 1600):
        boxes = vision.read(frame, region, canvas, masked=False)
        value = parse_left(boxes)
        if value is not None:
            return value
        if not any(re.search(r"\bLEFT\b|TODAY", b.text, re.I) for b in boxes):
            return None
    return None


def rewards_picture(vision, frame) -> bytes | None:
    """PNG of the rewards panel (the "champion XP" line and the items under it), or None."""
    for line in group_lines(vision.read(frame, None, 1280, masked=False)):
        if not re.search(r"CHAMPION\s*XP", " ".join(b.text for b in line), re.I):
            continue
        h, w = frame.shape[:2]
        x = (line[0].x + line[-1].x + line[-1].w) / 2
        y = np.mean([b.center[1] for b in line])
        size = max(b.h for b in line)        # everything scales with the text height
        x0, x1 = max(0, int(x - 10 * size)), min(w, int(x + 10 * size))
        y0, y1 = max(0, int(y - 0.8 * size)), min(h, int(y + 4.8 * size))
        return cv2.imencode(".png", frame[y0:y1, x0:x1])[1].tobytes()
    return None


_AFK = re.compile(r"ANTI\W*AFK|REJOINING\s*IN", re.I)


def parse_timer(text: str) -> int | None:
    """'10:11:41' -> seconds. OCR mixes up or drops the colons, so only the digits count."""
    if not re.fullmatch(r"[\d\s:.;,']+", text):
        return None
    digits = re.sub(r"\D", "", text)
    if not 3 <= len(digits) <= 7:
        return None
    seconds, minutes, hours = int(digits[-2:]), int(digits[-4:-2]), int(digits[:-4] or 0)
    return hours * 3600 + minutes * 60 + seconds if seconds < 60 and minutes < 60 else None


def read_afk(vision, frame) -> tuple[bytes | None, int | None]:
    """The AFK panel as a PNG and its timer in seconds; None for whatever isn't there."""
    top = bottom = None
    lines = group_lines(vision.read(frame, None, 1280, masked=False))
    for line in lines:
        text = " ".join(b.text for b in line)
        x0, x1 = line[0].x, line[-1].x + line[-1].w
        y0, y1 = min(b.y for b in line), max(b.y + b.h for b in line)
        if re.search(r"ANTI\W*AFK", text, re.I):
            top = (x0, y0, x1, y1)
        elif re.search(r"REJOINING\s*IN", text, re.I):
            bottom = (x0, y0, x1, y1)
    if not top and not bottom:
        return None, None
    # Either line gives the panel's size; with one missing, work the other out from it.
    if top and bottom:
        x, y0, y1 = (top[0] + top[2]) / 2, top[1], bottom[3]
    elif top:
        x, y0 = (top[0] + top[2]) / 2, top[1]
        y1 = y0 + (top[2] - top[0]) * 2.45
    else:
        x, y1 = (bottom[0] + bottom[2]) / 2, bottom[3]
        y0 = y1 - (bottom[2] - bottom[0]) * 2.75
    tall = y1 - y0
    if tall <= 0:
        return None, None
    h, w = frame.shape[:2]
    crop = frame[max(0, int(y0 - tall * 0.04)):min(h, int(y1 + tall * 0.04)),
                 max(0, int(x - tall * 0.95)):min(w, int(x + tall * 0.95))]
    timer = None
    for line in lines:                       # the timer is the one big number in the panel
        if y0 < line[0].center[1] < y1 and max(b.h for b in line) > tall * 0.11:
            timer = parse_timer("".join(b.text for b in line))
            if timer is not None:
                break
    return cv2.imencode(".png", crop)[1].tobytes(), timer


class CounterWatcher(threading.Thread):
    """Reads the counter every few seconds; tells Discord once each time it reaches 0."""

    def __init__(self, cfg: Config, grab, get_vision, send, emit):
        super().__init__(daemon=True, name="counter")
        self.cfg, self.grab, self.get_vision, self.send, self.emit = cfg, grab, get_vision, send, emit
        self._stop_event = threading.Event()
        self.count: int | None = None        # last confirmed number
        self.notified = False
        self._pending: int | None = None
        self._repeats = 0
        self._retry_at = 0.0
        self.rewards: bytes | None = None    # latest picture, in memory only
        self._limit_seen = self._limit_gone = 0
        self.reason = "0 left today"

    def stop(self) -> None:
        self._stop_event.set()

    def log(self, level: str, text: str) -> None:
        self.emit("counter_log", (level, text))

    def seen(self, value: int | None) -> None:
        """Feed one reading in. A number counts once it has been read the same way twice."""
        if value is None:
            self.emit("counter_state", "Counter not on screen")
        else:
            self._repeats = self._repeats + 1 if value == self._pending else 1
            self._pending = value
            # Dropping a digit can turn 10 into 0, so a sudden 0 needs more proof.
            sudden = value == 0 and self.count != 0 and (self.count is None or self.count > 2)
            if self._repeats >= (4 if sudden else 2) and value != self.count:
                self.count, self.reason = value, "0 left today"
                self.emit("counter", value)
                self.log("INFO", f"{value} left today")
                if value > 0:
                    self.notified = False    # a new day: ready to tell again
            self.emit("counter_state", "Reading the counter")
        self.tell()

    def look(self, vision, frame) -> None:
        """One look at the screen."""
        lines = join_lines(vision.read(frame, None, 1280, masked=False))
        texts = [normalize(t) for t in self.cfg.limit_texts]
        if any(similar(normalize(line), t) for line in lines for t in texts):
            self._limit_seen, self._limit_gone = self._limit_seen + 1, 0
            self.emit("counter_state", "Daily limit reached")
            if not self.notified:
                self.rewards = rewards_picture(vision, frame) or self.rewards
            if self._limit_seen >= 2 and self.count != 0:
                self.count, self.reason = 0, "Daily limit reached"
                self.emit("counter", 0)
                self.log("INFO", "Daily limit reached - 0 left today")
            self.tell()
            return
        self._limit_seen = 0
        value = read_left(vision, frame, self.cfg.counter_region)
        text = " | ".join(lines)
        raiding = value is not None or (            # the AFK screen shows champion XP too
            re.search(r"TIME\s*RAIDING|CHAMPION\s*XP", text, re.I) and not _AFK.search(text))
        if raiding and not self.notified:
            self.rewards = rewards_picture(vision, frame) or self.rewards
        # The raid screen without the limit text for a while means a new day has started.
        self._limit_gone = self._limit_gone + 1 if raiding and value != 0 else 0
        if self.count == 0 and self.notified and self._limit_gone >= 8:
            self.count, self.notified = None, False
            self.log("INFO", "Raiding again - watching for the next limit")
        self.seen(value)
        if value is None and raiding:
            self.emit("counter_state", "Raid screen visible, limit not reached")

    def tell(self) -> None:
        if self.count == 0 and not self.notified and time.monotonic() >= self._retry_at:
            try:
                self.send(f"{self.reason} - no raids left today in Anime Champions X.",
                          self.rewards)
                self.notified = True
                self.log("WIN", "Discord message sent "
                         + ("with the rewards picture" if self.rewards
                            else "without a picture: the rewards were not on screen"))
                self.rewards = None
            except DiscordError as exc:
                self._retry_at = time.monotonic() + 30
                self.log("ERROR", f"Discord message not sent: {exc}. Trying again in 30s")

    def run(self) -> None:
        problem = None
        try:
            vision = self.get_vision()
            self.log("INFO", "Watching for \"Daily limit reached\"")
            while not self._stop_event.is_set():
                try:
                    frame = self.grab()
                    self.look(vision, frame)
                    problem = None
                except Exception as exc:     # e.g. Roblox closed: keep watching for it
                    self.emit("counter_state", str(exc))
                    if str(exc) != problem:
                        problem = str(exc)
                        self.log("WARN", problem)
                self._stop_event.wait(self.cfg.counter_interval)
        except Exception as exc:
            self.log("ERROR", f"{type(exc).__name__}: {exc}")
        self.emit("counter_done", self)


class AfkTimer:
    """Follows the on-screen timer. Only one that counts up like a real clock is accepted, so
    misreads, a countdown ("Rejoining in 5:59") and a frozen timer are all ignored."""

    SLACK = 2.5                              # seconds a reading may be off
    PROOF = 5.0                              # seconds it must be seen counting up first
    JUMP_PROOF = 600.0                       # the same once a timer is known: "1:33:41" was once
                                             # read as 13:33:41 for almost two minutes

    def __init__(self):
        self.offset: float | None = None     # clock time minus timer: constant if it counts up
        self._odd: list[tuple[float, float]] = []

    def feed(self, seconds: int, now: float) -> bool:
        """Add a reading. True if it is trusted."""
        offset = now - seconds
        if self.offset is not None and abs(offset - self.offset) < self.SLACK:
            self._odd = []
            return True
        # Agreeing readings lock the timer on, or replace a known one if it really started over.
        proof = self.PROOF if self.offset is None else self.JUMP_PROOF
        self._odd = [(o, t) for o, t in self._odd if now - t <= proof + 60] + [(offset, now)]
        times = [t for o, t in self._odd if abs(o - offset) < self.SLACK]
        if len(times) >= 3 and now - times[0] >= proof:
            self.offset, self._odd = offset, []
            return True
        return False

    def value(self, now: float) -> float | None:
        return None if self.offset is None else now - self.offset


class AfkWatcher(threading.Thread):
    """Sends a picture of the AFK panel each time its timer passes a full hour."""

    LOOK_EVERY = 10.0                        # seconds

    def __init__(self, cfg: Config, grab, get_vision, send, emit):
        super().__init__(daemon=True, name="afk")
        self.cfg, self.grab, self.get_vision, self.send, self.emit = cfg, grab, get_vision, send, emit
        self._stop_event = threading.Event()
        self._now = threading.Event()
        self.sent = 0
        self.timer = AfkTimer()
        self.block: int | None = None        # full hours already dealt with
        self.warned = False
        self._retry_at = 0.0

    def stop(self) -> None:
        self._stop_event.set()
        self._now.set()

    def send_now(self) -> None:
        self._now.set()

    def log(self, level: str, text: str) -> None:
        self.emit("afk_log", (level, text))

    def deliver(self, text: str, picture: bytes | None, done: str, now: float) -> bool:
        try:
            self.send(text, picture)
        except DiscordError as exc:
            self._retry_at = now + 30
            self.log("ERROR", f"Discord message not sent: {exc}")
            return False
        self.sent += 1
        self.emit("afk_sent", self.sent)
        self.log("WIN" if picture else "WARN", done)
        return True

    def step(self, vision, now: float, forced: bool = False) -> float:
        """One look at the screen. Returns how many seconds to wait before the next one."""
        every = max(1, int(self.cfg.afk_every_hours)) * 3600
        problem = "The AFK screen is not showing"
        try:
            picture, seconds = read_afk(vision, self.grab())
        except RuntimeError as exc:          # Roblox closed or minimised
            picture, seconds, problem = None, None, str(exc)
        trusted = seconds is not None and self.timer.feed(seconds, now)
        if forced:
            self.deliver("AFK update" if picture else f"AFK update: {problem} - check the game.",
                         picture, "Sent the AFK picture" if picture else f"Sent a warning: {problem}", now)
        if trusted:
            self.warned = False
            block = int(seconds // every)
            if self.block is None:
                self.block = block
                self.log("INFO", f"AFK timer is at {clock(seconds)} - first message at "
                                 f"{clock((block + 1) * every)}")
            elif block < self.block:
                self.block = block
                self.log("INFO", f"The AFK timer started over at {clock(seconds)}")
            elif block > self.block and now >= self._retry_at:
                hours = block * every // 3600
                if self.deliver(f"AFK timer reached {hours} hour{'s' if hours != 1 else ''}.", picture,
                                f"Timer at {clock(seconds)} - sent the picture", now):
                    self.block = block
        value = self.timer.value(now)
        if value is None or self.block is None:
            self.emit("afk_state", "Reading the AFK timer" if picture else problem)
            return 3.0 if picture else self.LOOK_EVERY
        left = (self.block + 1) * every - value
        if picture is None and not self.warned and left < -self.cfg.afk_grace * 60 \
                and now >= self._retry_at:
            self.warned = self.deliver(f"AFK update: {problem} - check the game.", None,
                                       f"Sent a warning: {problem}", now)
        goal = clock((self.block + 1) * every)
        self.emit("afk_state", f"{'Timer ' + clock(value) if picture else problem} - next message at {goal}")
        # Look right after the hour turns, and more often while a reading is in doubt.
        if picture and not trusted:
            return 3.0
        return min(self.LOOK_EVERY, max(1.0, left + 0.5)) if left > -5 else self.LOOK_EVERY

    def run(self) -> None:
        try:
            vision = self.get_vision()
            self.log("INFO", "Looking for the AFK timer")
            while not self._stop_event.is_set():
                forced = self._now.is_set()
                self._now.clear()
                wait = self.LOOK_EVERY
                try:
                    wait = self.step(vision, time.monotonic(), forced)
                except Exception as exc:     # never let one bad look end the watch
                    self.log("ERROR", f"{type(exc).__name__}: {exc}")
                self._now.wait(wait)
        except Exception as exc:
            self.log("ERROR", f"{type(exc).__name__}: {exc}")
        self.emit("afk_done", self)


def clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
