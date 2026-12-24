import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

from macro import watcher as w
from macro.config import Config
from macro.vision import Vision, make_ocr


@pytest.fixture(scope="module")
def vision():
    return Vision(Config(), make_ocr(Config()))


def real(name):
    return cv2.imread(str(ROOT / "tests" / f"real_{name}.png"))


def afk(scale=1.0, x=490, y=300, hide=()):
    p = real("afk")
    for top, bottom in hide:
        p[top:bottom] = 40
    p = cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    f = np.full((1057, 1920, 3), 40, np.uint8)
    f[y:y + p.shape[0], x:x + p.shape[1]] = p
    return f


def test_picture_holds_the_whole_panel(vision):
    top, bottom = (5, 42), (398, 435)
    for scale, x, y, hide in ((1, 490, 300, ()), (1.25, 300, 200, ()), (0.8, 600, 100, ()),
                              (1, 490, 300, (top,)), (1, 490, 300, (bottom,))):
        png = w.read_afk(vision, afk(scale, x, y, hide))[0]
        assert png, (scale, hide)
        crop = cv2.imdecode(np.frombuffer(png, np.uint8), 1)
        # From the timer down to the items, and across to both ends of the XP line.
        want = cv2.resize(real("afk"), None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)[int(70 * scale):int(365 * scale), int(185 * scale):int(660 * scale)]
        assert crop.shape[0] >= want.shape[0] and crop.shape[1] >= want.shape[1]
        assert cv2.minMaxLoc(cv2.matchTemplate(crop, want, cv2.TM_CCOEFF_NORMED))[1] > 0.98, (scale, hide)


def test_other_screens_are_not_afk(vision):
    for name in ("lobby", "arena", "results", "raid_done"):
        assert w.read_afk(vision, real(name)) == (None, None), name


def test_parse_timer():
    for text in ("10:11:41", "10.11.41", "10:11.41", "10 11 41", "1011.41"):
        assert w.parse_timer(text) == 36701, text
    assert w.parse_timer("45:13") == 2713 and w.parse_timer("5:59") == 359
    for text in ("8.31M", "10:71:41", "x116,967", "12", "123456789"):
        assert w.parse_timer(text) is None, text


def test_reads_the_real_timer(vision):
    for scale in (0.8, 1.0, 1.1, 1.25):
        assert w.read_afk(vision, afk(scale, 300, 200))[1] == 36701, scale


def play(monkeypatch, timer_at, minutes, send=None):
    """Run with a pretend screen. timer_at(seconds) gives the timer, None (no screen) or "?"."""
    sent, now, reading = [], [0.0], [None]
    monkeypatch.setattr(w, "read_afk", lambda v, f: (None, None) if reading[0] is None
                        else (b"png", None if reading[0] == "?" else int(reading[0])))
    a = w.AfkWatcher(Config(), lambda: None, None,
                     send or (lambda t, png: sent.append((round(now[0]), t, bool(png)))), lambda k, v: None)
    while now[0] <= minutes * 60:
        reading[0] = timer_at(now[0])
        now[0] += a.step(None, now[0])
    return sent, a


START = 10 * 3600 + 11 * 60 + 41             # 10:11:41, as in the picture
TO_11 = 11 * 3600 - START


def test_sends_at_each_full_hour_of_the_timer(monkeypatch):
    sent, _ = play(monkeypatch, lambda t: START + t, 180)
    assert [text for _, text, _ in sent] == [f"AFK timer reached {h} hours." for h in (11, 12, 13)]
    for i, (when, _, png) in enumerate(sent):
        assert png and 0 <= when - (TO_11 + i * 3600) <= 3          # within 3 s of the hour


def test_misread_timers_send_nothing(monkeypatch):
    def noisy(t):
        n = int(t) // 3 % 7
        return {2: 3600 * 91, 5: "?", 6: START + t - 9 * 3600}.get(n, START + t)
    sent, _ = play(monkeypatch, noisy, 60)
    assert [text for _, text, _ in sent] == ["AFK timer reached 11 hours."]


def test_repeated_misread_sends_nothing(monkeypatch):
    """Seen in a real run: 1:33:41 read as 13:33:41 again and again for almost two minutes."""
    for wrong in (12 * 3600, -3600):                 # an extra digit, or a lost one
        def misread(t, start=3600 + 600):
            return start + t + (wrong if 1400 < t < 1520 else 0)
        sent, _ = play(monkeypatch, misread, 120)
        assert [text for _, text, _ in sent] == ["AFK timer reached 2 hours.", "AFK timer reached 3 hours."]


def test_rejoin_over_the_hour_and_timer_restart(monkeypatch):
    sent, _ = play(monkeypatch, lambda t: None if TO_11 - 120 < t < TO_11 + 200 else START + t, 60)
    assert len(sent) == 1 and sent[0][2] and 200 <= sent[0][0] - TO_11 <= 215
    sent, _ = play(monkeypatch, lambda t: START + t if t < 600 else t - 600, 80)
    assert [text for _, text, _ in sent] == ["AFK timer reached 1 hour."]


def test_paused_timer_waits_for_the_real_hour(monkeypatch):
    def paused(t):                           # stands still for 5 minutes
        return START + (t if t < 600 else max(600, t - 300))
    sent, _ = play(monkeypatch, paused, 65)
    assert len(sent) == 1 and 0 <= sent[0][0] - (TO_11 + 300) <= 12


def test_one_warning_when_the_screen_is_gone(monkeypatch):
    sent, _ = play(monkeypatch, lambda t: START + t if t < 600 else None, 240)
    assert len(sent) == 1 and not sent[0][2] and "not showing" in sent[0][1]
    assert play(monkeypatch, lambda t: None, 240)[0] == []        # never on the AFK screen


def test_only_a_timer_that_counts_up_is_accepted(monkeypatch):
    for gap in (1, 2, 3, 10):
        up, down, frozen, late = w.AfkTimer(), w.AfkTimer(), w.AfkTimer(), w.AfkTimer()
        assert any([up.feed(START + t, t) for t in range(0, 60, gap)]), gap
        assert not any([down.feed(4000 - t, t) for t in range(0, 600, gap)]), gap
        assert not any([frozen.feed(START, t) for t in range(0, 600, gap)]), gap
        # A good timer that then freezes stops being trusted.
        for t in range(0, 60, gap):
            late.feed(START + t, t)
        assert not any([late.feed(START + 60, t) for t in range(70, 600, gap)]), gap
    assert play(monkeypatch, lambda t: 2 * 3600 + 300 - t, 100)[0] == []      # countdown over an hour
    assert play(monkeypatch, lambda t: START, 100)[0] == []


def test_ignores_the_rejoin_countdown_on_the_real_screen(vision):
    p = real("afk")
    p[70:145, 290:545] = p[70:145, 560:815]          # the big timer removed: only "5:59" is left
    f = np.full((1057, 1920, 3), 40, np.uint8)
    f[300:740, 490:1429] = p
    png, seconds = w.read_afk(vision, f)
    assert png and seconds is None


def test_failed_message_is_retried(monkeypatch):
    tries = []

    def send(text, png):
        tries.append(text)
        if len(tries) < 3:
            raise w.DiscordError("offline")
    _, a = play(monkeypatch, lambda t: START + t, 60, send)
    assert len(tries) == 3 and a.sent == 1


def test_afk_screen_does_not_rearm_the_daily_counter(vision):
    sent = []
    c = w.CounterWatcher(Config(), None, None, lambda t, png: sent.append(t), lambda k, v: None)
    for frame in [real("raid_done")] * 3 + [afk()] * 12 + [real("raid_done")] * 3:
        c.look(vision, frame)
    assert len(sent) == 1
