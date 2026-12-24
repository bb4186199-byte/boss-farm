import email
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

from macro import watcher as w
from macro.config import Config
from macro.vision import Box, Vision, make_ocr


def box(text, x=0, y=0):
    return Box(text, 0.9, x, y, 10 * len(text), 20)


@pytest.mark.parametrize("text,value", [
    ("17 left today", 17), ("0 left today", 0), ("O left today", 0), (". 0 left today", 0),
    ("10 left today", 10), ("20lefttoday", 20), ("left today", None), ("17 left", None)])
def test_parse(text, value):
    assert w.parse_left([box("Store"), box(text)]) == value


def test_number_in_its_own_box():
    assert w.parse_left([box("0", 0), box("left today", 20), box("903", 400)]) == 0
    assert w.parse_left([box("0", 0, 300), box("left today", 20)]) is None
    assert w.parse_left([box("today", 90), box("'0 left", 15)]) == 0


def test_reads_the_real_counter():
    vision = Vision(Config(), make_ocr(Config()))
    screen, counter = (cv2.imread(str(ROOT / "tests" / f"real_{n}.png")) for n in ("lobby", "left_today"))
    # The same picture with the number swapped for a real zero in the game's font.
    zero = counter.copy()
    zero[43:75, 40:76] = counter[43:75, 34:35]
    zero[45:74, 53:76] = cv2.imread(str(ROOT / "tests" / "real_zero.png"))
    for picture, value in ((counter, 17), (zero, 0)):
        for scale in (0.6, 0.8, 1.0, 1.2):
            for x, y in ((1200, 500), (300, 250), (900, 640), (1500, 120), (700, 60)):
                p = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                frame = screen.copy()
                frame[y:y + p.shape[0], x:x + p.shape[1]] = p
                got = w.read_left(vision, frame, [0, 0, 1, 1])
                assert got == value, (value, scale, x, y)
    assert w.read_left(vision, screen, [0, 0, 1, 1]) is None


def watch(readings, send):
    events = []
    c = w.CounterWatcher(Config(), None, None, send, lambda k, v: events.append((k, v)))
    for r in readings:
        c._retry_at = 0
        c.seen(r)
    return c


def test_tells_once_at_zero_and_again_the_next_day():
    sent = []
    watch([2, 2, 1, 1, None, 0, 0, 0, 0, None, 0, 0], lambda text, png: sent.append(text))
    assert len(sent) == 1
    watch([1, 1, 0, 0, 0, 20, 20, 1, 1, 0, 0], lambda text, png: sent.append(text))
    assert len(sent) == 3


def test_a_misread_ten_is_not_zero():
    sent = []
    watch([11, 11, 0, 0, 10, 10, 0, 10, 10], lambda text, png: sent.append(text))
    assert sent == []


def test_failed_message_is_retried():
    sent, fail = [], [True, True, False]

    def send(text, png):
        if fail.pop(0):
            raise w.DiscordError("offline")
        sent.append(text)
    watch([1, 1, 0, 0, 0, None, None], send)
    assert len(sent) == 1


def test_webhook_link_check():
    good = "https://discord.com/api/webhooks/123/abc-DEF_1"
    assert w.valid_webhook(good)
    for bad in ("", "hello", good.replace("https", "http"), good.replace("discord.com", "evil.com"),
                "https://discord.com/channels/1/2", "https://discord.com.evil.com/api/webhooks/1/a"):
        assert not w.valid_webhook(bad)


def test_message_format_and_errors_hide_the_link():
    got, status = [], [204, 200, 404]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.headers["Content-Type"], self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status.pop(0))
            self.end_headers()

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/secret-token"
    w.send_discord(url, "hi", ["42", "77"])
    assert json.loads(got[0][1]) == {"content": "<@42> <@77> hi", "allowed_mentions": {"users": ["42", "77"], "parse": []}}
    picture = b"\x89PNG\r\n\x1a\n--not-an-edge\r\n\x00\xff"
    w.send_discord(url, "hi", ["42", "77"], picture)
    message = email.message_from_bytes(b"Content-Type: " + got[1][0].encode() + b"\r\n\r\n" + got[1][1])
    parts = {p.get_param("name", header="content-disposition"): p for p in message.get_payload()}
    assert json.loads(parts["payload_json"].get_payload(decode=True))["content"] == "<@42> <@77> hi"
    assert parts["files[0]"].get_filename() == "rewards.png"
    assert picture in got[1][1]
    with pytest.raises(w.DiscordError) as err:
        w.send_discord(url, "hi")
    assert "secret-token" not in str(err.value)
    server.shutdown()


def test_rewards_picture_holds_the_whole_panel():
    vision = Vision(Config(), make_ocr(Config()))
    panel = cv2.imread(str(ROOT / "tests" / "real_rewards.png"))
    for scale in (0.6, 0.8, 1.0, 1.3):
        for x, y in ((560, 400), (300, 120)):
            p = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frame = np.full((1057, 1920, 3), 25, np.uint8)
            frame[y:y + p.shape[0], x:x + p.shape[1]] = p
            png = w.rewards_picture(vision, frame)
            assert png, scale
            crop = cv2.imdecode(np.frombuffer(png, np.uint8), 1)
            items = p[int(5 * scale):int(182 * scale), int(105 * scale):int(712 * scale)]
            assert crop.shape[0] >= items.shape[0] and crop.shape[1] >= items.shape[1], scale
            assert cv2.minMaxLoc(cv2.matchTemplate(crop, items, cv2.TM_CCOEFF_NORMED))[1] > 0.99, scale
            assert crop.shape[0] * crop.shape[1] < 0.35 * 1057 * 1920      # not the whole screen
    assert w.rewards_picture(vision, cv2.imread(str(ROOT / "tests" / "real_lobby.png"))) is None


def test_user_ids():
    a, b = "123456789012345678", "98765432109876543"
    assert w.parse_user_ids("") == []
    for text in (f"{a}, {b}", f"{a} {b}", f"<@{a}>,<@!{b}>", f"{a};{b},{a}"):
        assert w.parse_user_ids(text) == [a, b]
    for bad in ("my_friend", "@name", "12345", f"{a}, friend"):
        assert w.parse_user_ids(bad) is None


@pytest.fixture(scope="module")
def vision():
    return Vision(Config(), make_ocr(Config()))


def real(name):
    return cv2.imread(str(ROOT / "tests" / f"real_{name}.png"))


def raiding(left=None):
    """The real Auto Raid screen before the limit: its title and limit text blanked out."""
    f = real("raid_done")
    f[45:145, 740:1180] = f[45:145, 100:540]
    if left is not None:
        f[540:626, 1300:1531] = left
    return f


def run_looks(vision, frames):
    sent = []
    c = w.CounterWatcher(Config(), None, None, lambda t, png: sent.append((t, png)), lambda k, v: None)
    for frame in frames:
        c.look(vision, frame)
    return c, sent


def test_daily_limit_reached_sends_once_with_picture(vision):
    c, sent = run_looks(vision, [raiding()] * 3 + [real("raid_done"), real("raid_done2")] * 5)
    assert len(sent) == 1 and "Daily limit reached" in sent[0][0] and sent[0][1]
    assert c.count == 0


def test_a_frozen_raid_screen_is_not_the_limit(vision):
    _, sent = run_looks(vision, [raiding()] * 15)
    assert sent == []


def test_tells_again_the_next_day_but_not_after_a_short_gap(vision):
    done = [real("raid_done")] * 3
    _, sent = run_looks(vision, done + [raiding()] * 3 + done + [real("lobby")] * 10 + done)
    assert len(sent) == 1
    _, sent = run_looks(vision, done + [raiding()] * 9 + done)
    assert len(sent) == 2


def test_counter_then_limit(vision):
    c, sent = run_looks(vision, [raiding(real("left_today"))] * 3)
    assert c.count == 17 and sent == []
    c, sent = run_looks(vision, [raiding(real("left_today"))] * 3 + [real("raid_done")] * 3)
    assert c.count == 0 and len(sent) == 1


def test_reads_the_limit_text_from_the_users_picture(vision):
    text = real("limit_text")
    for scale in (0.7, 1.0, 1.4):
        p = cv2.resize(text, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        f = real("lobby")
        f[100:100 + p.shape[0], 800:800 + p.shape[1]] = p
        _, sent = run_looks(vision, [f] * 2)
        assert len(sent) == 1, scale


def test_other_screens_never_count_as_zero(vision):
    for name in ("lobby", "arena", "results", "portal"):
        _, sent = run_looks(vision, [real(name)] * 5)
        assert sent == [], name
