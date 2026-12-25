import http.client
import json
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

from macro import phone
from macro.config import Config

TOKEN = "test-token-test-token-24"


class Camera:
    def __init__(self):
        self.count, self.error = 0, None

    def __call__(self):
        self.count += 1
        if self.error:
            raise RuntimeError(self.error)
        return np.full((1057, 1920, 3), self.count % 200, np.uint8)


@pytest.fixture
def served():
    camera = Camera()
    server = phone.PhoneServer(Config(), camera, TOKEN, "127.0.0.1")
    yield server, camera, f"http://127.0.0.1:{server.port}/"
    server.close()


def get(url, method="GET", body=None):
    """Ask like a browser does: over a connection that stays open until the answer is read."""
    parts = urlsplit(url)
    c = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    try:
        c.request(method, url[url.index("/", 8):], body)
        r = c.getresponse()
        return r.status, r.read(), r.headers
    finally:
        c.close()


def test_page_and_new_pictures(served):
    _, _, url = served
    status, page, _ = get(url + TOKEN + "/")
    assert status == 200 and b"Roblox live" in page
    last = 0
    for _ in range(5):
        status, body, headers = get(f"{url}{TOKEN}/frame?v=phone&s=1")
        assert status == 200 and int(headers["X-Frame"]) > int(last)
        last = headers["X-Frame"]
        assert cv2.imdecode(np.frombuffer(body, np.uint8), 1).shape == (705, 1280, 3)


def test_waiting_requests_get_different_pictures(served):
    _, _, url = served
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(lambda _: get(f"{url}{TOKEN}/frame?v=phone&s=1"), range(30)))
    numbers = [h["X-Frame"] for status, _, h in got if status == 200]
    assert len(set(numbers)) == 30


def test_picture_sizes(served):
    _, _, url = served
    for size, width in (("0", 1920), ("1", 1280), ("2", 960), ("3", 704), ("9", 1280), ("x", 1280)):
        body = get(f"{url}{TOKEN}/frame?v=a{size}&s={size}")[1]
        assert cv2.imdecode(np.frombuffer(body, np.uint8), 1).shape[1] == width


def test_nothing_without_the_secret(served):
    _, camera, url = served
    for path in ("", "frame", "wrong/", "wrong/frame", TOKEN[:-1] + "/frame", TOKEN + "x/",
                 TOKEN + "/../macro.log", TOKEN + "/config.json", TOKEN + "/frame/x"):
        status, body, _ = get(url + path)
        assert status == 404 and body == b"Not found", path
    assert camera.count == 0
    assert get(url + TOKEN + "/frame", "POST")[0] == 404
    assert get(url + "wrong/scan", "POST", b"x")[0] == 404
    handler = served[0].http.RequestHandlerClass     # looking and scanning is all there is
    assert {n for n in dir(handler) if n.startswith("do_")} == {"do_GET", "do_POST"}


def test_new_link_stops_the_old_one(served):
    server, _, url = served
    server.token = "another-token-another-24"
    assert get(url + TOKEN + "/")[0] == 404
    assert get(url + server.token + "/")[0] == 200


def test_captures_only_while_watched(served):
    server, camera, url = served
    server.IDLE_AFTER = 0.3
    time.sleep(0.4)
    assert camera.count == 0 and server.viewers() == 0
    get(url + TOKEN + "/frame")
    assert server.viewers() == 1
    time.sleep(0.8)
    seen = camera.count
    time.sleep(0.5)
    assert camera.count == seen > 0


def test_tells_the_phone_when_roblox_is_gone(served):
    _, camera, url = served
    camera.error = "Roblox window not found"
    assert get(url + TOKEN + "/frame")[:2] == (503, b"Roblox window not found")
    camera.error = None
    time.sleep(1.2)
    assert get(url + TOKEN + "/frame")[0] == 200


def test_port_taken_and_silent_visitors(served):
    server, _, url = served
    second = phone.PhoneServer(Config(), Camera(), TOKEN, "127.0.0.1")
    assert second.port != server.port
    second.close()
    idle = [socket.create_connection(("127.0.0.1", server.port)) for _ in range(20)]
    assert get(url + TOKEN + "/frame")[0] == 200     # half-open connections don't block it
    for s in idle:
        s.close()


def test_link_secret_is_kept_and_renewed(tmp_path, monkeypatch):
    monkeypatch.setattr(phone, "SETTINGS_PATH", tmp_path / "phone.json")
    first = phone.load_token()
    assert len(first) >= 24 and phone.load_token() == first
    assert phone.new_token() != first
    phone.SETTINGS_PATH.write_text("broken")
    assert len(phone.load_token()) >= 24


def test_qr_code_holds_the_link():
    link = "http://192.168.1.20:8765/" + "Ab_-" * 6 + "/"
    picture = cv2.copyMakeBorder(phone.qr_picture(link, 300), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    assert cv2.QRCodeDetector().detectAndDecode(picture)[0] == link


def photo_of(text, angle=0, tilt=0.0, blur=0, share=0.4, seed=1):
    """A QR code as a phone would photograph it: on a busy table, turned, tilted, soft, uneven light."""
    rng = np.random.default_rng(seed)
    W, H = 1350, 1800
    scene = cv2.resize(rng.integers(60, 190, (30, 22, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    code = cv2.copyMakeBorder(cv2.QRCodeEncoder_create().encode(text), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    code = cv2.cvtColor(cv2.resize(code, (600, 600), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    half, a = W * share / 2, np.radians(angle)
    corners = np.float32([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * half
    corners[:2, 0] *= 1 - tilt
    corners = corners @ np.float32([(np.cos(a), np.sin(a)), (-np.sin(a), np.cos(a))]) + (W / 2 + 60, H / 2 - 90)
    m = cv2.getPerspectiveTransform(np.float32([(0, 0), (600, 0), (600, 600), (0, 600)]), np.float32(corners))
    mask = cv2.warpPerspective(np.full((600, 600), 255, np.uint8), m, (W, H))
    scene[mask > 127] = cv2.warpPerspective(code, m, (W, H))[mask > 127]
    scene = scene * np.linspace(0.55, 1.0, W)[None, :, None] + rng.normal(0, 6, scene.shape)
    scene = np.clip(scene, 0, 255).astype(np.uint8)
    if blur:
        scene = cv2.GaussianBlur(scene, (0, 0), blur)
    return cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


@pytest.mark.parametrize("how", [
    {}, {"angle": 25}, {"angle": 90}, {"angle": 200, "tilt": 0.15}, {"tilt": 0.25}, {"blur": 2},
    {"share": 0.2}, {"share": 0.7, "angle": -12, "blur": 1.5}])
def test_reads_photos(served, how):
    _, camera, url = served
    link = "https://example.com/join?code=AbC-123&x=1"
    status, body, _ = get(url + TOKEN + "/scan", "POST", photo_of(link, **how))
    assert status == 200 and json.loads(body) == {"text": link}
    assert camera.count == 0


def test_photos_without_a_code_and_bad_uploads(served):
    _, _, url = served
    plain = cv2.imencode(".jpg", np.random.default_rng(3).integers(0, 255, (900, 700, 3), np.uint8))[1].tobytes()
    assert json.loads(get(url + TOKEN + "/scan", "POST", plain)[1]) == {"text": ""}
    assert get(url + TOKEN + "/scan", "POST", b"not a photo")[0] == 400
    huge = cv2.imencode(".png", np.zeros((9000, 9000), np.uint8))[1].tobytes()
    assert len(huge) < phone.MAX_PHOTO and get(url + TOKEN + "/scan", "POST", huge)[0] == 400
    assert get(url + TOKEN + "/scan", "POST")[0] == 413
    assert get(url + TOKEN + "/")[0] == 200                   # still serving


def test_away_from_home_saves_data(served):
    server, _, _ = served

    def watch(viewer, seconds=2.0, smooth=False):
        """Three requests taking turns, as the page does. Returns pictures and bytes per second."""
        start = time.monotonic()
        end, got = start + seconds, []

        def lane(_):
            while time.monotonic() < end:
                frame, number, _ = server._next(f"page{viewer}{smooth}", 1, viewer, smooth)
                if frame:
                    got.append((number, frame))
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lane, range(3)))
        assert len({n for n, _ in got}) == len(got)           # never the same picture twice
        return len(got) / (time.monotonic() - start), got[-1][1]

    home_rate, home = watch("192.168.1.24")
    away_rate, away = watch("100.101.102.103")
    assert home_rate > 20 and 7 <= away_rate <= 11
    smooth_rate, picture = watch("100.101.102.103", smooth=True)
    assert smooth_rate > 20 and len(picture) < len(home) * 1.01
    width = lambda jpg: cv2.imdecode(np.frombuffer(jpg, np.uint8), 1).shape[1]
    assert width(home) == 1280 and width(away) == 704
    frame, _, _ = server._next("zoomed", 0, "100.101.102.103")
    assert width(frame) == 1280                                # still sharp when zoomed in


def test_finds_the_tailscale_address(monkeypatch):
    monkeypatch.setattr(phone.socket, "gethostbyname_ex",
                        lambda n: (n, [], ["127.0.0.1", "192.168.1.20", "100.101.102.103"]))
    home, away = phone.addresses()
    assert home.startswith(("192.168.", "10.", "172.")) and away == "100.101.102.103"
