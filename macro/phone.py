"""Phone view: a small private web page that shows the Roblox window live. Watch only.

The address holds a random secret, and nothing answers without it. The page can ask for pictures of
Roblox, and send a photo to have its QR code read (in memory, never saved). There is no way to click,
type or reach anything else on the PC through it.
"""
from __future__ import annotations

import hmac
import io
import ipaddress
import json
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import cv2
import numpy as np
from PIL import Image

from .config import ROOT, Config

SETTINGS_PATH = ROOT / "phone.json"          # holds the secret part of the link
AWAY = {0: 1, 1: 3, 2: 3, 3: 3}              # away from home: small pictures, sharper when zoomed in
TAILSCALE = ipaddress.ip_network("100.64.0.0/10")
MAX_PHOTO = 6_000_000                        # bytes; the page shrinks photos to far less
MAX_WAITING = 24                             # requests served at once (a phone uses 3)
# (share of phone_width, JPEG quality), best first. The first one is for zooming in.
SIZES = ((1.5, 60), (1.0, 60), (0.75, 55), (0.55, 50))

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<meta name="mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="robots" content="noindex"><title>Roblox live</title><style>
html,body{margin:0;height:100%;overflow:hidden;touch-action:none;-webkit-user-select:none;user-select:none;
-webkit-touch-callout:none;background:#0e1117;color:#e8ebf2;font:15px system-ui,sans-serif}
#view{position:fixed;left:0;top:0;transform-origin:0 0}
#note{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);padding:14px 18px;max-width:80vw;
border-radius:12px;background:#171b24;text-align:center}
#live{position:fixed;left:max(12px,env(safe-area-inset-left));top:max(12px,env(safe-area-inset-top));
padding:4px 10px;border-radius:8px;background:#171b24cc;font-size:13px}
#keys{position:fixed;right:max(12px,env(safe-area-inset-right));bottom:max(16px,env(safe-area-inset-bottom));
display:flex;gap:8px}button{min-width:44px;height:44px;padding:0 14px;border:0;border-radius:10px;
background:#171b24cc;color:#e8ebf2;font:inherit}
#panel{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);width:min(86vw,420px);max-height:80vh;
overflow:auto;box-sizing:border-box;padding:18px;border-radius:14px;background:#171b24;box-shadow:0 8px 40px #000a;
touch-action:pan-y}#found{overflow-wrap:anywhere;margin:0 0 14px;-webkit-user-select:text;user-select:text}
#panel div{display:flex;gap:8px;flex-wrap:wrap}#panel button,#open{background:#262c39}
#open{display:inline-flex;align-items:center;height:44px;padding:0 14px;border-radius:10px;color:#fff;
background:#2f6fe0;text-decoration:none}
#live,#keys{transition:opacity .3s}.quiet #live,.quiet #keys{opacity:0;pointer-events:none}
[hidden]{display:none}</style></head><body>
<canvas id="view" role="img" aria-label="Live picture of Roblox" hidden></canvas><div id="live" hidden>Live</div>
<div id="note">Connecting...</div>
<div id="keys"><button id="rate" hidden></button><button id="scan">Scan QR</button><button id="full" hidden>Full screen</button><button id="turn">Turn</button></div>
<input id="photo" type="file" accept="image/*" capture="environment" hidden>
<div id="panel" role="dialog" aria-label="QR code" hidden><p id="found"></p><div>
<a id="open" target="_blank" rel="noopener noreferrer" hidden>Open link</a>
<button id="again">Scan again</button><button id="shut">Close</button></div></div><script>
const view=document.getElementById("view"),note=document.getElementById("note"),live=document.getElementById("live");
const pen=view.getContext("2d",{alpha:false}),me=Math.random().toString(36).slice(2,12);
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let shown=0,size=1,slow=0,good=0,count=0,since=performance.now();
function say(t){note.textContent=t;note.hidden=!t;live.hidden=!!t}
// ---- Fill the screen: an upright phone gets the picture sideways. Pinch or double-tap zooms.
let turned=null,zoom=1,px=0,py=0;const fingers=new Map();let tapAt=0,tapX=0,tapY=0,moved=0,quiet=0;
function layout(){const W=innerWidth,H=innerHeight,w=view.width,h=view.height;
 const t=turned===null?H>W:turned,fit=t?Math.min(W/h,H/w):Math.min(W/w,H/h),k=fit*zoom;
 const bw=(t?h:w)*k,bh=(t?w:h)*k,mx=Math.max(0,(bw-W)/2),my=Math.max(0,(bh-H)/2);
 px=Math.max(-mx,Math.min(mx,px));py=Math.max(-my,Math.min(my,py));
 view.style.transform=`translate(${W/2+px}px,${H/2+py}px) rotate(${t?90:0}deg) scale(${k}) translate(${-w/2}px,${-h/2}px)`}
function zoomTo(z,x,y){z=Math.max(1,Math.min(6,z));const dx=x-innerWidth/2,dy=y-innerHeight/2,f=z/zoom;
 px=dx-(dx-px)*f;py=dy-(dy-py)*f;zoom=z;layout();
 if(zoom>1.3&&size==1){size=0;slow=0}else if(zoom<=1.3&&size==0)size=1}
function wake(){document.body.classList.remove("quiet");clearTimeout(quiet);
 quiet=setTimeout(()=>document.body.classList.add("quiet"),4000)}
const middle=()=>{const p=[...fingers.values()],n=p.length;return{x:p.reduce((a,q)=>a+q.x,0)/n,y:p.reduce((a,q)=>a+q.y,0)/n,
 d:n>1?Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y):0}};
addEventListener("pointerdown",e=>{wake();if(e.target.closest("button,#panel"))return;
 fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});if(fingers.size==1)moved=0;else moved=99});
addEventListener("pointermove",e=>{if(!fingers.has(e.pointerId))return;const a=middle();
 fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});const b=middle();
 px+=b.x-a.x;py+=b.y-a.y;moved+=Math.hypot(b.x-a.x,b.y-a.y);
 if(a.d&&b.d)zoomTo(zoom*b.d/a.d,b.x,b.y);else layout()});
function lift(e){if(!fingers.delete(e.pointerId)||e.type!="pointerup"||fingers.size||moved>12)return;
 if(e.timeStamp-tapAt<350&&Math.hypot(e.clientX-tapX,e.clientY-tapY)<40){zoomTo(zoom>1.1?1:2.5,e.clientX,e.clientY);tapAt=0}
 else{tapAt=e.timeStamp;tapX=e.clientX;tapY=e.clientY}}
addEventListener("pointerup",lift);addEventListener("pointercancel",lift);
for(const n of["gesturestart","dblclick","contextmenu"])addEventListener(n,e=>e.preventDefault());
addEventListener("resize",layout);
document.getElementById("turn").onclick=()=>{turned=!(turned===null?innerHeight>innerWidth:turned);zoomTo(1,0,0);layout()};
// ---- Away from home (a Tailscale address): choose between saving mobile data and smooth.
const ip=location.hostname.split(".").map(Number),far=ip[0]==100&&ip[1]>=64&&ip[1]<128;
const rate=document.getElementById("rate");let smooth=false;
try{smooth=localStorage.getItem("smooth")=="1"}catch(e){}
function showRate(){rate.hidden=!far;rate.textContent=smooth?"Smooth":"Save data"}
rate.onclick=()=>{smooth=!smooth;try{localStorage.setItem("smooth",smooth?"1":"0")}catch(e){}showRate()};showRate();
const full=document.getElementById("full");full.hidden=!document.fullscreenEnabled;
full.onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen().catch(()=>{});
// ---- Scan a QR code: the phone takes a photo, the PC reads it. Links are shown first, never opened alone.
const photo=document.getElementById("photo"),panel=document.getElementById("panel"),found=document.getElementById("found"),
 open_=document.getElementById("open");
function tell(text,link){found.textContent=text;open_.hidden=!link;if(link)open_.href=link;else open_.removeAttribute("href");panel.hidden=false}
const snap=()=>{photo.value="";photo.click()};
document.getElementById("scan").onclick=snap;document.getElementById("again").onclick=snap;
document.getElementById("shut").onclick=()=>{panel.hidden=true};
photo.onchange=async()=>{const file=photo.files[0];if(!file)return;tell("Reading the code...");
 try{const pic=await createImageBitmap(file),k=Math.min(1,1800/Math.max(pic.width,pic.height)),c=document.createElement("canvas");
  c.width=Math.round(pic.width*k);c.height=Math.round(pic.height*k);c.getContext("2d").drawImage(pic,0,0,c.width,c.height);pic.close();
  const body=await new Promise(r=>c.toBlob(r,"image/jpeg",.88));
  const r=await fetch("scan",{method:"POST",body,headers:{"Content-Type":"image/jpeg"}});
  if(!r.ok)throw 0;const{text}=await r.json();
  if(!text)return tell("No QR code found. Hold the phone straight, get closer and avoid reflections.");
  let link=null;try{const u=new URL(text);if(u.protocol=="http:"||u.protocol=="https:")link=u.href}catch(e){}
  tell(link||text,link)
 }catch(e){tell("That did not work. Please try again.")}};
wake();
// Smaller pictures when they arrive slowly, bigger again after a good stretch.
function judge(ms){slow=ms>90?slow+1:Math.max(0,slow-.25);good=ms<35?good+1:0;
 if(slow>=6&&size<3){size++;slow=good=0}else if(good>=300&&size>(zoom>1.3?0:1)){size--;slow=good=0}}
async function draw(blob,n){
 const pic=await createImageBitmap(blob);
 if(n>shown||shown-n>1000){shown=n;
  if(view.width!=pic.width||view.height!=pic.height){view.width=pic.width;view.height=pic.height;layout()}
  pen.drawImage(pic,0,0);view.hidden=false;say("");count++;
  const now=performance.now();if(now-since>1000){live.textContent="Live "+Math.round(count*1000/(now-since))+" fps";count=0;since=now}}
 pic.close()}
// Three of these take turns, so the next picture is already on its way while one is arriving.
async function lane(){for(;;){
 if(document.hidden){await sleep(300);continue}
 const stop=new AbortController(),timer=setTimeout(()=>stop.abort(),9000);
 try{const r=await fetch("frame?v="+me+"&s="+size+(smooth?"&smooth=1":""),{cache:"no-store",signal:stop.signal});
  if(r.ok){const t=performance.now(),blob=await r.blob();judge(performance.now()-t);
   await draw(blob,+r.headers.get("X-Frame"))}
  else{say(r.status==503?await r.text():"This link no longer works. Scan the QR code again.");await sleep(1500)}
 }catch(e){say("No connection to the PC. Trying again...");await sleep(1000)}
 clearTimeout(timer)}}
for(let i=0;i<3;i++)lane();</script></body></html>""".encode()


def load_token() -> str:
    try:
        token = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))["token"]
        if isinstance(token, str) and len(token) >= 20:
            return token
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return new_token()


def new_token() -> str:
    token = secrets.token_urlsafe(18)
    SETTINGS_PATH.write_text(json.dumps({"token": token}), encoding="utf-8")
    return token


def addresses() -> tuple[str | None, str | None]:
    """(home network address, Tailscale address) of this PC; None for what it doesn't have."""
    found = []
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))      # sends nothing: only asks which way traffic would go
        found.append(probe.getsockname()[0])
    except OSError:
        pass
    finally:
        probe.close()
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    ips = [ipaddress.ip_address(a) for a in found]
    home = next((str(i) for i in ips if i.is_private and not i.is_loopback and not i.is_link_local
                 and i not in TAILSCALE), None)
    return home, next((str(i) for i in ips if i in TAILSCALE), None)


def qr_picture(text: str, size: int = 200) -> np.ndarray:
    code = cv2.QRCodeEncoder_create().encode(text)
    code = cv2.copyMakeBorder(code, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    scale = max(1, size // code.shape[0])
    return cv2.resize(code, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def read_qr(photo: bytes) -> str:
    """The text of the QR code in a photo, or "" if there is none."""
    with Image.open(io.BytesIO(photo), formats=("JPEG", "PNG")) as head:
        if head.width * head.height > 20_000_000:              # checked before it is unpacked
            raise ValueError("photo too large")
    picture = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise ValueError("not a photo")
    longest = max(picture.shape)
    for size in (longest, 1200, 800, 500):
        if size > longest:
            continue
        small = cv2.resize(picture, None, fx=size / longest, fy=size / longest,
                           interpolation=cv2.INTER_AREA)
        small = cv2.copyMakeBorder(small, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
        for image in (small, cv2.createCLAHE(3, (8, 8)).apply(small)):
            for detector in (cv2.QRCodeDetectorAruco(), cv2.QRCodeDetector()):
                try:
                    _, texts, _, _ = detector.detectAndDecodeMulti(image)
                except cv2.error:            # odd shapes in the photo can trip the detector
                    continue
                text = next((t for t in texts if t), "")
                if text:
                    return text
    return ""


class PhoneServer:
    """Serves the page. Roblox is only captured while somebody is watching."""

    IDLE_AFTER = 3.0                         # seconds without a request before capturing stops

    def __init__(self, cfg: Config, grab, token: str, host: str = "0.0.0.0", close_camera=None):
        self.cfg, self.grab, self.token = cfg, grab, token
        self._close_camera = close_camera
        self._cond = threading.Condition()
        self._frames: dict[int, bytes] = {}  # the newest picture, by size
        self._number = 0
        self._given: dict[str, int] = {}     # the last picture each page was sent
        self._due: dict[str, float] = {}     # when a page away from home may get its next one
        self._sizes: dict[int, float] = {}   # when each size was last asked for
        self._problem = ""
        self._stop = False
        self._asked = -1e9                   # when a picture was last asked for
        self._viewers: dict[str, float] = {}
        self._slots = threading.BoundedSemaphore(MAX_WAITING)
        self._reading = threading.BoundedSemaphore(2)          # photos read at once
        self.http = self._listen(host)
        self.port = self.http.server_address[1]
        for name, target in (("phone-web", self.http.serve_forever), ("phone-camera", self._capture)):
            threading.Thread(target=target, daemon=True, name=name).start()

    def _listen(self, host: str) -> ThreadingHTTPServer:
        phone = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version, sys_version = "phone", ""
            timeout = 20
            disable_nagle_algorithm = True   # send at once: waiting halves the picture rate
            wbufsize = -1                    # headers and picture leave together

            def do_GET(self):
                phone._answer(self)

            def do_POST(self):
                phone._scan(self)

            def log_message(self, *args):    # would print the secret link
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 32
            allow_reuse_address = False      # on Windows it would let two programs share a port

            def handle_error(self, request, client_address):
                pass                         # a phone that left mid-picture is normal

        for port in range(self.cfg.phone_port, self.cfg.phone_port + 10):
            try:
                return Server((host, port), Handler)
            except OSError as exc:
                error = exc
        raise RuntimeError(f"Could not open a port for the phone page: {error}")

    def link(self, address: str) -> str:
        return f"http://{address}:{self.port}/{self.token}/"

    def viewers(self) -> int:
        now = time.monotonic()
        with self._cond:
            self._viewers = {a: t for a, t in self._viewers.items() if now - t < self.IDLE_AFTER + 7}
            return len(self._viewers)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self.http.shutdown()
        self.http.server_close()

    # ---------------------------------------------------------------- web requests
    def _answer(self, request: BaseHTTPRequestHandler) -> None:
        path, _, query = request.path.partition("?")
        token, _, name = path.lstrip("/").partition("/")
        if self._stop or not hmac.compare_digest(token.encode(), self.token.encode()) \
                or name not in ("", "frame"):
            self._send(request, 404, b"Not found", "text/plain")
        elif name == "":
            self._send(request, 200, PAGE, "text/html; charset=utf-8")
        elif not self._slots.acquire(blocking=False):
            self._send(request, 503, b"Too many people are watching", "text/plain")
        else:
            try:
                asked = parse_qs(query[:100])
                size = asked.get("s", ["1"])[0]
                frame, number, problem = self._next(
                    asked.get("v", [""])[0][:16], int(size) if size in ("0", "1", "2", "3") else 1,
                    request.client_address[0], asked.get("smooth") == ["1"])
            finally:
                self._slots.release()
            if frame is None:
                self._send(request, 503, (problem or "Waiting for Roblox...").encode(),
                           "text/plain; charset=utf-8")
            else:
                self._send(request, 200, frame, "image/jpeg", {"X-Frame": str(number)})

    def _scan(self, request: BaseHTTPRequestHandler) -> None:
        """Read the QR code in a photo sent by the page. The photo is never written to disk."""
        length = request.headers.get("Content-Length", "")
        size = int(length) if length.isascii() and length.isdigit() and len(length) < 12 else 0
        allowed = not self._stop and hmac.compare_digest(
            request.path.encode(), f"/{self.token}/scan".encode())
        if not 0 < size <= (MAX_PHOTO if allowed else 10_000):
            request.close_connection = length not in ("", "0")  # what was sent is not read, so nothing can follow it
            status = 413 if allowed else 404
            return self._send(request, status, b"Photo too large" if allowed else b"Not found", "text/plain")
        photo = request.rfile.read(size)
        if not allowed:
            return self._send(request, 404, b"Not found", "text/plain")
        if not self._reading.acquire(blocking=False):
            return self._send(request, 503, b"Busy", "text/plain")
        try:
            text = read_qr(photo)
        except Exception:                    # not a picture, or a broken one
            return self._send(request, 400, b"Not a photo", "text/plain")
        finally:
            self._reading.release()
        self._send(request, 200, json.dumps({"text": text[:4000]}).encode(), "application/json")

    @staticmethod
    def _send(request, status: int, body: bytes, kind: str, extra: dict | None = None) -> None:
        request.send_response(status)
        for key, value in {"Content-Type": kind, "Content-Length": str(len(body)),
                           "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                           "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                           **(extra or {})}.items():
            request.send_header(key, value)
        request.end_headers()
        request.wfile.write(body)
        request.wfile.flush()

    def _next(self, page: str, size: int, viewer: str, smooth: bool = False) -> tuple[bytes | None, int, str]:
        """Wait for the next picture this page has not been sent yet."""
        def ready():
            return self._stop or self._problem or (
                size in self._frames and self._number > self._given.get(page, 0))

        away = ipaddress.ip_address(viewer) in TAILSCALE
        if away:
            size = AWAY[size]
            with self._cond:                 # each request takes its turn: fewer pictures, less data
                due = max(time.monotonic(), self._due.get(page, 0))
                if page not in self._due and len(self._due) >= 50:
                    self._due.clear()
                self._due[page] = due + 1 / (self.cfg.phone_max_fps if smooth else self.cfg.phone_away_fps)
                self._asked = self._viewers[viewer] = self._sizes[size] = time.monotonic()
            time.sleep(min(1.0, max(0.0, due - time.monotonic())))
        with self._cond:
            now = time.monotonic()
            if now - self._asked > self.IDLE_AFTER:
                self._frames, self._problem = {}, ""           # left over from the last visit
            self._asked = self._viewers[viewer] = self._sizes[size] = now
            self._cond.notify_all()
            self._cond.wait_for(ready, timeout=5)
            self._asked = self._sizes[size] = time.monotonic()
            if self._problem or not ready() or self._stop:
                return None, self._number, self._problem
            if page not in self._given and len(self._given) >= 50:
                self._given.clear()          # pages long gone; at worst one picture comes twice
            self._given[page] = self._number
            return self._frames[size], self._number, ""

    # -------------------------------------------------------------------- capturing
    def _shrink(self, picture: np.ndarray, sizes: list[int]) -> dict[int, bytes]:
        h, w = picture.shape[:2]
        if picture.shape[2] == 4:
            picture = cv2.cvtColor(picture, cv2.COLOR_BGRA2BGR)
        frames = {}
        for size in sizes:
            share, quality = SIZES[size]
            width = min(w, round(self.cfg.phone_width * share))
            small = picture if width == w else cv2.resize(picture, (width, round(h * width / w)),
                                                          interpolation=cv2.INTER_AREA)
            frames[size] = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        return frames

    def _capture(self) -> None:
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(
                        lambda: self._stop or time.monotonic() - self._asked < self.IDLE_AFTER)
                    if self._stop:
                        return
                    now = time.monotonic()
                    sizes = [s for s, t in self._sizes.items() if now - t < self.IDLE_AFTER]
                frames, problem = {}, ""
                try:
                    frames = self._shrink(self.grab(), sizes)
                except Exception as exc:     # e.g. Roblox closed or minimised: tell the phone
                    problem = str(exc) or type(exc).__name__
                with self._cond:
                    self._problem = problem
                    if frames:
                        self._frames, self._number = frames, self._number + 1
                    self._cond.notify_all()
                time.sleep(1 if problem else max(
                    0.001, 1 / self.cfg.phone_max_fps - (time.monotonic() - now)))
        finally:
            if self._close_camera:
                self._close_camera()
