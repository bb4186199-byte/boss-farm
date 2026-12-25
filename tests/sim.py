"""A fake Anime Champions X: draws screens, reacts to keys and clicks, has its own clock."""
import cv2
import numpy as np

W, H = 1280, 720
CIRCLE = 3.6                                   # screen widths in a full turn
_rng = np.random.default_rng(1)
PANORAMA = cv2.resize(_rng.integers(50, 130, (6, 40, 3), np.uint8), (int(W * CIRCLE), H),
                      interpolation=cv2.INTER_CUBIC)


class SimGame:
    def __init__(self, **faults):
        self.t = 0.0
        self.faults = faults
        self.state = "lobby"
        self.keys, self.clicks, self.wins = [], [], 0
        self.has_focus, self.blocked = True, False
        self.held = {}
        self.on_tick = None
        self._lobby()

    def _lobby(self):
        self.state, self.warped = "lobby", False
        self.angle, self.dist = self.faults.get("angle", 0.55), 10.0      # portal bearing (screen widths) and distance

    # --- interface used by Engine
    def now(self): return self.t

    def sleep(self, s):
        s = max(s, 0.001)
        self.t += s
        if self.on_tick:
            self.on_tick(self)
        if not self.faults.get("no_arrows"):
            if "right" in self.held: self._turn(s * 0.9)
            if "left" in self.held: self._turn(-s * 0.9)
        if "w" in self.held and self.state == "lobby" and self.warped:
            if not self.faults.get("wall") or "space" in self.keys:
                self.dist = max(1.0, self.dist - s * 4)
        if self.state == "loading" and self.t > self.until:
            self.state, self.hp = "arena", 1254.0
            self.auto = not self.faults.get("auto_off")
            self.fight_start = self.t
            self.boss_dist = self.faults.get("boss_dist", 0)
        if self.state == "arena":
            if "w" in self.held: self.boss_dist -= s * 4
            if self.auto and self.boss_dist <= 2: self.hp -= s * 60
            if self.faults.get("die_once") and self.t - self.fight_start > 8:
                self.faults["die_once"] = False
                self.state, self.until = "dead", self.t + 5
            elif self.hp <= 0:
                self.wins += 1
                self.state, self.until = "victory", self.t + 2
                bearing, away = self.faults.get("chest", (0, 20))
                self.chest = [away * np.sin(np.radians(bearing)), away * np.cos(np.radians(bearing))]
                self.moved_early = False
        if self.state == "victory" and self.t > self.until: self.state, self.until = "quiet", self.t + 8
        if self.state == "quiet" and self.t > self.until: self.state = "chest"
        if self.state in ("victory", "quiet", "chest") and "w" in self.held:
            self.chest[1] -= s * 16                    # studs, in camera directions
            if self.state != "chest": self.moved_early = True
        if self.state == "dead" and self.t > self.until:
            self._lobby()

    def rect(self): return 0, 0, W, H
    def focused(self): return self.has_focus
    def focus(self): pass
    def block_input(self, b): self.blocked = b; self.held.clear() if b else None
    def release_all(self): self.held.clear()

    def key_down(self, k):
        assert not self.blocked and self.has_focus, "input sent while blocked/unfocused"
        self.keys.append(k)
        self.held[k] = True
        if k == "e" and self.state == "lobby" and self.warped and self.dist < 3:
            self.state = "menu"
        if k == "e" and self.state == "chest" and np.hypot(*self.chest) < 7: self.state = "reward"
        if k == "t" and self.state == "arena": self.auto = not self.auto

    def _turn(self, widths):
        self.angle = (self.angle - widths + CIRCLE / 2) % CIRCLE - CIRCLE / 2

    def drag_camera(self, pixels):
        assert not self.blocked and self.has_focus, "input sent while blocked/unfocused"
        if not self.faults.get("no_drag"):
            self._turn(pixels / 280 * self.faults.get("sensitivity", 1))
            if self.state in ("quiet", "chest"):
                a = np.radians(pixels / 280 * 102 * self.faults.get("overturn", 1))
                x, z = self.chest
                self.chest = [x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)]

    def key_up(self, k): self.held.pop(k, None)

    def click(self, x, y):
        assert not self.blocked and self.has_focus, "input sent while blocked/unfocused"
        self.clicks.append((self.state, x, y))
        inside = lambda l, t, r, b: l <= x <= r and t <= y <= b
        if self.state == "lobby" and not self.warped and inside(850, 280, 1010, 350):
            if self.faults.get("miss_click"): self.faults["miss_click"] = False
            else: self.warped = True
        elif self.state == "menu" and inside(520, 380, 800, 460):
            self.state, self.until = "loading", self.t + 4
        elif self.state == "reward":
            self.state = "results"
        elif self.state == "results" and 570 <= y <= 650:
            self.left_by = "return" if x < 560 else "next_world"
            self._lobby()

    # --- rendering
    def _arrows(self, f):
        """The trail as the game draws it: flat arrows at head height, towards the chest."""
        x, z = self.chest
        away = np.hypot(x, z)
        ux, uz = x / away, z / away
        focal, tilt = W / 2 / 1.244, np.radians(18)

        def project(px, pz):
            depth = 14 + pz * np.cos(tilt)
            return (W / 2 + px * focal / depth, H * 0.46 - pz * np.sin(tilt) * focal / depth, depth)
        # The see-through blue ribbon the arrows lie on.
        tint = f.copy()
        for d in np.arange(1.5, away - 1, 1.0):
            piece = [project(ux * (d + a) - uz * b, uz * (d + a) + ux * b)
                     for a, b in ((0, 0.8), (1, 0.8), (1, -0.8), (0, -0.8))]
            if min(p[2] for p in piece) > 1.5:
                cv2.fillPoly(tint, [np.int32([p[:2] for p in piece])], (255, 200, 140))
        cv2.addWeighted(tint, 0.7, f, 0.3, 0, f)
        if self.faults.get("sparkles") and int(self.t / 1.5) % 2:     # an effect that looks like arrows
            for x0, y0, r in ((1095, 526, 14), (1249, 640, 24), (1344, 740, 34)):
                x0, y0, r = x0 * W / 1920, y0 * H / 1057, r * W / 1920
                turn = np.radians(45)
                shape = [(1.3, 0), (-0.7, 1), (-0.1, 0), (-0.7, -1)]
                cv2.fillPoly(f, [np.int32([(x0 + r * (a * np.cos(turn) - b * np.sin(turn)),
                                            y0 + r * (a * np.sin(turn) + b * np.cos(turn)))
                                           for a, b in shape])], (255, 250, 245), cv2.LINE_AA)
            return
        for d in np.arange(2.5, away - 1, 4.0):
            shape = [(1.3, 0), (-0.7, 1), (-0.1, 0), (-0.7, -1)]        # (along, across)
            pts = [project(ux * (d + a) - uz * b, uz * (d + a) + ux * b) for a, b in shape]
            if d < 3: pts = [tuple(np.mean(pts, 0) + (np.array(p) - np.mean(pts, 0)) * 0.4) for p in pts]
            if min(p[2] for p in pts) > 2:
                cv2.fillPoly(f, [np.int32([p[:2] for p in pts])], (255, 250, 245), cv2.LINE_AA)

    def grab(self):
        self.sleep(0.03)
        shift = int(self.angle * W + self.dist * 40)          # scenery that moves with the camera
        f = np.roll(PANORAMA, shift, axis=1)[:, :W].copy()
        if self.state in ("victory", "quiet", "chest"): f = f // 2      # the real arena is dark
        elif self.warped: f = 255 - f
        def text(s, x, y, size=1.2, col=(255, 255, 255)):
            cv2.putText(f, s, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, size, (0, 0, 0), 7, cv2.LINE_AA)
            cv2.putText(f, s, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, size, col, 2, cv2.LINE_AA)
        text("Player1: boss anyone?", 20, 120, 0.7)          # chat: must be ignored
        text("Defeat Galactic Emperor", 850, 180, 0.7)       # quest: must not read as DEFEAT
        if self.faults.get("shop"): text("BUY", 600, 650)
        if self.state == "lobby" and not self.warped:
            text("BOSS", 870, 335, 1.5, (80, 80, 255))
            if "icon" in self.faults:
                i = self.faults["icon"]
                f[300:300 + i.shape[0], 830 + 90:830 + 90 + i.shape[1]] = i
        elif self.state == "lobby":
            x = W / 2 + self.angle * W
            size = 0.9 + 8 / max(self.dist, 1) * 0.25
            if "portal" in self.faults:         # the real arch, unlabelled, growing as we approach
                p = cv2.resize(self.faults["portal"], None, fx=5 / self.dist, fy=5 / self.dist)
                x0, y0 = int(x - p.shape[1] / 2), 300 - p.shape[0] // 2
                l, t, r, b = max(0, x0), max(0, y0), min(W, x0 + p.shape[1]), min(H, y0 + p.shape[0])
                if r > l and b > t: f[t:b, l:r] = p[t - y0:b - y0, l - x0:r - x0]
            elif -100 < x < W - 100: text("BOSS GATE", x - 100 * size, 340, size)
        elif self.state == "menu":
            cv2.rectangle(f, (520, 380), (800, 460), (60, 60, 60), -1)
            text("CHALLENGE", 545, 432)
        elif self.state == "loading":
            f[:] = 10
            text("Loading...", 550, 400)
        elif self.state == "arena":
            text("Boss", 600, 35, 0.9)
            if not self.faults.get("no_hp"): text(f"{max(1, int(self.hp)):,} / 1,254 HP", 460, 90)
        elif self.state == "dead":
            text("YOU DIED", 500, 350, 2)
        elif self.state == "victory":
            text("BOSS DEFEATED!", 400, 300, 1.8)
        elif self.state == "quiet":
            text("Boss", 600, 35, 0.9)
        elif self.state == "chest":
            self._arrows(f)
            text("Boss", 600, 35, 0.9)
            text("1/1", 760, 65, 0.8)
            text("OPEN THE CHEST", 460, 110, 1.1)
        elif self.state == "reward":
            text("Items Obtained", 520, 260, 1.1)
            text("Clck to continuem", 480, 600, 1.1)       # how it is usually read
        elif self.state == "results":
            text("Boss Defeated!", 200, 100)
            for x0, x1, s in ((230, 540, "Return"), (570, 1060, "Next World")):
                cv2.rectangle(f, (x0, 570), (x1, 650), (60, 60, 60), -1)
                text(s, x0 + 80, 622)
        if "button" in self.faults:             # the real Auto button; "on" colour is a guess
            b = self.faults["button"]
            on = self.state == "arena" and self.auto and not self.faults.get("same_look")
            f[640:640 + b.shape[0], 1000:1000 + b.shape[1]] = np.where(b > 90, (60, 230, 90), b) if on else b
        return f
