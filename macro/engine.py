"""The farming state machine.

Every stage returns the next stage only after seeing evidence on screen, and raises
StageFailed when that evidence doesn't arrive in time. Failures go to RECOVER, which
looks at the screen and rejoins the loop wherever the game actually is.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .config import Config
from .trail import Trail, find_trail
from .vision import (Box, Vision, find_line, find_word, frame_change, has_phrase,
                     parse_boss_hp)


VIEW_DEGREES = 102                           # how much one screen width shows


class Stage(Enum):
    SEARCH = "Searching for boss"
    NAVIGATE = "Moving to portal"
    INTERACT = "Opening challenge"
    WAIT_ARENA = "Loading arena"
    COMBAT = "Fighting boss"
    CHEST = "Opening the chest"
    RETURN = "Returning to boss area"
    RECOVER = "Recovering"


class StageFailed(Exception):
    """A stage could not be verified."""


class Stopped(Exception):
    """The user pressed stop."""


@dataclass
class Scan:
    frame: np.ndarray
    boxes: list[Box]


@dataclass
class Way:
    """What we know about the way to the chest between looks. Angles in degrees, right positive."""
    expected: float | None = None            # where the arrows should lead now
    turned: float = 0.0                      # the last turn, if nothing else has moved since
    lost: int = 0                            # looks in a row without arrows
    tried: bool = False                      # E was already held where we stand now


def apart(a: float, b: float) -> float:
    """How far angle a is from angle b, -180 to 180."""
    return (a - b + 180) % 360 - 180


class Engine:
    def __init__(self, cfg: Config, game, vision: Vision, emit=lambda kind, value: None):
        self.cfg, self.game, self.vision, self.emit = cfg, game, vision, emit
        self.completed = 0
        self.failures = 0
        self.stage = Stage.RECOVER
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._bad_targets: list[tuple[float, int, int]] = []
        self._auto_unreadable = False
        self._new_fight = False
        self._pictures = 0
        self._turn_mode: str | None = None    # "drag" or "keys" once one is seen working
        self._portal_turn = 0.0               # how far away the portal was last time
        self._turn_gain = 1.0                 # corrects for the camera sensitivity setting

    # ------------------------------------------------------- control (any thread)
    def stop(self) -> None:
        self._stop.set()
        self.game.block_input(True)

    def toggle_pause(self) -> bool:
        if self._paused.is_set():
            self._paused.clear()
            self.game.block_input(False)
        else:
            self._paused.set()
            self.game.block_input(True)
        return self._paused.is_set()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    # ---------------------------------------------------------------- main loop
    def run(self) -> None:
        handlers = {
            Stage.SEARCH: self.search, Stage.NAVIGATE: self.navigate,
            Stage.INTERACT: self.interact, Stage.WAIT_ARENA: self.wait_arena,
            Stage.COMBAT: self.combat, Stage.CHEST: self.open_chest,
            Stage.RETURN: self.return_to_area,
            Stage.RECOVER: self.recover}
        self.game.block_input(False)
        self.game.focus()
        try:
            while True:
                self.checkpoint()
                self.emit("stage", self.stage.value)
                try:
                    self.stage = handlers[self.stage]()
                except StageFailed as exc:
                    self.failures += 1
                    self.log("RETRY", f"{self.stage.value}: {exc} (failure {self.failures} in a row)")
                    self.stage = Stage.RECOVER
                finally:
                    self.game.release_all()
        except Stopped:
            pass
        finally:
            self.game.release_all()

    # ------------------------------------------------------------------ helpers
    def log(self, level: str, text: str) -> None:
        self.emit("log", (level, text))

    def detect(self, text: str) -> None:
        self.emit("detection", text)

    def checkpoint(self) -> None:
        """Raise if stopped; hold here while paused or while Roblox isn't usable."""
        lost_since = None
        while True:
            if self._stop.is_set():
                raise Stopped
            if self._paused.is_set():
                lost_since = None
                self._stop.wait(0.05)
                continue
            try:
                self.game.rect()
                problem = None if self.game.focused() else "Roblox is not the active window"
            except RuntimeError as exc:
                problem = str(exc)
            if problem is None:
                if lost_since is not None:
                    self.log("INFO", "Roblox is active again")
                return
            if lost_since is None:
                lost_since = self.game.now()
                self.game.release_all()
                self.log("WARN", f"{problem} - waiting, no input is being sent")
                self.detect(problem)
            elif self.cfg.refocus_after and self.game.now() - lost_since > self.cfg.refocus_after:
                self.game.focus()
            self.game.sleep(0.25)

    def sleep(self, seconds: float) -> None:
        end = self.game.now() + seconds
        while True:
            self.checkpoint()
            left = end - self.game.now()
            if left <= 0:
                return
            self.game.sleep(min(0.05, left))

    def scan(self, region: list | None = None, canvas: int | None = None) -> Scan:
        self.checkpoint()
        frame = self.game.grab()
        boxes = self.vision.read(frame, region, canvas)
        self.checkpoint()                    # OCR is slow: re-check before acting on it
        return Scan(frame, boxes)

    def middle(self) -> Scan:
        """Quick read of the middle of the screen, where prompts and windows appear."""
        return self.scan(self.cfg.middle_region, self.cfg.ocr_canvas_quick)

    def picture(self, name: str, scan: Scan) -> None:
        if self.cfg.snapshot_every and self._pictures < 40:
            self._pictures += 1
            self.emit("snapshot", (name, scan.frame))

    def hold(self, key: str, seconds: float) -> None:
        self.checkpoint()
        self.game.key_down(key)
        try:
            self.sleep(seconds)
        finally:
            self.game.key_up(key)

    def turn(self, amount: float) -> None:
        """Turn the view by about `amount` screen widths (positive = right)."""
        def do(mode):
            self.checkpoint()
            if mode == "drag":
                pixels = amount * self.cfg.drag_pixels * self._turn_gain
                self.game.drag_camera(int(max(-400, min(400, pixels))))
            else:
                self.hold("right" if amount > 0 else "left",
                          min(self.cfg.turn_pulse_max, max(0.04, abs(amount) * 0.7)))
        if self._turn_mode or abs(amount) < 0.15:     # too small a turn to judge by
            return do(self._turn_mode or "drag")
        first = self.game.grab()
        self.sleep(0.25)
        idle = frame_change(first, self.game.grab())  # movement that isn't the camera
        for mode in ("drag", "keys"):
            before = self.game.grab()
            do(mode)
            self.sleep(0.2)
            if frame_change(before, self.game.grab()) > max(6.0, 2.5 * idle):
                self._turn_mode = mode
                self.log("INFO", f"Camera turns with {'the mouse' if mode == 'drag' else 'arrow keys'}")
                return
        self.log("RETRY", "The camera did not turn - will try again")

    def look_for_portal(self) -> bool:
        """Turn a full circle, checking for the portal or its name sign after each step.

        The warp always puts us in the same spot, so first turn straight to where the portal
        was last time."""
        turned, seen = 0.0, []
        for amount in [self._portal_turn] * bool(self._portal_turn) + \
                [self.cfg.look_step] * self.cfg.look_steps:
            left = amount
            while abs(left) > 0.01:
                part = max(-1.2, min(1.2, left))
                self.turn(part)
                left -= part
            turned += amount
            self.sleep(0.12)
            frame = self.game.grab()
            if self.vision.find_portal(frame) or find_line(
                    self.vision.read(frame, self.cfg.middle_region, self.cfg.ocr_canvas),
                    self.cfg.portal_labels):
                full = 360 / VIEW_DEGREES
                turned = (turned + full / 2) % full - full / 2          # the short way round
                self._portal_turn = turned if abs(turned) >= 0.1 else 0.0
                return True
            seen.append(frame)
        self._portal_turn = 0.0
        for i, frame in enumerate(seen[:16]):    # to see afterwards what the portal looks like here
            self.emit("snapshot", (f"look_{i:02d}", frame))
        self.log("RETRY", "Looked all the way round without seeing a portal. If this world is new, "
                          "stop, face the portal and use Calibrate > Add portal")
        return False

    def tap(self, key: str) -> None:
        self.hold(key, 0.08)

    def blocked_word(self, scan: Scan) -> str | None:
        for word in self.cfg.forbidden_words:
            if find_word(scan.boxes, word):
                return word
        return None

    def guard(self, scan: Scan, strict: bool = True) -> None:
        """Refuse to act while a spending prompt is on screen. One read can miss a word, so
        clicks on menu text (strict) also take a second, sharper read first."""
        self.checkpoint()
        word = self.blocked_word(scan)
        if strict and not word:
            word = self.blocked_word(self.scan(self.cfg.safety_region))
        if word:
            raise StageFailed(f'"{word}" is on screen, so nothing was clicked')

    def click(self, box: Box, scan: Scan, strict: bool = True) -> None:
        self.guard(scan, strict)
        self.game.click(*box.center)

    def press_interact(self, scan: Scan) -> None:
        self.guard(scan, strict=False)
        self.tap(self.cfg.interact_key)

    def challenge(self, scan: Scan) -> Box | None:
        return next(iter(find_word(scan.boxes, self.cfg.challenge_word)), None)

    def read_hp(self, scan: Scan) -> tuple[float, float | None] | None:
        h, w = scan.frame.shape[:2]
        l, t, r, b = self.cfg.hp_region
        return parse_boss_hp([x for x in scan.boxes
                              if l * w <= x.center[0] <= r * w and t * h <= x.center[1] <= b * h])

    def in_arena(self, scan: Scan) -> bool:
        """The arena shows a "Boss" title at the top centre; the open world doesn't."""
        h, w = scan.frame.shape[:2]
        return any(find_line([b], [self.cfg.boss_word, *self.cfg.boss_misreads])
                   and b.center[1] < h * 0.07 and abs(b.center[0] - w / 2) < w * 0.05
                   for b in scan.boxes)

    # ------------------------------------------------------------ 1. find the boss
    def find_boss(self, scan: Scan) -> Box | None:
        now = self.game.now()
        self._bad_targets = [t for t in self._bad_targets if t[0] > now]
        labels = [find_line([b], self.cfg.portal_labels) for b in scan.boxes]
        icon = self.vision.match(scan.frame, "boss_icon")
        # Only a label on its own, and not the "Boss" title across the top of the arena.
        top = scan.frame.shape[0] * 0.07
        words = [b for b in scan.boxes if b.center[1] > top
                 and find_line([b], [self.cfg.boss_word, *self.cfg.boss_misreads])]
        for box in ([icon] if icon else []) + words:
            x, y = box.center
            if any(abs(x - bx) < 60 and abs(y - by) < 40 for _, bx, by in self._bad_targets):
                continue
            # "BOSS GATE" is the portal's own name tag: walk to it, don't click it.
            if any(l and l.x <= x <= l.x + l.w and l.y <= y <= l.y + l.h for l in labels):
                continue
            return box
        return None

    def quick_search(self) -> bool:
        """Find the portal, or the boss marker twice in one place, and act on it."""
        self.checkpoint()
        frame = self.game.grab()
        if self.vision.find_portal(frame):
            self.detect("Boss portal in view")
            return True
        first = self.vision.match(frame, "boss_icon")
        if not first:
            return False
        self.sleep(0.1)
        boss = self.vision.match(self.game.grab(), "boss_icon")
        if not boss or abs(boss.x - first.x) > 40 or abs(boss.y - first.y) > 40 or any(
                abs(boss.center[0] - x) < 60 and abs(boss.center[1] - y) < 40
                for t, x, y in self._bad_targets if t > self.game.now()):
            return False
        # A window on top would hide the marker, so matching it means nothing covers it.
        self.detect(f"BOSS at {boss.center[0]}, {boss.center[1]} ({boss.conf:.0%})")
        for attempt in range(1, self.cfg.click_retries + 1):
            self.game.click(*boss.center)
            self.log("INFO", f"Clicked BOSS at {boss.center} (attempt {attempt})")
            end = self.game.now() + 1.8
            while self.game.now() < end:
                self.sleep(0.15)
                now = self.game.grab()
                marker = self.vision.match(now, "boss_icon")
                if frame_change(frame, now) > 12 or not marker:
                    self.settle()
                    return True
                boss = marker
        self.log("INFO", "Clicking the boss marker did not move us - walking to it instead")
        return True

    def settle(self, limit: float = 3.0) -> None:
        """Wait for a warp to finish: the picture stops changing."""
        end, calm, before = self.game.now() + limit, 0, self.game.grab()
        while calm < 2 and self.game.now() < end:
            self.sleep(0.12)
            now = self.game.grab()
            calm = calm + 1 if frame_change(before, now) < 5 else 0
            before = now

    def search(self) -> Stage:
        candidate, misses = None, 0
        while True:
            if self.quick_search():          # pictures only, no slow text reading
                return Stage.NAVIGATE
            scan = self.scan()
            if self.challenge(scan) and not self.blocked_word(scan):
                return Stage.INTERACT
            if find_line(scan.boxes, self.cfg.portal_labels) or self.vision.find_portal(scan.frame):
                self.detect("Boss portal in view")
                return Stage.NAVIGATE
            if find_line(scan.boxes, self.cfg.reconnect_texts):
                return Stage.RECOVER
            boss = self.find_boss(scan)
            if boss is None:
                candidate = None
                misses += 1
                self.detect("No BOSS text visible")
                if misses % self.cfg.scans_before_turn == 0:
                    self.turn(self.cfg.look_step)
                if misses % 30 == 0:
                    self.log("WARN", f"No boss after {misses} scans - still looking")
                    return Stage.RECOVER
                self.sleep(self.cfg.poll_interval)
                continue
            misses = 0
            self.detect(f"BOSS at {boss.center[0]}, {boss.center[1]} ({boss.conf:.0%})")
            # Two sightings in the same place before clicking anything.
            if candidate and abs(candidate.center[0] - boss.center[0]) < 40 \
                    and abs(candidate.center[1] - boss.center[1]) < 40:
                self.click_boss(boss, scan)
                return Stage.NAVIGATE
            candidate = boss
            self.sleep(self.cfg.poll_interval)

    def click_boss(self, boss: Box, scan: Scan) -> None:
        for attempt in range(1, self.cfg.click_retries + 1):
            before, gone = scan.frame, 0
            self.click(boss, scan)
            self.log("INFO", f"Clicked BOSS at {boss.center} (attempt {attempt})")
            deadline = self.game.now() + self.cfg.after_click_timeout / self.cfg.click_retries
            while self.game.now() < deadline:
                self.sleep(self.cfg.poll_interval)
                scan = self.scan()
                warp = find_line(scan.boxes, self.cfg.warp_labels)
                if warp:
                    self.click(warp, scan)
                    self.log("INFO", "Clicked the warp prompt")
                    self.sleep(1.0)
                    return
                if (self.challenge(scan) or find_line(scan.boxes, self.cfg.portal_labels)
                        or self.vision.find_portal(scan.frame)
                        or frame_change(before, scan.frame) > 12):
                    self.log("INFO", "Boss click confirmed: the screen responded")
                    return
                boss_now = self.find_boss(scan)
                gone = 0 if boss_now else gone + 1
                boss = boss_now or boss
                if gone >= 2:                # navigate() turns to find an off-screen portal
                    self.log("INFO", "Boss click confirmed: the marker is gone")
                    return
        self.log("INFO", "Clicking the boss marker did not move us - walking to it instead")

    # --------------------------------------------------------- 2. walk to the portal
    def portal_target(self, scan: Scan) -> Box | None:
        return (self.vision.find_portal(scan.frame)
                or find_line(scan.boxes, self.cfg.portal_labels)
                or self.find_boss(scan))

    def run_to_portal(self) -> bool:
        """Walk without stopping while the portal's picture is in view, steering as we go."""
        end, lost, seen = self.game.now() + 8, 0, False
        old_offset = turned = 0.0
        try:
            while lost < 2 and self.game.now() < end:
                self.checkpoint()
                frame = self.game.grab()
                portal = self.vision.find_portal(frame)
                if portal is None:
                    lost += 1
                    self.sleep(0.03)
                    continue
                offset = portal.center[0] / frame.shape[1] - 0.5
                if not seen:
                    self.log("INFO", f"Running to the portal ({offset:+.0%} from centre, "
                                     f"{portal.h}px tall, match {portal.conf:.0%})")
                self.detect(f"Portal {offset:+.0%} from centre")
                seen, lost = True, 0
                self.learn_turn(old_offset - offset, turned)
                old_offset, turned = offset, 0.0
                if portal.h > frame.shape[0] * 0.55:
                    break
                if abs(offset) > 0.04:
                    turned = offset * 0.8
                    self.turn(turned)
                if abs(offset) < 0.25:
                    self.game.key_down("w")
                else:
                    self.game.key_up("w")
                self.sleep(0.05)
        finally:
            self.game.key_up("w")
        return seen

    def learn_turn(self, moved: float, turned: float) -> None:
        """Correct the mouse distance by how far the last turn really went."""
        if abs(turned) > 0.08 and 0.2 < moved / turned < 5:
            self._turn_gain = min(5.0, max(0.1, self._turn_gain / (moved / turned) ** 0.5))

    def navigate(self) -> Stage:
        deadline = self.game.now() + self.cfg.navigate_timeout
        first_height, lost, stuck, walked = None, 0, 0, 0
        last_seen, turned, old_offset, seen_portal = None, 0.0, 0.0, False
        ran = False
        while self.game.now() < deadline:
            if not ran:
                ran = seen_portal = self.run_to_portal()
                walked += ran
            scan = self.middle()
            if self.challenge(scan):
                self.log("INFO", "Reached the portal: challenge prompt is visible")
                return Stage.INTERACT
            target = self.portal_target(scan)
            width = scan.frame.shape[1]

            if target is None:
                lost += 1
                self.detect("Portal not visible")
                # Up close the portal no longer fits on screen: keep going and try E.
                if walked and lost <= 5:
                    if self.probe(scan):
                        return Stage.INTERACT
                    self.hold("w", self.cfg.walk_pulse)
                    continue
                self.log("INFO", "Portal not in view - looking around")
                if self.look_for_portal():
                    ran = False              # run to it again
                else:
                    self.turn(self.cfg.look_step)     # text-only portals: the next scan reads it
                turned = 0.0
                continue
            if target.text == "boss_icon" and seen_portal:
                # The marker only comes back once we have left the portal. Clicking it warps
                # us to the right spot again, which beats walking back round.
                raise StageFailed("walked past the portal; using the marker to warp back")
            label = find_line([target], self.cfg.portal_labels) is not None
            seen_portal = seen_portal or label or target.text == "portal"
            lost, last_seen = 0, target.center
            first_height = first_height or target.h
            offset = target.center[0] / width - 0.5
            self.log("INFO", f"Heading for {target.text}: {offset:+.0%} from centre, "
                             f"{target.h}px tall, match {target.conf:.0%}")
            self.detect(f'Portal "{target.text}" {offset:+.0%} from centre')

            self.learn_turn(old_offset - offset, turned)
            old_offset, turned = offset, 0.0
            if abs(offset) > self.cfg.center_tolerance:
                turned = offset * 0.9
                self.turn(turned)
                if abs(offset) > 0.25:
                    continue                 # roughly face it before walking
            if label and self.probe(scan):   # the name tag only shows up close: try E first
                return Stage.INTERACT
            before = self.game.grab()
            self.hold("w", self.cfg.walk_pulse * (0.5 if label else 1))
            walked += 1
            moved = frame_change(before, self.game.grab()) > self.cfg.movement_threshold
            stuck = 0 if moved else stuck + 1

            close = target.h > min(first_height * 1.8, scan.frame.shape[0] * 0.6)
            if (stuck >= 2 or (close and not label)) and self.probe(scan):
                return Stage.INTERACT
            if stuck >= 2:
                self.log("RETRY", "Not moving - jumping and side-stepping")
                self.tap("space")
                self.hold("a" if (stuck // 2) % 2 else "d", 0.5)
        if last_seen:                        # don't chase the same dead end straight away
            self._bad_targets.append((self.game.now() + self.cfg.bad_target_cooldown, *last_seen))
        raise StageFailed(f"portal not reached in {self.cfg.navigate_timeout:.0f}s")

    def probe(self, scan: Scan) -> bool:
        """Press E and report whether the challenge option really appeared."""
        self.press_interact(scan)
        self.sleep(0.4)
        return self.challenge(self.middle()) is not None

    # -------------------------------------------------------- 3. E, then CHALLENGE
    def interact(self) -> Stage:
        for attempt in range(1, self.cfg.interact_retries * 2 + 1):
            scan = self.middle()
            option = self.challenge(scan)
            if option is None or attempt % 3 == 0:
                # Missing, or two clicks did nothing (it may be the E prompt's own text).
                self.press_interact(scan)
                self.log("INFO", "Pressed E, waiting for CHALLENGE")
                deadline = self.game.now() + self.cfg.challenge_timeout / 2
                option = None
                while option is None and self.game.now() < deadline:
                    self.sleep(0.3)
                    scan = self.middle()
                    option = self.challenge(scan)
                if option is None:
                    continue
            self.picture(f"gate_{attempt:02d}", scan)
            self.detect(f"CHALLENGE at {option.center[0]}, {option.center[1]}")
            self.click(option, scan)
            self.log("INFO", f"Clicked CHALLENGE (attempt {attempt})")
            for _ in range(2):               # the menu slides in, so a click can miss: retry soon
                self.sleep(0.6)
                if self.challenge(self.middle()) is None:
                    return Stage.WAIT_ARENA
        raise StageFailed("the CHALLENGE option never led anywhere")

    def wait_arena(self) -> Stage:
        deadline = self.game.now() + self.cfg.arena_timeout
        self._new_fight = True
        while self.game.now() < deadline:
            scan = self.scan(self.cfg.hp_region, self.cfg.ocr_canvas_quick)
            if self.fight_over(scan):        # a weak boss can die before we get here
                return self.boss_defeated("end of fight shown")
            if self.in_arena(scan) or self.read_hp(scan):
                self.log("INFO", "Arena loaded")
                return Stage.COMBAT
            self.detect("Waiting for the arena")
            self.sleep(self.cfg.poll_interval)
        raise StageFailed(f"no boss arena within {self.cfg.arena_timeout:.0f}s")

    # ------------------------------------------------------------------- 4. combat
    def combat(self) -> Stage:
        started = last_damage = last_note = self.game.now()
        warn_at = started + self.cfg.combat_warn_after
        next_snap, snaps = started, 0
        top = low = previous = 0.0
        missing_since = None
        missing = steps = presses = 0
        self._auto_unreadable = False
        if self._new_fight:
            self._new_fight = False
            self.keep_auto_on(Scan(self.game.grab(), []))
            if self.cfg.arena_walk > 0:
                self.log("INFO", f"Walking forward for {self.cfg.arena_walk:.1f}s")
                self.hold("w", self.cfg.arena_walk)
        for i in itertools.count(1):
            # The top strip shows the title, HP and end-of-fight banner. Read everything
            # only when that is gone, and now and then in case a window is open.
            scan = self.scan(self.cfg.hp_region, self.cfg.ocr_canvas_quick)
            hp = self.read_hp(scan)
            if i % 10 == 0 or not (self.in_arena(scan) or self.fight_over(scan)):
                scan = self.scan()
                hp = self.read_hp(scan) or hp
            now = self.game.now()
            fighting = hp is not None and hp[0] > 0
            arena = self.in_arena(scan)
            fraction = low / top if top else 1.0

            if self.cfg.snapshot_every and now >= next_snap and snaps < 12:
                self.emit("snapshot", (f"arena_{snaps:02d}", scan.frame))
                next_snap, snaps = now + self.cfg.snapshot_every, snaps + 1

            # Not while the arena title shows: quest text can contain the word "Defeat".
            if find_line(scan.boxes, self.cfg.death_texts) and not fighting and not arena:
                raise StageFailed("lost the fight")
            victory = self.fight_over(scan)
            if victory and not fighting:
                return self.boss_defeated(f'"{victory.text}" shown')
            ended = {} if fighting else self.end_buttons(scan)
            if "next_world" in ended:        # only offered after a win
                return self.boss_defeated("results window shown")
            if ended:
                raise StageFailed("the fight ended without a win")

            if fighting:
                missing, missing_since = 0, None
                top = max(top, hp[1] or hp[0])
                low = low or hp[0]
                # One low number may be a misread; two in a row are real damage.
                if hp[0] < low and previous and previous < low:
                    low, last_damage = max(hp[0], previous), now
                    steps = presses = 0
                previous = hp[0]
                self.detect(f"Boss HP {hp[0]:,.0f} / {top:,.0f} ({hp[0] / top:.0%})")
            elif arena:                      # HP is often unreadable; the title is enough
                missing, missing_since = 0, None
                self.detect("In the boss fight")
            else:
                missing += 1
                missing_since = now if missing_since is None else missing_since
                self.detect(f"Boss HP not visible (last {fraction:.0%})")
                if hp is not None and missing >= 2:
                    return self.boss_defeated("HP reached 0")
                if missing >= 3 and fraction <= self.cfg.low_hp_fraction:
                    return self.boss_defeated(f"HP bar gone at {fraction:.0%}")
                if missing >= 4 and (self.vision.find_portal(scan.frame) or self.find_boss(scan)):
                    raise StageFailed(f"back outside with boss HP last seen at {fraction:.0%}; "
                                      "not counted as a win")
                if now - missing_since > self.cfg.bar_missing_timeout:
                    raise StageFailed(f"HP bar vanished at {fraction:.0%} with no result "
                                      "screen; not counted as a win")

            if now - last_note > 10:
                last_note = now
                self.log("INFO", f"Boss HP {previous:,.0f} of {top:,.0f}" if fighting
                         else "Fighting" if arena else "Arena not visible")
            if now > warn_at:
                self.log("WARN", f"Fight has lasted {(now - started) / 60:.0f} min - staying in")
                warn_at = now + self.cfg.combat_warn_after

            if missing >= 2:                 # result or loading screen: watch, don't wander
                self.sleep(self.cfg.poll_interval)
                continue
            readable = self.keep_auto_on(scan)
            idle = now - last_damage
            if not readable and idle > self.cfg.no_damage_timeout * (presses + 1):
                presses += 1
                self.log("RETRY", f"No damage for {idle:.0f}s - pressing "
                                  f"{self.cfg.auto_attack_key.upper()} (Auto Attack)")
                self.tap(self.cfg.auto_attack_key)
            in_range = last_damage > started     # already hitting it: hold position longer
            if not self.cfg.walk_to_boss:
                self.sleep(self.cfg.poll_interval)
            elif idle > self.cfg.approach_after * (4 if in_range else 1):
                steps += 1
                self.approach_boss(scan, steps)
            else:
                self.sleep(self.cfg.poll_interval)

    def keep_auto_on(self, scan: Scan) -> bool:
        """Turn Auto Attack on if its button is grey. False = can't tell from the button."""
        ability = self.vision.match(scan.frame, "auto_ability_off")
        if ability:
            scan = self.scan()               # full read, so the spending guard sees everything
            if not self.blocked_word(scan):
                self.log("INFO", "An Auto Ability is off - turning it on")
                self.click(ability, scan)
        state = self.vision.auto_attack(scan.frame)
        if state is None or self._auto_unreadable:
            return False
        if state is False:
            self.log("INFO", f"Auto Attack is off - pressing {self.cfg.auto_attack_key.upper()}")
            self.tap(self.cfg.auto_attack_key)
            self.sleep(0.5)
            if self.vision.auto_attack(self.game.grab()) is False:
                # Pressing again could switch it back off, so go by boss damage instead.
                self._auto_unreadable = True
                self.log("WARN", "The Auto button did not change - going by boss HP from now on")
                return False
            self.log("INFO", "Auto Attack is on")
        return True

    def approach_boss(self, scan: Scan, steps: int) -> None:
        """One step towards the boss: steer by its marker if visible, else straight ahead."""
        if steps == 1:
            self.log("INFO", "No damage yet - walking to the boss")
        marker = self.vision.match(scan.frame, "boss_icon")
        if marker:
            offset = marker.center[0] / scan.frame.shape[1] - 0.5
            if abs(offset) > self.cfg.center_tolerance:
                self.turn(offset * 0.9)
        elif steps % (self.cfg.approach_steps + 1) == 0:
            self.log("RETRY", "Still no damage - turning to look for the boss")
            self.turn(self.cfg.look_step)
        before = self.game.grab()
        self.hold("w", self.cfg.approach_pulse)
        if frame_change(before, self.game.grab()) <= self.cfg.movement_threshold:
            self.tap("space")
            self.hold("a" if steps % 2 else "d", 0.4)

    # --------------------------------------------------------------- 5. completion
    def boss_defeated(self, evidence: str) -> Stage:
        self.completed += 1
        self.failures = 0
        self.emit("completed", self.completed)
        self.log("WIN", f"Boss defeated ({evidence}). Total: {self.completed}")
        return Stage.CHEST

    def fight_over(self, scan: Scan) -> Box | None:
        return find_line(scan.boxes, self.cfg.victory_texts + self.cfg.chest_texts)

    def end_buttons(self, scan: Scan) -> dict[str, Box]:
        """The Return / Next World buttons of the results window, whichever are shown."""
        low = [b for b in scan.boxes if b.center[1] > scan.frame.shape[0] * 0.5]
        found = {}
        for name, phrase in (("return", "RETURN"), ("next_world", "NEXT WORLD")):
            box = next((b for b in low if has_phrase(b, phrase)
                        or find_line([b], [phrase])), None)
            if box:
                found[name] = box
        return found

    def open_chest(self) -> Stage:
        """Wait for the chest, follow the arrows to it, open it, then leave by the chosen button."""
        started = self.game.now()
        deadline = started + self.cfg.chest_appear_timeout + self.cfg.chest_timeout
        pictures = outside = 0
        way = Way()
        ready = opened = False
        gone: float | None = None
        self.log("INFO", "Waiting here for the chest to appear")
        while self.game.now() < deadline:
            scan = self.middle()
            if self.end_buttons(scan):
                return self.leave_arena()
            if find_line(scan.boxes, self.cfg.continue_texts + self.cfg.reward_texts):
                self.log("INFO", "Chest opened - clicking to continue")
                opened = True
                h, w = scan.frame.shape[:2]
                self.game.click(w // 2, h // 2)
                self.sleep(0.3)
                continue
            if opened:                       # reward animation: just wait for the buttons
                self.sleep(self.cfg.poll_interval)
                continue
            outside = 0 if self.in_arena(scan) or not self.vision.find_portal(scan.frame) \
                else outside + 1
            if outside >= 3:
                self.log("INFO", "Already back outside")
                return Stage.RETURN
            if not ready:                    # the chest and arrows come well after the kill
                ready = bool(find_line(scan.boxes, self.cfg.chest_texts))
                if not ready and self.game.now() - started < self.cfg.chest_appear_timeout:
                    self.detect("Waiting for the chest to appear")
                    self.sleep(self.cfg.poll_interval)
                    continue
                self.log("INFO", "Following the arrows to the chest")
                deadline = self.game.now() + self.cfg.chest_timeout
            if find_line(scan.boxes, self.cfg.chest_texts):
                gone = None
            else:                            # the task disappears the moment the chest opens
                gone = self.game.now() if gone is None else gone
                if self.game.now() - gone < 3:
                    self.detect("Chest opening")
                    self.sleep(0.05)
                    continue
            self.picture(f"chest_{pictures:02d}", scan)
            pictures += 1
            if find_line(scan.boxes, self.cfg.open_texts):
                self.log("INFO", "At the chest - opening it")
                self.hold(self.cfg.interact_key, self.cfg.chest_hold)
                continue
            self.follow_arrows(scan, way)
        # The button on the left opens the same results window without the chest.
        self.log("RETRY", "Could not open the chest - using the Results button instead")
        frame = self.game.grab()
        button = find_line(self.vision.read(frame, masked=False), ["RESULTS"])
        if button:
            self.checkpoint()
            self.game.click(*button.center)
            self.sleep(1.5)
            if self.end_buttons(self.scan()):
                return self.leave_arena()
        raise StageFailed("could not open the chest or the results window")

    def see_trail(self, frame: np.ndarray, expected: float | None) -> Trail | None:
        """Find the arrows. Champions move and arrows don't, so look again when they are hidden
        or suddenly point somewhere else than where we were going."""
        trail = find_trail(frame)
        for _ in range(2):
            if trail and (expected is None or abs(apart(trail.angle, expected)) <= 60):
                return trail
            self.sleep(0.12)
            again = find_trail(self.game.grab())
            if trail and again and abs(apart(trail.angle, again.angle)) <= 30:
                return again                 # it really leads there, e.g. we walked past the chest
            trail = again
        return trail if trail and (
            expected is None or abs(apart(trail.angle, expected)) <= 60) else None

    def follow_arrows(self, scan: Scan, way: Way) -> None:
        """One step along the arrow trail."""
        trail = self.see_trail(scan.frame, way.expected)
        if trail is None:
            way.lost += 1
            self.detect("Arrows not visible")
            facing = way.expected is not None and abs(way.expected) < 30
            if not way.tried:                # next to the chest the trail is too short to see
                self.try_chest(way)
            elif facing and way.lost <= 5 or way.lost % 4 == 0:
                self.hold("w", self.cfg.chest_step)            # keep going the way they led
                self.try_chest(way)
            else:
                self.turn(0.35)              # something may be covering the arrows
                self.sleep(0.1)
                way.expected = None
            return
        angle, way.lost = trail.angle, 0
        if way.turned and way.expected is not None:            # how far did that turn really go?
            went = way.turned + apart(way.expected, angle)
            self.learn_turn(went / VIEW_DEGREES, way.turned / VIEW_DEGREES)
        self.log("INFO", f"Arrows lead {abs(angle):.0f} degrees "
                         f"{'right' if angle > 0 else 'left'} ({len(trail.arrows)} seen)")
        self.detect(f"Following the arrows ({angle:+.0f} degrees)")
        way.turned = 0.0
        if abs(angle) > 12:
            way.turned = max(-120.0, min(120.0, angle))
            self.turn(way.turned / VIEW_DEGREES)
            self.sleep(0.1)
        way.expected = angle - way.turned
        if abs(angle) < 45:
            way.turned = 0.0                 # walking changes the angle too: nothing to learn
            if len(trail.arrows) >= 5:       # still far away
                self.hold("w", self.cfg.chest_step * 2)
                way.tried = False
            else:
                self.hold("w", self.cfg.chest_step)
                self.try_chest(way)

    def try_chest(self, way: Way) -> None:
        self.hold(self.cfg.interact_key, self.cfg.chest_hold)
        way.tried = True

    def leave_arena(self) -> Stage:
        """Press Return or Next World and check that the window really closed."""
        for attempt in range(1, self.cfg.click_retries + 1):
            scan = self.middle()
            buttons = self.end_buttons(scan)
            if not buttons:
                return Stage.RETURN
            choice = self.cfg.after_boss
            if choice not in buttons:
                if attempt == 1:
                    self.sleep(1.5)          # it may still be appearing
                    continue
                choice = next(iter(buttons))
                self.log("WARN", "The chosen button is not there")
            self.log("INFO", f"Pressing {'Return' if choice == 'return' else 'Next World'}")
            self.click(buttons[choice], scan, strict=False)
            self.sleep(1.2)
        if not self.end_buttons(self.middle()):
            return Stage.RETURN
        raise StageFailed("the results window did not close")

    def return_to_area(self) -> Stage:
        deadline = self.game.now() + self.cfg.return_timeout
        clear = 0
        while self.game.now() < deadline:
            frame = self.game.grab()         # pictures first: much quicker than reading
            if self.vision.find_portal(frame) or self.vision.match(frame, "boss_icon"):
                self.log("INFO", "Back at the boss area")
                return Stage.SEARCH
            scan = self.scan()
            if self.end_buttons(scan):
                return self.leave_arena()
            if self.fight_over(scan):        # still inside with the chest unopened
                return Stage.CHEST
            if self.in_arena(scan):
                return Stage.COMBAT
            if self.clear_menus(scan):
                clear = 0
                self.sleep(1.0)
                continue
            # A result screen may still be up: only the lobby shows these.
            if not find_line(scan.boxes, self.cfg.victory_texts) and (
                    self.find_boss(scan) or self.challenge(scan)
                    or find_line(scan.boxes, self.cfg.portal_labels)
                    or self.vision.find_portal(scan.frame)):
                clear += 1
                if clear >= 2:
                    self.log("INFO", "Back at the boss area")
                    return Stage.SEARCH
            else:
                clear = 0
            self.detect("Waiting for the boss area")
            self.sleep(self.cfg.poll_interval)
        raise StageFailed("boss area not seen after the fight")

    def clear_menus(self, scan: Scan) -> bool:
        """Deal with one result/reward/disconnect prompt. True if it acted."""
        if self.blocked_word(scan):
            return False
        for texts in (self.cfg.reconnect_texts, self.cfg.dismiss_texts):
            button = find_line(scan.boxes, texts)
            if button:
                self.log("INFO", f'Clicking "{button.text}"')
                self.click(button, scan)
                return True
        return False

    # ----------------------------------------------------------------- 6. recovery
    def recover(self) -> Stage:
        """Work out where the game is from the screen alone. Also the start-up stage."""
        scan = self.scan()
        if self.end_buttons(scan) or find_line(
                scan.boxes, self.cfg.chest_texts + self.cfg.continue_texts):
            self.log("INFO", "A fight has just ended - finishing up")
            return Stage.CHEST
        if self.in_arena(scan):
            self.log("INFO", "Already in a boss fight - continuing it")
            return Stage.COMBAT
        word = self.blocked_word(scan)
        if word:
            self.log("WARN", f'A "{word}" prompt is open. The macro will not touch it - '
                             "please close it")
            self.detect(f'Waiting: "{word}" on screen')
            self.sleep(5.0)
            return Stage.RECOVER
        if self.clear_menus(scan):
            self.sleep(3.0)
            return Stage.RECOVER
        if self.failures and self.failures % self.cfg.failures_before_reset == 0:
            self.failures += 1               # one reset per streak step
            if self.cfg.reset_character_when_stuck:
                self.guard(scan)             # Enter could confirm a purchase prompt
                self.log("RETRY", "Repeated failures - resetting the character")
                for key in ("esc", "r", "enter"):
                    self.tap(key)
                    self.sleep(0.6)
                self.sleep(8.0)
        if self.failures:
            self.sleep(min(10.0, 1.5 * self.failures))
        return Stage.SEARCH
