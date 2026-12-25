"""Settings. Defaults live here; config.json (created on first run) overrides them."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP = Path(__file__).resolve().parent.parent          # the program and the files that come with it
# Settings, logs and the user's own pictures. The installed program must not write into its own
# folder, and an update must not touch these.
ROOT = Path(os.environ["LOCALAPPDATA"]) / "BossFarm" if getattr(sys, "frozen", False) else APP
if "BOSSFARM_DATA" in os.environ:                     # for testing
    ROOT = Path(os.environ["BOSSFARM_DATA"])
ROOT.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = ROOT / "config.json"
TEMPLATE_DIRS = (APP / "templates", ROOT / "templates")  # later ones win
TEMPLATE_DIR = TEMPLATE_DIRS[1]                       # where new ones are saved
DEBUG_DIR = ROOT / "debug"


@dataclass
class Config:
    # --- hotkeys / keys -----------------------------------------------------
    stop_hotkey: str = "F8"
    pause_hotkey: str = "F9"
    interact_key: str = "e"
    auto_attack_key: str = "t"        # some guides say "f": check your in-game controls

    # --- what to do ----------------------------------------------------------------
    after_boss: str = "return"        # "return" or "next_world" (also a switch in the app)
    arena_walk: float = 3.0           # seconds to walk forward when a fight starts (slider in the app)
    walk_to_boss: bool = False        # True = keep walking until the boss takes damage

    # --- daily counter tab --------------------------------------------------------
    counter_interval: float = 3.0     # seconds between looks at "X left today"
    limit_texts: list = field(default_factory=lambda: ["DAILY LIMIT REACHED"])
    counter_region: list = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])

    # --- AFK counter tab -----------------------------------------------------------
    afk_every_hours: int = 1          # send each time the AFK timer passes this many hours
    afk_grace: float = 10.0           # minutes past the hour to wait if the screen is away

    # --- phone tab -----------------------------------------------------------------
    phone_port: int = 8765
    phone_max_fps: int = 30
    phone_away_fps: int = 10          # away from home (Tailscale): saves mobile data
    phone_width: int = 1280           # pixels; smaller = less data

    # --- window ---------------------------------------------------------------
    window_process: str = "RobloxPlayerBeta.exe"
    refocus_after: float = 10.0       # seconds before taking focus back; 0 = never

    # --- OCR ------------------------------------------------------------------
    # "easyocr" = its models on a small engine; "easyocr-torch" = the original, needs 2x the memory
    ocr_engine: str = "easyocr"       # or "tesseract"
    tesseract_path: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    ocr_min_confidence: float = 0.35
    ocr_canvas: int = 960             # lower = faster, higher = reads smaller text
    ocr_canvas_quick: int = 640       # for quick reads of part of the screen
    template_threshold: float = 0.82
    portal_threshold_added: float = 0.72  # portal_2.png and up: real 0.85+, other scenery up to 0.62
    portal_threshold: float = 0.50    # real portal scored 0.57+, other scenery up to 0.42

    # Regions are fractions of the Roblox window: [left, top, right, bottom]
    hp_region: list = field(default_factory=lambda: [0.28, 0.0, 0.72, 0.33])
    middle_region: list = field(default_factory=lambda: [0.12, 0.0, 0.88, 0.88])
    safety_region: list = field(default_factory=lambda: [0.12, 0.08, 0.88, 1.0])
    # Never read: chat (players type "boss" there) and the menu buttons down the left.
    ignore_regions: list = field(default_factory=lambda: [
        [0.0, 0.04, 0.28, 0.32], [0.0, 0.13, 0.125, 0.81]])

    # --- text -----------------------------------------------------------------
    boss_word: str = "BOSS"
    # The game's font makes OCR read "Boss" as "Doss".
    boss_misreads: list = field(default_factory=lambda: ["DOSS"])
    challenge_word: str = "CHALLENGE"
    # These must match a whole line of on-screen text (so a quest line such as
    # "Defeat Galactic Emperor" does not count as "DEFEAT").
    portal_labels: list = field(default_factory=lambda: ["BOSS GATE", "BOSS PORTAL"])
    warp_labels: list = field(default_factory=lambda: ["CLICK TO WARP"])
    victory_texts: list = field(default_factory=lambda: [
        "BOSS DEFEATED", "DOSS DEFEATED", "VICTORY", "WORLD CLEAR", "WORLD CLEARED", "STAGE CLEAR", "YOU WIN"])
    death_texts: list = field(default_factory=lambda: [
        "DEFEAT", "YOU DIED", "GAME OVER", "YOU LOSE", "WIPED OUT"])
    dismiss_texts: list = field(default_factory=lambda: [
        "CONTINUE", "CLAIM", "COLLECT", "CLOSE"])
    chest_texts: list = field(default_factory=lambda: ["OPEN THE CHEST"])
    open_texts: list = field(default_factory=lambda: ["OPEN", "E OPEN"])   # prompt on the chest
    continue_texts: list = field(default_factory=lambda: ["CLICK TO CONTINUE", "TAP TO CONTINUE"])
    reward_texts: list = field(default_factory=lambda: ["ITEMS OBTAINED"])        # opened chest
    reconnect_texts: list = field(default_factory=lambda: ["RECONNECT", "REJOIN"])
    # If any of these words is on screen the macro clicks nothing and does not
    # press E, so it can't spend Gold or Robux.
    forbidden_words: list = field(default_factory=lambda: [
        "ROBUX", "PURCHASE", "BUY", "REPAIR"])

    # --- timeouts, seconds ------------------------------------------------------
    poll_interval: float = 0.1
    after_click_timeout: float = 9.0
    navigate_timeout: float = 90.0
    challenge_timeout: float = 8.0
    arena_timeout: float = 60.0
    combat_warn_after: float = 900.0  # only logs: the macro never abandons a live boss
    bar_missing_timeout: float = 30.0
    chest_appear_timeout: float = 30.0
    chest_timeout: float = 60.0       # to reach and open it once it has appeared
    chest_step: float = 0.35          # seconds walked between tries of E
    chest_hold: float = 0.6           # how long E is held at the chest
    return_timeout: float = 60.0
    no_damage_timeout: float = 20.0   # then press Auto Attack, if its button can't be read
    approach_after: float = 3.0       # no damage for this long = walk towards the boss

    # --- retries ----------------------------------------------------------------
    click_retries: int = 3
    interact_retries: int = 4
    scans_before_turn: int = 2
    bad_target_cooldown: float = 45.0
    failures_before_reset: int = 4
    reset_character_when_stuck: bool = True

    # --- movement ---------------------------------------------------------------
    walk_pulse: float = 0.6
    turn_pulse_max: float = 0.35      # arrow-key turning, used only if mouse dragging fails
    drag_pixels: int = 280            # mouse travel that turns the view one screen width
    look_step: float = 0.25           # how far to turn per look, in screen widths
    look_steps: int = 18              # enough for a full circle
    center_tolerance: float = 0.07
    movement_threshold: float = 2.0   # mean pixel change that counts as "moved"

    # --- combat -----------------------------------------------------------------
    approach_pulse: float = 0.9
    approach_steps: int = 8           # steps in one direction before turning to look around
    snapshot_every: float = 10.0      # saves arena pictures to debug/, 0 = never
    low_hp_fraction: float = 0.12     # bar vanishing below this = boss defeated

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "Config":
        cfg = cls()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            for key, value in data.items():
                if key in known:             # skip settings left over from older versions
                    setattr(cfg, key, value)
        else:
            cfg.save(path)
        return cfg

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
