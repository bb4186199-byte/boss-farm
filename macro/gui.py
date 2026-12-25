"""Dark control panel. All Tk work stays on the main thread; workers post to a queue."""
from __future__ import annotations

import ctypes
import queue
import threading
import time
import tkinter as tk
import traceback

import customtkinter as ctk
import cv2
import win32api
from PIL import Image, ImageTk

from .config import DEBUG_DIR, TEMPLATE_DIR, Config
from .engine import Engine, Scan, Stage
from .game import Hotkeys, LiveCapture, RobloxGame
from .phone import PhoneServer, addresses, load_token, new_token, qr_picture
from .vision import Vision, annotate, make_ocr, parse_boss_hp
from .watcher import (AfkWatcher, CounterWatcher, DiscordError, load_settings, parse_user_ids,
                      rewards_picture, save_settings, send_discord, valid_webhook)

BG, CARD, EDGE = "#0e1117", "#171b24", "#262c39"
TEXT, MUTED = "#e8ebf2", "#8b93a5"
GREEN, RED, AMBER, BLUE = "#2fbf71", "#e5484d", "#e2a336", "#4c8dff"
LEVELS = {"WIN": GREEN, "ERROR": RED, "RETRY": AMBER, "WARN": AMBER, "INFO": MUTED}

AFTER_BOSS = {"Return": "return", "Next World": "next_world"}
CALIBRATION = {
    "Boss marker icon": "boss_icon",
    "Add portal (new world)": "portal",
    "Auto Attack OFF button": "auto_attack_off",
    "Auto Ability OFF icon": "auto_ability_off",
    "Boss HP area": "hp_region",
}


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        ctk.set_appearance_mode("dark")
        self.title("Boss Farm - Anime Champions X")
        self.geometry("560x860")
        self.minsize(500, 620)
        self.events: queue.Queue = queue.Queue()
        DEBUG_DIR.mkdir(exist_ok=True)
        self.cfg = Config.load()
        self.game = RobloxGame(self.cfg.window_process)
        self.watch_game = RobloxGame(self.cfg.window_process)    # only looks, never presses
        self.watcher: CounterWatcher | None = None
        self.afk_game = RobloxGame(self.cfg.window_process)
        self.afk: AfkWatcher | None = None
        self.phone_game = RobloxGame(self.cfg.window_process)
        self.phone: PhoneServer | None = None
        self.ocr = None
        self._ocr_lock = threading.Lock()
        self.engine: Engine | None = None
        self.worker: threading.Thread | None = None
        self._build()
        self._set_status("Stopped", MUTED)
        Hotkeys({self.cfg.stop_hotkey: lambda: self._hotkey("stop"),
                 self.cfg.pause_hotkey: lambda: self._hotkey("pause")},
                lambda text: self.post("log", ("ERROR", text))).start()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._hidden = False
        self.after(200, self._update_capture)
        self.after(80, self._pump)

    # ------------------------------------------------------------------- layout
    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.tabs = ctk.CTkTabview(
            self, fg_color=BG, corner_radius=12, segmented_button_fg_color=CARD,
            segmented_button_selected_color=BLUE, segmented_button_selected_hover_color=BLUE,
            segmented_button_unselected_color=CARD, segmented_button_unselected_hover_color=EDGE,
            text_color=TEXT)
        self.tabs.grid(row=0, column=0, sticky="nsew")
        self._build_farm(self.tabs.add("Boss farm"))
        self._build_counter(self.tabs.add("Daily counter"))
        self._build_afk(self.tabs.add("AFK counter"))
        self._build_phone(self.tabs.add("Phone"))

    def _build_farm(self, page) -> None:
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(5, weight=1)
        font = lambda size, weight="normal": ctk.CTkFont("Segoe UI", size, weight)

        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 10))
        head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(head, text="Boss Farm", font=font(24, "bold"), text_color=TEXT).grid(
            row=0, column=0, sticky="w")
        self.status = ctk.CTkLabel(head, text="", font=font(13, "bold"), corner_radius=8,
                                   height=30, width=110)
        self.status.grid(row=0, column=1)

        card = ctk.CTkFrame(page, fg_color=CARD, border_color=EDGE, border_width=1, corner_radius=12)
        card.grid(row=1, column=0, sticky="ew", padx=20)
        card.grid_columnconfigure(1, weight=1)
        self.values = {}
        for row, (key, label, size) in enumerate([
                ("completed", "Bosses completed", 26), ("stage", "Stage", 15),
                ("detection", "Detection", 15)]):
            ctk.CTkLabel(card, text=label, font=font(13), text_color=MUTED).grid(
                row=row, column=0, sticky="w", padx=(16, 20), pady=8)
            value = ctk.CTkLabel(card, text="-", font=font(size, "bold" if size > 20 else "normal"),
                                 text_color=TEXT, anchor="w", justify="left", wraplength=340)
            value.grid(row=row, column=1, sticky="ew", padx=(0, 16), pady=8)
            self.values[key] = value
        self.values["completed"].configure(text="0")

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=2, column=0, sticky="ew", padx=20, pady=14)
        row.grid_columnconfigure((0, 1, 2), weight=1, uniform="b")
        button = lambda text, colour, cmd: ctk.CTkButton(
            row, text=text, command=cmd, height=44, corner_radius=10, font=font(14, "bold"),
            fg_color=colour, hover_color=colour, text_color="#0b0d12",
            text_color_disabled="#5b6272")
        self.start_btn = button("Start", GREEN, self.start)
        self.pause_btn = button(f"Pause ({self.cfg.pause_hotkey})", AMBER, self.pause)
        self.stop_btn = button(f"Stop ({self.cfg.stop_hotkey})", RED, self.stop)
        for col, b in enumerate((self.start_btn, self.pause_btn, self.stop_btn)):
            b.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 5, 0 if col == 2 else 5))

        choice = ctk.CTkFrame(page, fg_color=CARD, border_color=EDGE, border_width=1, corner_radius=12)
        choice.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 10))
        choice.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(choice, text="After each boss, press", font=font(13), text_color=MUTED).grid(
            row=0, column=0, padx=(16, 14), pady=10)
        self.after_boss = ctk.CTkSegmentedButton(
            choice, values=list(AFTER_BOSS), command=self._set_after_boss, height=34,
            font=font(13, "bold"), fg_color=EDGE, unselected_color=EDGE, selected_color=BLUE,
            selected_hover_color=BLUE, unselected_hover_color="#333b4c")
        self.after_boss.set(next((k for k, v in AFTER_BOSS.items() if v == self.cfg.after_boss),
                                 "Return"))
        self.after_boss.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=10)

        ctk.CTkLabel(choice, text="Walk forward in arena", font=font(13), text_color=MUTED).grid(
            row=1, column=0, padx=(16, 14), pady=(0, 10), sticky="w")
        walk = ctk.CTkFrame(choice, fg_color="transparent")
        walk.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=(0, 10))
        walk.grid_columnconfigure(0, weight=1)
        self.walk_slider = ctk.CTkSlider(walk, from_=0, to=8, number_of_steps=16, fg_color=EDGE,
                                         progress_color=BLUE, button_color=TEXT,
                                         button_hover_color=TEXT, command=self._show_walk)
        self.walk_slider.set(self.cfg.arena_walk)
        self.walk_slider.grid(row=0, column=0, sticky="ew")
        self.walk_slider.bind("<ButtonRelease-1>", lambda _: self.cfg.save())
        self.walk_label = ctk.CTkLabel(walk, text=f"{self.cfg.arena_walk:.1f} s", width=48,
                                       font=font(13, "bold"), text_color=TEXT)
        self.walk_label.grid(row=0, column=1, padx=(8, 0))

        tools = ctk.CTkFrame(page, fg_color="transparent")
        tools.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 10))
        tools.grid_columnconfigure((0, 1), weight=1, uniform="t")
        self.test_btn = ctk.CTkButton(tools, text="Test detection", command=self.test_detection,
                                      fg_color=EDGE, hover_color="#333b4c", height=34)
        self.test_btn.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.calib = ctk.CTkOptionMenu(tools, values=list(CALIBRATION), command=self.calibrate,
                                       fg_color=EDGE, button_color=EDGE, height=34,
                                       button_hover_color="#333b4c")
        self.calib.set("Calibrate...")
        self.calib.grid(row=0, column=1, sticky="ew", padx=(5, 0))

        self.logbox = ctk.CTkTextbox(page, fg_color=CARD, border_color=EDGE, border_width=1,
                                     corner_radius=12, font=ctk.CTkFont("Consolas", 12),
                                     text_color=TEXT, wrap="word", state="disabled")
        self.logbox.grid(row=5, column=0, sticky="nsew", padx=20, pady=(0, 18))
        for level, colour in LEVELS.items():
            self.logbox.tag_config(level, foreground=colour)

    def _build_counter(self, page) -> None:
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(4, weight=1)
        font = lambda size, weight="normal": ctk.CTkFont("Segoe UI", size, weight)
        saved = load_settings()

        card = ctk.CTkFrame(page, fg_color=CARD, border_color=EDGE, border_width=1, corner_radius=12)
        card.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 0))
        card.grid_columnconfigure(1, weight=1)
        self.counter_value = ctk.CTkLabel(card, text="-", font=font(44, "bold"), text_color=TEXT)
        self.counter_value.grid(row=0, column=0, rowspan=2, padx=(20, 14), pady=14)
        ctk.CTkLabel(card, text="left today", font=font(16), text_color=TEXT, anchor="w").grid(
            row=0, column=1, sticky="sw", pady=(14, 0))
        self.counter_state = ctk.CTkLabel(card, text="Not watching", font=font(13), anchor="w",
                                          text_color=MUTED, justify="left", wraplength=360)
        self.counter_state.grid(row=1, column=1, sticky="nw", pady=(0, 14))

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", padx=20, pady=14)
        row.grid_columnconfigure((0, 1), weight=1, uniform="c")
        self.watch_btn = ctk.CTkButton(row, text="Start watching", command=self.toggle_watch,
                                       height=44, corner_radius=10, font=font(14, "bold"),
                                       fg_color=GREEN, hover_color=GREEN, text_color="#0b0d12")
        self.watch_btn.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ctk.CTkButton(row, text="Pick counter area", command=self.pick_counter, height=44,
                      corner_radius=10, font=font(14, "bold"), fg_color=EDGE,
                      hover_color="#333b4c").grid(row=0, column=1, sticky="ew", padx=(5, 0))

        box = ctk.CTkFrame(page, fg_color=CARD, border_color=EDGE, border_width=1, corner_radius=12)
        box.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 14))
        box.grid_columnconfigure(1, weight=1)
        entry = lambda **kw: ctk.CTkEntry(box, fg_color=BG, border_color=EDGE, text_color=TEXT,
                                          height=34, font=font(13), **kw)
        ctk.CTkLabel(box, text="Discord webhook", font=font(13), text_color=MUTED).grid(
            row=0, column=0, sticky="w", padx=(16, 14), pady=(12, 6))
        self.webhook = entry(show="\u2022")
        self.webhook.insert(0, saved["webhook"])
        self.webhook.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=(12, 6))
        ctk.CTkLabel(box, text="Who to @ (user IDs)", font=font(13), text_color=MUTED).grid(
            row=1, column=0, sticky="w", padx=(16, 14), pady=6)
        self.user_id = entry()               # several IDs, separated by commas
        self.user_id.insert(0, saved["user_id"])
        self.user_id.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=6)
        self.discord_btn = ctk.CTkButton(box, text="Save and send a test message",
                                         command=self.test_discord, height=34, fg_color=EDGE,
                                         hover_color="#333b4c")
        self.discord_btn.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(6, 12))

        ctk.CTkLabel(page, font=font(12), text_color=MUTED, justify="left", wraplength=480, anchor="w",
                     text="Get the link in Discord: your server's channel > Edit Channel > Integrations "
                          "> Webhooks > New Webhook > Copy Webhook URL. Keep it private: anyone who "
                          "has it can post there.\n"
                          "To @ people: Discord Settings > Advanced > Developer Mode on, then "
                          "right-click each person > Copy User ID. Put a comma between IDs.").grid(row=3, column=0, sticky="ew", padx=22,
                                                         pady=(0, 10))
        self.counter_log = ctk.CTkTextbox(page, fg_color=CARD, border_color=EDGE, border_width=1,
                                          corner_radius=12, font=ctk.CTkFont("Consolas", 12),
                                          text_color=TEXT, wrap="word", state="disabled")
        self.counter_log.grid(row=4, column=0, sticky="nsew", padx=20, pady=(0, 18))
        for level, colour in LEVELS.items():
            self.counter_log.tag_config(level, foreground=colour)

    def _build_afk(self, page) -> None:
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)
        font = lambda size, weight="normal": ctk.CTkFont("Segoe UI", size, weight)
        card = ctk.CTkFrame(page, fg_color=CARD, border_color=EDGE, border_width=1, corner_radius=12)
        card.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 0))
        card.grid_columnconfigure(1, weight=1)
        self.afk_sent = ctk.CTkLabel(card, text="0", font=font(44, "bold"), text_color=TEXT)
        self.afk_sent.grid(row=0, column=0, rowspan=2, padx=(20, 14), pady=14)
        ctk.CTkLabel(card, text="messages sent", font=font(16), text_color=TEXT, anchor="w").grid(
            row=0, column=1, sticky="sw", pady=(14, 0))
        self.afk_state = ctk.CTkLabel(card, text="Not watching", font=font(13), anchor="w",
                                      text_color=MUTED, justify="left", wraplength=360)
        self.afk_state.grid(row=1, column=1, sticky="nw", pady=(0, 14))

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", padx=20, pady=14)
        row.grid_columnconfigure((0, 1), weight=1, uniform="a")
        self.afk_btn = ctk.CTkButton(row, text="Start watching", command=self.toggle_afk, height=44,
                                     corner_radius=10, font=font(14, "bold"), fg_color=GREEN,
                                     hover_color=GREEN, text_color="#0b0d12")
        self.afk_btn.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.afk_now_btn = ctk.CTkButton(row, text="Send one now", height=44, corner_radius=10,
                                         command=lambda: self.afk and self.afk.send_now(),
                                         font=font(14, "bold"), fg_color=EDGE, state="disabled",
                                         hover_color="#333b4c")
        self.afk_now_btn.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        ctk.CTkLabel(page, font=font(12), text_color=MUTED, justify="left", wraplength=480, anchor="w",
                     text="Sends a picture of the AFK screen to Discord each time its timer reaches a "
                          "full hour (1:00:00, 2:00:00...). Uses the Discord link and @ list from the Daily "
                          "counter tab.").grid(row=2, column=0, sticky="ew", padx=22, pady=(0, 10))
        self.afk_log = ctk.CTkTextbox(page, fg_color=CARD, border_color=EDGE, border_width=1,
                                      corner_radius=12, font=ctk.CTkFont("Consolas", 12),
                                      text_color=TEXT, wrap="word", state="disabled")
        self.afk_log.grid(row=3, column=0, sticky="nsew", padx=20, pady=(0, 18))
        for level, colour in LEVELS.items():
            self.afk_log.tag_config(level, foreground=colour)

    def _build_phone(self, page) -> None:
        page.grid_columnconfigure(0, weight=1)
        font = lambda size, weight="normal": ctk.CTkFont("Segoe UI", size, weight)
        self.phone_btn = ctk.CTkButton(page, text="Start streaming", command=self.toggle_phone,
                                       height=44, corner_radius=10, font=font(14, "bold"),
                                       fg_color=GREEN, hover_color=GREEN, text_color="#0b0d12")
        self.phone_btn.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 14))
        card = ctk.CTkFrame(page, fg_color=CARD, border_color=EDGE, border_width=1, corner_radius=12)
        card.grid(row=1, column=0, sticky="ew", padx=20)
        card.grid_columnconfigure((0, 1), weight=1, uniform="p")
        self.phone_state = ctk.CTkLabel(card, text="Not streaming", font=font(16), text_color=TEXT,
                                        wraplength=440)
        self.phone_state.grid(row=0, column=0, columnspan=2, padx=16, pady=(16, 10))
        self.phone_place = ctk.CTkSegmentedButton(
            card, values=["At home", "Away from home"], command=lambda _: self._show_phone_link(),
            height=34, font=font(13, "bold"), fg_color=EDGE, unselected_color=EDGE,
            selected_color=BLUE, selected_hover_color=BLUE, unselected_hover_color="#333b4c")
        self.phone_place.set("At home")
        self.phone_place.grid(row=4, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        self.phone_qr = tk.Label(card, bg=CARD, bd=0)
        self.phone_qr.grid(row=1, column=0, columnspan=2)
        self.phone_link = ctk.CTkLabel(card, text="", font=font(12), text_color=MUTED, wraplength=460)
        self.phone_link.grid(row=2, column=0, columnspan=2, padx=16, pady=(8, 10))
        small = dict(height=34, fg_color=EDGE, hover_color="#333b4c", state="disabled")
        self.phone_copy = ctk.CTkButton(card, text="Copy link", command=self.copy_phone_link, **small)
        self.phone_copy.grid(row=3, column=0, sticky="ew", padx=(12, 5), pady=(0, 12))
        self.phone_new = ctk.CTkButton(card, text="Make a new link", command=self.renew_phone_link, **small)
        self.phone_new.grid(row=3, column=1, sticky="ew", padx=(5, 12), pady=(0, 12))
        ctk.CTkLabel(page, font=font(12), text_color=MUTED, justify="left", wraplength=480, anchor="w",
                     text="Scan the code with your phone's camera. At home, the phone must be on the same "
                          "Wi-Fi as this PC. It only shows Roblox and can't click anything. Don't minimise "
                          "Roblox.\n\nAnyone on your network who has the link can watch, so don't show "
                          "this tab while sharing your screen. \"Make a new link\" stops the old one."
                     ).grid(row=2, column=0, sticky="ew", padx=22, pady=14)

    # ------------------------------------------------------------------------- phone
    def toggle_phone(self) -> None:
        if self.phone:
            server, self.phone = self.phone, None
            threading.Thread(target=server.close, daemon=True).start()
        else:
            try:
                camera = LiveCapture(self.phone_game)
                self.phone = PhoneServer(self.cfg, camera.grab, load_token(), close_camera=camera.close)
            except RuntimeError as exc:
                self.phone_state.configure(text=str(exc))
                return
        self._show_phone()

    def _show_phone(self) -> None:
        on = self.phone is not None
        self.phone_btn.configure(text="Stop streaming" if on else "Start streaming",
                                 fg_color=RED if on else GREEN, hover_color=RED if on else GREEN)
        if on:
            self._show_phone_link()
            self._watch_phone(self.phone)
        else:
            self._show_phone_link()
            self.phone_state.configure(text="Not streaming")

    def _show_phone_link(self) -> None:
        """The code and link for the chosen place, or what is missing for it."""
        away = self.phone_place.get() == "Away from home"
        address = addresses()[away] if self.phone else None
        self.phone_url = self.phone.link(address) if address else ""
        for b in (self.phone_copy, self.phone_new):
            b.configure(state="normal" if self.phone_url else "disabled")
        if self.phone_url:
            self.phone_photo = ImageTk.PhotoImage(Image.fromarray(qr_picture(self.phone_url)), master=self)
            self.phone_qr.configure(image=self.phone_photo)
            self.phone_link.configure(text=self.phone_url)
            return
        self.phone_qr.configure(image="")
        self.phone_link.configure(text="" if not self.phone else (
            "Away from home needs the free Tailscale app on this PC and on your phone, both signed in "
            "to the same account. The code appears here once it is connected." if away
            else "This PC is not connected to a network"))

    def _watch_phone(self, server) -> None:
        if server is not self.phone:
            return
        n = server.viewers()
        if not self.phone_url:               # Tailscale may just have connected
            self._show_phone_link()
        self.phone_state.configure(
            text=f"{n} device{'s' if n > 1 else ''} watching" if n
            else "Ready - scan the code with your phone" if self.phone_url else "Not connected yet")
        self.after(1000, self._watch_phone, server)

    def copy_phone_link(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.phone_url)

    def renew_phone_link(self) -> None:
        if self.phone:
            self.phone.token = new_token()   # the old link stops working at once
            self._show_phone_link()

    # -------------------------------------------------------------------- AFK counter
    def toggle_afk(self) -> None:
        if self.afk:
            self.afk.stop()
            self.afk = None
            self._show_afk(False)
            return
        settings = self._discord_settings(self._write_afk)
        if not settings:
            return

        def vision():
            self.post("afk_state", "Loading text recognition")
            return Vision(self.cfg, self._get_ocr())

        self.afk_sent.configure(text="0")
        self.afk = AfkWatcher(self.cfg, self.afk_game.grab_background, vision,
                              lambda text, png: send_discord(settings[0], text, settings[1], png),
                              self.post)
        self.afk.start()
        self._show_afk(True)

    def _show_afk(self, on: bool) -> None:
        self.afk_btn.configure(text="Stop watching" if on else "Start watching",
                               fg_color=RED if on else GREEN, hover_color=RED if on else GREEN)
        self.afk_now_btn.configure(state="normal" if on else "disabled")
        if not on:
            self.afk_state.configure(text="Not watching")

    def _write_afk(self, level: str, text: str) -> None:
        self._append(self.afk_log, level, text)
        with open(DEBUG_DIR / "afk.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')}  {level:<5} {text}\n")

    # ------------------------------------------------------------------ daily counter
    def _discord_settings(self, write=None) -> tuple[str, list[str]] | None:
        """Check and save what's in the boxes; explain in the log if something is wrong."""
        write = write or self._write_counter
        webhook, user_id = self.webhook.get().strip(), self.user_id.get().strip()
        if not valid_webhook(webhook):
            write("ERROR", "The Daily counter tab needs a Discord webhook link. It starts with "
                           "https://discord.com/api/webhooks/")
            return None
        user_ids = parse_user_ids(user_id)
        if user_ids is None:
            write("ERROR", "Use user IDs (17 to 20 digits), not names, with a comma "
                                         "between them. The steps are above this log")
            return None
        save_settings(webhook, ", ".join(user_ids))
        return webhook, user_ids

    def test_discord(self) -> None:
        settings = self._discord_settings()
        if not settings:
            return
        self.discord_btn.configure(state="disabled")

        def job():
            picture, why = None, "the rewards are not on screen"
            try:
                self.post("counter_log", ("INFO", "Looking for the rewards to include a picture"))
                picture = rewards_picture(Vision(self.cfg, self._get_ocr()),
                                          self.watch_game.grab_background())
            except Exception as exc:         # e.g. Roblox closed: still test the message
                why = str(exc)
            try:
                send_discord(settings[0], "Test from Boss Farm - messages work.", settings[1], picture)
                self.post("counter_log", ("WIN", "Test message sent - check Discord"
                                          + ("" if picture else f" (no picture: {why})")))
            except DiscordError as exc:
                self.post("counter_log", ("ERROR", str(exc)))
            self.post("discord_ready", None)
        threading.Thread(target=job, daemon=True).start()

    def toggle_watch(self) -> None:
        if self.watcher:
            self.watcher.stop()
            self.watcher = None
            self._show_watching(False)
            return
        settings = self._discord_settings()
        if not settings:
            return

        def vision():
            self.post("counter_state", "Loading text recognition")
            return Vision(self.cfg, self._get_ocr())

        self.counter_value.configure(text="-")
        self.watcher = CounterWatcher(self.cfg, self.watch_game.grab_background, vision,
                                      lambda text, png: send_discord(settings[0], text, settings[1],
                                                                     png),
                                      self.post)
        self.watcher.start()
        self._show_watching(True)

    def _show_watching(self, on: bool) -> None:
        self.watch_btn.configure(text="Stop watching" if on else "Start watching",
                                 fg_color=RED if on else GREEN, hover_color=RED if on else GREEN)
        if not on:
            self.counter_state.configure(text="Not watching")

    def pick_counter(self) -> None:
        try:
            frame = self.watch_game.grab_background()
        except RuntimeError as exc:
            self._write_counter("ERROR", str(exc))
            return

        def save(area):
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = area
            self.cfg.counter_region = [round(v, 4) for v in (x0 / w, y0 / h, x1 / w, y1 / h)]
            self.cfg.save()
            self._write_counter("INFO", "Counter area saved")
        RegionPicker(self, frame, "the whole \"X left today\" text, with some space around it", save)

    def _write_counter(self, level: str, text: str) -> None:
        self._append(self.counter_log, level, text)

    def _set_after_boss(self, choice: str) -> None:
        self.cfg.after_boss = AFTER_BOSS[choice]     # the running macro reads this too
        self.cfg.save()
        self._write_log("INFO", f"After each boss: {choice}")

    def _show_walk(self, seconds: float) -> None:
        self.cfg.arena_walk = round(float(seconds), 1)    # used from the next fight on
        self.walk_label.configure(text=f"{self.cfg.arena_walk:.1f} s")

    def _set_status(self, text: str, colour: str) -> None:
        self.status.configure(text=text, text_color=colour, fg_color=CARD)
        running = self.running
        self.start_btn.configure(state="disabled" if running else "normal",
                                 fg_color=EDGE if running else GREEN)
        self.pause_btn.configure(state="normal" if running else "disabled",
                                 fg_color=AMBER if running else EDGE)
        self.stop_btn.configure(state="normal" if running else "disabled",
                                fg_color=RED if running else EDGE)
        for widget in (self.test_btn, self.calib):
            widget.configure(state="disabled" if running else "normal")

    # ------------------------------------------------------------------- events
    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def post(self, kind: str, value) -> None:
        if kind == "snapshot":               # worker thread: save it here, not in the GUI
            DEBUG_DIR.mkdir(exist_ok=True)
            cv2.imencode(".png", value[1])[1].tofile(DEBUG_DIR / f"{value[0]}.png")
            return
        self.events.put((kind, value))

    def _hotkey(self, action: str) -> None:
        """Hotkey thread: act on the engine at once, let the GUI catch up."""
        engine = self.engine
        if engine is None or not self.running:
            return
        if action == "stop":
            engine.stop()
            self.post("stopping", None)
        else:
            self.post("paused", engine.toggle_pause())

    def _pump(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self._write_log(*value)
                elif kind in self.values:
                    self.values[kind].configure(text=str(value))
                elif kind == "status":
                    self._set_status(*value)
                elif kind == "stopping":
                    self._set_status("Stopping", AMBER)
                elif kind == "paused":
                    self._show_paused(value)
                elif kind == "counter_log":
                    self._write_counter(*value)
                elif kind == "counter" and self.watcher:
                    self.counter_value.configure(text=str(value), text_color=RED if value == 0 else TEXT)
                elif kind == "counter_state" and self.watcher:
                    self.counter_state.configure(text=value)
                elif kind == "counter_done" and value is self.watcher:
                    self.watcher = None
                    self._show_watching(False)
                elif kind == "afk_log":
                    self._write_afk(*value)
                elif kind == "afk_sent" and self.afk:
                    self.afk_sent.configure(text=str(value))
                elif kind == "afk_state" and self.afk:
                    self.afk_state.configure(text=value)
                elif kind == "afk_done" and value is self.afk:
                    self.afk = None
                    self._show_afk(False)
                elif kind == "discord_ready":
                    self.discord_btn.configure(state="normal")
                elif kind == "done":
                    self.worker = None
                    self.engine = None
                    self.pause_btn.configure(text=f"Pause ({self.cfg.pause_hotkey})")
                    self.values["stage"].configure(text="-")
                    self._set_status(*value)
        except queue.Empty:
            pass
        self.after(80, self._pump)

    def _show_paused(self, paused: bool) -> None:
        self.pause_btn.configure(text=f"{'Resume' if paused else 'Pause'} ({self.cfg.pause_hotkey})")
        self._set_status(*(("Paused", AMBER) if paused else ("Running", GREEN)))
        self._write_log("INFO", "Paused" if paused else "Resumed")

    def _write_log(self, level: str, text: str) -> None:
        DEBUG_DIR.mkdir(exist_ok=True)
        with open(DEBUG_DIR / "macro.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')}  {level:<5} {text}\n")
        self._append(self.logbox, level, text)

    @staticmethod
    def _append(box, level: str, text: str) -> None:
        box.configure(state="normal")
        box.insert("end", f"{time.strftime('%H:%M:%S')}  {level:<5} {text}\n", level)
        if int(box.index("end-1c").split(".")[0]) > 600:
            box.delete("1.0", "101.0")
        box.see("end")
        box.configure(state="disabled")

    # ----------------------------------------------------------------- controls
    def _get_ocr(self):
        with self._ocr_lock:                 # both tabs share one text reader
            if self.ocr is None:
                self.ocr = make_ocr(self.cfg)
            return self.ocr

    def _launch(self, job) -> None:
        """Run job(vision) on a worker thread, loading the OCR model the first time."""
        def body():
            final = ("Stopped", MUTED)
            try:
                if self.ocr is None:
                    self.post("log", ("INFO", "Loading text recognition (the first run downloads it)"))
                job(Vision(self.cfg, self._get_ocr()))
            except Exception as exc:          # shown to the user, never silently lost
                self.post("log", ("ERROR", f"{type(exc).__name__}: {exc}"))
                traceback.print_exc()
                final = ("Error", RED)
            self.post("done", final)

        self.worker = threading.Thread(target=body, daemon=True, name="macro")
        self.worker.start()

    def start(self) -> None:
        if self.running:
            return
        self._move_off_roblox()
        self.engine = engine = Engine(self.cfg, self.game, None, self.post)

        def job(vision):
            engine.vision = vision
            self.post("status", ("Running", GREEN))
            self.post("log", ("INFO", "Macro started"))
            while not engine._stop.is_set():
                try:
                    engine.run()
                    break
                except Exception as exc:      # keep going until the user stops it
                    self.post("log", ("ERROR", f"{type(exc).__name__}: {exc} - restarting in 3s"))
                    traceback.print_exc()
                    engine.stage = Stage.RECOVER
                    engine._stop.wait(3)
            self.post("log", ("INFO", "Macro stopped"))

        self.values["completed"].configure(text="0")
        self._launch(job)
        self._set_status("Loading", BLUE)

    def pause(self) -> None:
        self._hotkey("pause")

    def stop(self) -> None:
        self._hotkey("stop")

    def _close(self) -> None:
        if self.engine:
            self.engine.stop()
        for watcher in (self.watcher, self.afk):
            if watcher:
                watcher.stop()
        if self.phone:
            self.phone.close()
        self.destroy()

    # ------------------------------------------------------------ window placement
    def _update_capture(self) -> None:
        """Let screen sharing show this window, except while it covers Roblox during a run:
        then the macro would read this window's own text."""
        hide = False
        if self.engine and self.running and self.state() != "iconic":
            try:
                hide = self._overlaps(self.winfo_rootx(), self.winfo_rooty(), self.watch_game.rect())
            except RuntimeError:
                pass                         # Roblox is closed or minimised: nothing to cover
        if hide != self._hidden:
            self._hidden = hide
            hwnd = ctypes.windll.user32.GetAncestor(self.winfo_id(), 2)
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11 if hide else 0)
            if hide:
                self._write_log("INFO", "This window is over Roblox, so screen share can't show it "
                                        "until you move it away")
        self.after(250, self._update_capture)

    def _overlaps(self, left: int, top: int, roblox) -> bool:
        x, y, w, h = roblox
        return left < x + w and left + self.winfo_width() > x \
            and top < y + h and top + self.winfo_height() > y

    def _move_off_roblox(self) -> None:
        try:
            roblox = self.game.rect()
        except RuntimeError:
            return
        if not self._overlaps(self.winfo_rootx(), self.winfo_rooty(), roblox):
            return
        for _, _, (left, top, _, _) in win32api.EnumDisplayMonitors():
            if not self._overlaps(left + 60, top + 60, roblox):
                self.geometry(f"+{left + 60}+{top + 60}")
                return
        self._write_log("WARN", "This window covers Roblox, so it was minimised. "
                                f"{self.cfg.stop_hotkey} still stops the macro")
        self.iconify()

    # ----------------------------------------------------------------- calibration
    def test_detection(self) -> None:
        """Read the current Roblox screen once and report exactly what the macro sees."""
        if self.running:
            return

        def job(vision):
            frame = self.game.grab()
            t0 = time.perf_counter()
            boxes = vision.read(frame)
            took = time.perf_counter() - t0
            DEBUG_DIR.mkdir(exist_ok=True)
            path = DEBUG_DIR / "last_detection.png"
            cv2.imencode(".png", annotate(frame, boxes, self.cfg))[1].tofile(path)
            engine = Engine(self.cfg, self.game, vision, self.post)
            scan = Scan(frame, boxes)
            boss, challenge = engine.find_boss(scan), engine.challenge(scan)
            say = lambda text: self.post("log", ("INFO", text))
            say(f"Read {len(boxes)} pieces of text in {took:.1f}s: "
                + " | ".join(b.text for b in boxes))
            say(f"BOSS: {boss.center if boss else 'not found'}   "
                f"CHALLENGE: {challenge.center if challenge else 'not found'}")
            say(f"Boss HP: {engine.read_hp(scan) or 'not found'}"
                + ("" if engine.read_hp(scan) or not parse_boss_hp(boxes)
                   else " in the HP area, but there is HP text elsewhere: calibrate the Boss HP area"))
            auto = {True: "on", False: "off", None: "button not found"}[vision.auto_attack(frame)]
            say(f"Auto Attack: {auto}")
            for name in vision.templates:
                hit = vision.find_portal(frame) if name == "portal" else vision.match(frame, name)
                say(f"{name}: {f'found ({hit.conf:.0%})' if hit else 'not found'}")
            word = engine.blocked_word(scan)
            if word:
                self.post("log", ("WARN", f'"{word}" is on screen, which blocks all clicking'))
            say(f"Marked-up screenshot: {path}")
            self.post("detection", f"BOSS {'found' if boss else 'not found'}")

        self._launch(job)
        self._set_status("Testing", BLUE)

    def calibrate(self, choice: str) -> None:
        self.calib.set("Calibrate...")
        if self.running:
            return
        try:
            frame = self.game.grab()
        except RuntimeError as exc:
            self._write_log("ERROR", str(exc))
            return
        RegionPicker(self, frame, choice, lambda box: self._save_calibration(choice, frame, box))

    def _save_calibration(self, choice: str, frame, box) -> None:
        x0, y0, x1, y1 = box
        name = CALIBRATION[choice]
        if name == "hp_region":
            h, w = frame.shape[:2]
            self.cfg.hp_region = [round(v, 4) for v in (x0 / w, y0 / h, x1 / w, y1 / h)]
            self.cfg.save()
        else:
            TEMPLATE_DIR.mkdir(exist_ok=True)
            if name == "portal":             # keep the other worlds' portals
                name = next(f"portal_my{i}" for i in range(1, 1000)
                            if not (TEMPLATE_DIR / f"portal_my{i}.png").exists())
            cv2.imencode(".png", frame[y0:y1, x0:x1])[1].tofile(TEMPLATE_DIR / f"{name}.png")
        self._write_log("INFO", f"Saved: {choice}")


class RegionPicker(tk.Toplevel):
    """Shows a frozen Roblox screenshot; drag a rectangle to pick part of it."""

    def __init__(self, master, frame, title, on_pick):
        super().__init__(master, bg=BG)
        self.title(f"Drag a box around: {title}   (Esc cancels)")
        self.on_pick = on_pick
        h, w = frame.shape[:2]
        self.size = (w, h)
        self.scale = min(1.0, 1280 / w, 760 / h)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(
            (int(w * self.scale), int(h * self.scale)))
        self.photo = ImageTk.PhotoImage(img, master=self)
        self.canvas = tk.Canvas(self, width=img.width, height=img.height,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.rect = None
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.bind("<Escape>", lambda _: self.destroy())
        self.resizable(False, False)
        self.lift()
        self.focus_force()

    def _press(self, e):
        self.origin = (e.x, e.y)
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=GREEN, width=2)

    def _drag(self, e):
        if self.rect:
            self.canvas.coords(self.rect, *self.origin, e.x, e.y)

    def _release(self, e):
        if not self.rect:
            return
        w, h = self.size
        xs = sorted(min(w, max(0, int(v / self.scale))) for v in (self.origin[0], e.x))
        ys = sorted(min(h, max(0, int(v / self.scale))) for v in (self.origin[1], e.y))
        if xs[1] - xs[0] < 8 or ys[1] - ys[0] < 8:
            return
        self.destroy()
        self.on_pick((xs[0], ys[0], xs[1], ys[1]))
