import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from macro.config import Config
from macro.engine import Engine
from macro.vision import Box, Vision, find_line, find_word, make_ocr, parse_boss_hp, parse_hp
from sim import SimGame


@pytest.fixture(scope="session")
def ocr():
    return make_ocr(Config())


class TimedOcr:
    """Charges the simulated clock for each read, as real OCR would."""
    def __init__(self, ocr, game):
        self.ocr, self.game = ocr, game

    def read(self, img, canvas=None):
        self.game.sleep(0.4 if canvas else 0.9)
        return self.ocr.read(img, canvas)


def play(ocr, tmp_path, wins=1, limit=600, templates=None, cfg=None, **faults):
    """Run the real engine and real OCR against the simulator until `wins` or the time limit."""
    game, events = SimGame(**faults), []
    cfg = cfg or Config()
    engine = Engine(cfg, game, Vision(cfg, TimedOcr(ocr, game), templates or tmp_path), lambda k, v: events.append((k, v)))
    game.on_tick = lambda g: engine.stop() if engine.completed >= wins and g.state == "lobby" \
        or g.t > limit else None
    engine.run()
    logs = [v for k, v in events if k == "log"]
    print(*logs, sep="\n")
    return game, engine, logs


def test_two_full_loops(ocr, tmp_path):
    game, engine, _ = play(ocr, tmp_path, wins=2)
    assert engine.completed == game.wins == 2
    assert engine.failures == 0
    assert not game.held


@pytest.mark.parametrize("fault", ["miss_click", "auto_off", "wall"])
def test_recovers_from(ocr, tmp_path, fault):
    game, engine, _ = play(ocr, tmp_path, **{fault: True})
    assert engine.completed == game.wins == 1


def test_death_is_not_counted_and_loop_continues(ocr, tmp_path):
    game, engine, logs = play(ocr, tmp_path, die_once=True)
    assert engine.completed == game.wins == 1
    assert any("lost the fight" in t for _, t in logs)


def test_never_acts_on_a_purchase_prompt(ocr, tmp_path):
    game, engine, _ = play(ocr, tmp_path, limit=60, shop=True)
    assert game.clicks == [] and not {"e", "enter"} & set(game.keys)


def test_pause_and_focus_loss_block_input(ocr, tmp_path):
    game = SimGame()
    engine = Engine(Config(), game, Vision(Config(), ocr, tmp_path))
    game.has_focus = False
    game.on_tick = lambda g: engine.stop() if g.t > 30 else None
    engine.run()
    assert not game.keys and not game.clicks
    assert engine.toggle_pause() and game.blocked
    assert not engine.toggle_pause() and not game.blocked


def box(text, h=20):
    return Box(text, 0.9, 0, 0, 10 * len(text), h)


def test_text_matching():
    assert find_word([box("B0SS")], "BOSS")
    assert find_word([box("Boss Lv. 50")], "BOSS")[0].w == 40
    for other in ("BOSSES", "BOSTON", "EMBOSS", "BASS", "LOSS"):
        assert not find_word([box(other)], "BOSS")
    assert find_word([box("CHALLENGF")], "CHALLENGE")
    assert not find_line([box("Defeat Galactic Emperor")], ["DEFEAT"])
    assert find_line([box("VICTORY!")], ["VICTORY"])


def test_hp_parsing():
    assert parse_hp("39 / 1,254 HP") == (39, 1254)
    assert parse_hp("39 of 1.254 HP") == (39, 1254)
    assert parse_hp("1.25M/3M") == (1.25e6, 3e6)
    assert parse_hp("500,569 HP") == (500569, None)
    assert parse_hp("Wins left 15") is None
    assert parse_hp("1/1") is None
    assert parse_hp("104K/104K") == (104000, 104000)
    assert parse_boss_hp([box("100/100 HP"), box("39/1,254 HP")]) == (39, 1254)


def test_hp_in_two_pieces():
    whole = Box("1,254 HP", 0.9, 200, 100, 120, 24)
    assert parse_boss_hp([Box("813", 0.9, 130, 101, 50, 22), whole]) == (813, 1254)
    assert parse_boss_hp([Box("813", 0.9, 130, 300, 50, 22), whole]) == (1254, None)      # another line
    assert parse_boss_hp([Box("813", 0.9, 10, 101, 50, 22), whole]) == (1254, None)       # too far away


def test_finds_boss_marker_on_a_real_screen(ocr, tmp_path):
    import cv2
    from macro.engine import Scan
    frame = cv2.imread(str(ROOT / "tests" / "real_lobby.png"))
    for templates in (ROOT / "templates", tmp_path):          # by icon, then by text alone
        engine = Engine(Config(), SimGame(), Vision(Config(), ocr, templates))
        scan = Scan(frame, engine.vision.read(frame))
        x, y = engine.find_boss(scan).center
        assert 870 < x < 935 and 235 < y < 315
        assert engine.read_hp(scan) is None and engine.challenge(scan) is None
        assert engine.blocked_word(scan) is None


def test_portal_recognition_on_real_screens(ocr):
    import cv2
    vision = Vision(Config(), ocr, ROOT / "templates")
    portal, lobby = (cv2.imread(str(ROOT / "tests" / f"real_{n}.png")) for n in ("portal", "lobby"))
    for zoom in (0.6, 0.8, 1.0, 1.25, 1.5, 1.9):
        m = cv2.getRotationMatrix2D((945, 230), 0, zoom)
        m[1, 2] += 150
        hit = vision.find_portal(cv2.warpAffine(portal, m, (1920, 1057), borderMode=cv2.BORDER_REFLECT))
        assert hit and abs(hit.center[0] - 945) < 60, zoom
    orange = cv2.imread(str(ROOT / "tests" / "real_portal_orange.png"))   # its glow changes colour
    for zoom in (0.7, 1.0, 1.4):
        view = cv2.copyMakeBorder(cv2.resize(orange, None, fx=zoom, fy=zoom), 100, 300, 500, 500,
                                  cv2.BORDER_REFLECT)
        assert vision.find_portal(view), zoom
    behind = cv2.imread(str(ROOT / "tests" / "real_portal_behind.png"))
    without = portal.copy()
    without[:470, 780:1110] = portal[:470, 1120:1450]
    for frame in (lobby, cv2.flip(lobby, 1), without, behind):
        assert vision.find_portal(frame) is None


def test_knows_the_portals_of_several_worlds(ocr, tmp_path):
    import cv2
    import numpy as np
    castle = cv2.imread(str(ROOT / "templates" / "portal.png"))
    other = cv2.resize(np.random.default_rng(5).integers(0, 255, (12, 8, 3), np.uint8), (240, 360),
                       interpolation=cv2.INTER_CUBIC)
    for name, img in (("portal", castle), ("portal_2", other)):
        cv2.imwrite(str(tmp_path / f"{name}.png"), img)
    vision = Vision(Config(), ocr, tmp_path)
    lobby = cv2.imread(str(ROOT / "tests" / "real_lobby.png"))
    assert vision.find_portal(lobby) is None
    for img, x in ((castle, 500), (other, 1200), (castle, 900)):
        frame = lobby.copy()
        frame[300:300 + img.shape[0], x:x + img.shape[1]] = img
        hit = vision.find_portal(frame)
        assert hit and hit.text == "portal" and abs(hit.x - x) < 20


def test_finds_the_desert_portal(ocr):
    import cv2
    vision = Vision(Config(), ocr, ROOT / "templates")
    desert, close, away = (cv2.imread(str(ROOT / "tests" / f"real_{n}.png"))
                           for n in ("portal_desert", "portal_desert2", "desert"))
    for zoom in (0.4, 0.7, 1.0, 1.4, 1.8):
        m = cv2.getRotationMatrix2D((985, 210), 0, zoom)
        m[1, 2] += 120
        hit = vision.find_portal(cv2.warpAffine(desert, m, (1920, 1057), borderMode=cv2.BORDER_REFLECT))
        assert hit and abs(hit.center[0] - 985) < 60, zoom
    assert vision.find_portal(cv2.copyMakeBorder(close, 100, 300, 500, 700, cv2.BORDER_REPLICATE))
    assert vision.find_portal(away) is None
    for path in (ROOT / "tests").glob("real_trail_*.png"):      # never inside the arena
        assert vision.find_portal(cv2.imread(str(path))) is None, path.name


def test_reaches_an_unlabelled_portal(ocr, tmp_path):
    import cv2
    art = cv2.imread(str(ROOT / "templates" / "portal.png"))
    game, engine, _ = play(ocr, tmp_path, templates=ROOT / "templates", portal=art)
    assert engine.completed == game.wins == 1


def test_auto_button_state_on_real_screens(ocr):
    import cv2
    vision = Vision(Config(), ocr, ROOT / "templates")
    for name in ("lobby", "portal", "lobby2"):
        frame = cv2.imread(str(ROOT / "tests" / f"real_{name}.png"))
        assert vision.auto_attack(frame) is False
        frame[934:994, 1394:1454] = 60
        assert vision.auto_attack(frame) is None


@pytest.mark.parametrize("same_look", [False, True])
def test_turns_auto_on_and_walks_to_boss(ocr, tmp_path, same_look):
    import cv2
    button = cv2.imread(str(ROOT / "templates" / "auto_attack_off.png"))
    game, engine, logs = play(ocr, tmp_path, templates=ROOT / "templates", auto_off=True,
                              cfg=Config(walk_to_boss=True), boss_dist=9, button=button,
                              same_look=same_look)
    assert engine.completed == game.wins == 1
    assert game.keys.count("t") == 1


@pytest.mark.parametrize("fault", [{"no_arrows": True}, {"no_drag": True}, {"sensitivity": 2.5}])
def test_finds_a_portal_behind_the_camera(ocr, tmp_path, fault):
    import cv2
    art = cv2.imread(str(ROOT / "templates" / "portal.png"))
    game, engine, _ = play(ocr, tmp_path, templates=ROOT / "templates", portal=art, angle=1.75, **fault)
    assert engine.completed == game.wins == 1
    assert engine._turn_mode == ("keys" if "no_drag" in fault else "drag")


@pytest.mark.parametrize("choice", ["return", "next_world"])
def test_end_of_fight_uses_the_chosen_button(ocr, tmp_path, choice):
    game, engine, logs = play(ocr, tmp_path, cfg=Config(after_boss=choice))
    assert engine.completed == game.wins == 1 and engine.failures == 0
    assert game.left_by == choice


def test_reads_the_real_end_of_fight_screens(ocr, tmp_path):
    import cv2
    from macro.engine import Scan
    engine = Engine(Config(), SimGame(), Vision(Config(), ocr, ROOT / "templates"))

    def look(name, region=None):
        frame = cv2.imread(str(ROOT / "tests" / f"real_{name}.png"))
        return Scan(frame, engine.vision.read(frame, region))

    arena = look("arena")
    assert engine.in_arena(arena) and not engine.fight_over(arena) and not engine.end_buttons(arena)
    for name in ("lobby", "lobby2", "portal", "portal_behind"):
        assert not engine.in_arena(look(name)), name
    for name in ("defeated", "chest", "chest2", "results"):
        scan = look(name)
        assert engine.fight_over(scan) or "next_world" in engine.end_buttons(scan), name
        assert engine.read_hp(scan) is None and engine.find_boss(scan) is None, name
        assert bool(engine.end_buttons(scan)) == (name == "results"), name
        assert engine.blocked_word(scan) is None and engine.vision.auto_attack(scan.frame), name
    buttons = engine.end_buttons(look("results"))
    assert 340 < buttons["return"].center[0] < 805 < 930 < buttons["next_world"].center[0] < 1590


def test_wins_without_ever_reading_hp(ocr, tmp_path):
    import cv2
    art = cv2.imread(str(ROOT / "templates" / "portal.png"))
    button = cv2.imread(str(ROOT / "templates" / "auto_attack_off.png"))
    game, engine, _ = play(ocr, tmp_path, templates=ROOT / "templates", portal=art, button=button,
                           no_hp=True, auto_off=True)
    assert engine.completed == game.wins == 1 and engine.failures == 0
    assert game.keys.count("t") == 1


def test_fast_route_with_real_pictures(ocr, tmp_path):
    """Marker, portal and Auto button as in the game; the boss is out of range at the start."""
    import cv2
    art, button, icon = (cv2.imread(str(ROOT / "templates" / f"{n}.png"))
                         for n in ("portal", "auto_attack_off", "boss_icon"))
    game, engine, logs = play(ocr, tmp_path, templates=ROOT / "templates", portal=art, button=button,
                           icon=icon, auto_off=True, no_hp=True, boss_dist=12, angle=1.75, wins=2)
    assert engine.completed == game.wins == 2 and engine.failures == 0
    assert not [text for level, text in logs if level == "RETRY"]
    print("SIM SECONDS", round(game.t))


@pytest.mark.parametrize("chest", [(0, 45), (60, 30), (-90, 25), (180, 40), (-150, 30), (20, 5)])
def test_follows_arrows_to_the_chest(ocr, tmp_path, chest):
    import cv2
    art, icon = (cv2.imread(str(ROOT / "templates" / f"{n}.png")) for n in ("portal", "boss_icon"))
    game, engine, logs = play(ocr, tmp_path, templates=ROOT / "templates", portal=art, icon=icon,
                              chest=chest)
    assert engine.completed == game.wins == 1 and engine.failures == 0
    assert not game.moved_early                     # waits until the chest has appeared
    assert any("Chest opened" in text for _, text in logs)


def test_arrow_directions_on_real_screens():
    import cv2
    from macro.trail import find_trail
    # Degrees to the chest, judged by eye from the pictures: right +, left -, behind 180.
    expected = {"06": 180, "09": -120, "11": 150, "12": 150, "13": 110, "14": 100,
                "b02": 0, "b07": 90, "b08": -45, "b11": 110, "b12": -30,
                "d03": 123, "c11": 20, "c14": -120, "c15": 13, "c18": -120, "c22": 75}
    for name, angle in expected.items():
        trail = find_trail(cv2.imread(str(ROOT / "tests" / f"real_trail_{name}.png")))
        assert trail, name
        off = abs((trail.angle - angle + 180) % 360 - 180)
        assert off < 40, (name, trail.angle)
    # Before the chest there are no arrows; in c13 to c21 only sparkles that line up like some.
    for name in ("00", "02", "04", "c13", "c17", "c19", "c21", "d02"):
        assert find_trail(cv2.imread(str(ROOT / "tests" / f"real_trail_{name}.png"))) is None, name


def test_sparkles_and_a_fast_camera_do_not_cause_a_zigzag(ocr, tmp_path):
    import cv2
    art, icon = (cv2.imread(str(ROOT / "templates" / f"{n}.png")) for n in ("portal", "boss_icon"))
    game, engine, logs = play(ocr, tmp_path, templates=ROOT / "templates", portal=art, icon=icon,
                              chest=(60, 35), sparkles=True, overturn=1.4)
    assert engine.completed == game.wins == 1 and engine.failures == 0
    assert sum("Arrows lead" in text for _, text in logs) <= 6


def test_turns_straight_to_the_portal_the_second_time():
    from types import SimpleNamespace
    engine = Engine(Config(), None, None)
    full, state = 360 / 102, SimpleNamespace(at=0.0, turns=0)
    engine.sleep = lambda s: None

    def turn(amount):
        assert abs(amount) <= 1.2                    # what one drag can do
        state.at, state.turns = state.at + amount, state.turns + 1
    engine.turn = turn
    engine.game = SimpleNamespace(grab=lambda: None)
    for portal in (0.9, 1.7, 2.8):
        engine._portal_turn = 0.0
        engine.vision = SimpleNamespace(find_portal=lambda f: abs(
            (state.at - portal + full / 2) % full - full / 2) < 0.2, read=lambda *a: [])
        counts = []
        for _ in range(3):
            state.at, state.turns = 0.0, 0
            assert engine.look_for_portal()
            counts.append(state.turns)
        assert counts[1] <= 2 and counts[2] <= 2 < counts[0], (portal, counts)
    engine.vision = SimpleNamespace(find_portal=lambda f: False, read=lambda *a: [])
    assert not engine.look_for_portal() and engine._portal_turn == 0.0


def test_arrow_directions_in_the_desert():
    import cv2
    from macro.trail import find_trail
    expected = {"02": -45, "03": -85, "05": -110, "07": 95, "08": 85, "09": 45, "11": -25, "13": -80, "19": 60,
                "21": 30, "23": -45, "26": -150, "28": 140}
    for name, angle in expected.items():
        trail = find_trail(cv2.imread(str(ROOT / "tests" / f"real_desert_{name}.png")))
        assert trail, name
        assert abs((trail.angle - angle + 180) % 360 - 180) < 45, (name, trail.angle)
    assert find_trail(cv2.imread(str(ROOT / "tests" / "real_desert.png"))) is None


def test_recognises_the_opened_chest(ocr):
    import cv2
    from macro.vision import find_line
    cfg = Config()
    vision = Vision(cfg, ocr)
    for n, opened in (("d03", False), ("d06", True), ("d07", True), ("d08", True)):
        frame = cv2.imread(str(ROOT / "tests" / f"real_trail_{n}.png"))
        boxes = vision.read(frame, cfg.middle_region, cfg.ocr_canvas_quick)
        assert bool(find_line(boxes, cfg.continue_texts + cfg.reward_texts)) == opened, n
        assert opened == (find_line(boxes, cfg.chest_texts) is None), n
    assert find_line([Box("clcktocontinuem", 1, 0, 0, 9, 9)], cfg.continue_texts)
    assert not find_line([Box("Click to join", 1, 0, 0, 9, 9)], cfg.continue_texts)
