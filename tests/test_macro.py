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
                "b02": 0, "b07": 90, "b08": -45, "b11": 110, "b12": -30}
    for name, angle in expected.items():
        trail = find_trail(cv2.imread(str(ROOT / "tests" / f"real_trail_{name}.png")))
        assert trail, name
        off = abs((trail.angle - angle + 180) % 360 - 180)
        assert off < 40, (name, trail.angle)
    for name in ("00", "02", "04"):                 # before the chest: no arrows
        assert find_trail(cv2.imread(str(ROOT / "tests" / f"real_trail_{name}.png"))) is None, name
