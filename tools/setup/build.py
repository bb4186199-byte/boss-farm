"""Builds "Boss Farm Setup.exe".

    python -m venv build-env
    build-env\\Scripts\\pip install -r requirements.txt pyinstaller      (and install Inno Setup 6)
    build-env\\Scripts\\python tools\\setup\\build.py 1.0.0 <work folder>
"""
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def icon() -> None:
    """A green target on the app's dark background."""
    big = Image.new("RGBA", (1024, 1024))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle((32, 32, 992, 992), 220, fill="#171b24")
    d.ellipse((232, 232, 792, 792), outline="#2fbf71", width=80)
    for box in ((472, 130, 552, 390), (472, 634, 552, 894), (130, 472, 390, 552), (634, 472, 894, 552)):
        d.rounded_rectangle(box, 40, fill="#2fbf71")
    d.ellipse((452, 452, 572, 572), fill="#e8ebf2")
    big.resize((256, 256), Image.LANCZOS).save(HERE / "icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])


def guide() -> str:
    text = (ROOT / "READ ME FIRST.txt").read_text(encoding="utf-8")
    start, tabs = text.index("FIRST START"), text.index("TABS")
    return (text[:start] + "START\nOpen Boss Farm from the desktop or the Start menu. In Roblox, stand near the bosses.\n\n"
            + text[tabs:] + "\nYour settings and logs are in %LOCALAPPDATA%\\BossFarm. Its discord.json and phone.json are\n"
            "private: don't send them to anyone.\n").replace("\n", "\r\n")


def licences(target: Path) -> None:
    """The licences of everything inside."""
    target.mkdir()
    for dist in metadata.distributions():
        for f in dist.files or []:
            if f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "THIRDPARTY")):
                source = Path(dist.locate_file(f))
                if source.is_file():
                    shutil.copy(source, target / f"{dist.metadata['Name']} {f.name}{'' if f.suffix else '.txt'}")
    shutil.copy(HERE / "EasyOCR LICENSE.txt", target)
    shutil.copy(HERE / "CRAFT LICENSE.txt", target)
    python = Path(sys.base_prefix) / "LICENSE.txt"
    if python.exists():
        shutil.copy(python, target / "Python LICENSE.txt")


def main() -> None:
    version, work = sys.argv[1], Path(sys.argv[2]).resolve()
    icon()
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN", "--distpath", str(work / "dist"),
                    "--workpath", str(work / "build"), str(HERE / "Boss Farm.spec")], check=True)
    app = work / "dist" / "Boss Farm"
    (app / "Guide.txt").write_bytes(guide().encode("utf-8-sig"))
    licences(app / "Licences")
    iscc = next(p for p in (Path(os.environ["LOCALAPPDATA"]) / "Programs/Inno Setup 6/ISCC.exe",
                            Path("C:/Program Files (x86)/Inno Setup 6/ISCC.exe")) if p.exists())
    subprocess.run([str(iscc), "/Q", f"/DVersion={version}", f"/DSource={app}", f"/DOutput={work}",
                    str(HERE / "setup.iss")], check=True)
    print(work / "Boss Farm Setup.exe")


if __name__ == "__main__":
    main()
