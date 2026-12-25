# PyInstaller recipe. Run through tools/setup/build.py.
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent.parent
a = Analysis(
    [str(root / "main.py")],
    pathex=[str(root)],
    binaries=collect_dynamic_libs("onnxruntime"),
    datas=[(str(p), "templates") for p in (root / "templates").glob("*.png") if not p.stem.startswith("portal_my")]
    + [(str(root / "models" / n), "models") for n in ("detector.onnx", "recognizer.onnx", "letters.json")]
    + collect_data_files("customtkinter"),
    hiddenimports=["win32timezone"],
    excludes=["torch", "torchvision", "easyocr", "pytesseract", "matplotlib", "scipy", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="Boss Farm", console=False, upx=False,
          icon=str(Path(SPECPATH) / "icon.ico"))
coll = COLLECT(exe, a.binaries, a.datas, name="Boss Farm", upx=False)
