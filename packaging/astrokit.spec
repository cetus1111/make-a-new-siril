# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe: a folder with Astrokit.exe (onedir). Build with packaging\\build_exe.ps1.

Why a folder and not one file: a one-file exe unpacks itself into a temporary folder at every start (slow, and virus
scanners dislike it); a folder starts at once and can be zipped or wrapped by an installer.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).parent
src = root / "src"

hiddenimports = collect_submodules("astrokit")
datas = collect_data_files("astrokit")  # the icon (astrokit/gui/assets)

# Parts of the libraries that this program never uses: leaving them out keeps the folder several hundred MB smaller.
excludes = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQml",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization",
    "PySide6.QtBluetooth", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtNfc", "PySide6.QtPositioning",
    "astropy.visualization",  # the plotting part of astropy needs matplotlib
    "tkinter", "matplotlib", "IPython", "pytest", "sphinx", "notebook",
]

a = Analysis(
    [str(root / "packaging" / "astrokit_exe.py")],
    pathex=[str(src)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(root / "packaging" / "hooks")],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Astrokit",
    console=False,  # a window program: no black console window behind it
    icon=str(src / "astrokit" / "gui" / "assets" / "astrokit.ico"),
    upx=False,  # compressed executables are flagged by virus scanners much more often
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Astrokit")
