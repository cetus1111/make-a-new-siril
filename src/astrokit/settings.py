"""The application's own settings, remembered between sessions in `settings.json`.

Today that is the workspace: the folder where work starts. File dialogs open there and the results of a run
are collected under it. The file lives in the per-user application data folder (`%APPDATA%\\Astrokit`, or
the folder named by the ASTROKIT_DATA_DIR environment variable) next to the image library. There is no
Qt in this module, so it can be used and tested without a window.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

OUTPUT_FOLDER_NAME = "astrokit_output"


def data_dir() -> Path:
    """Where the application keeps its files (ASTROKIT_DATA_DIR overrides the per-user application data folder)."""
    return Path(os.environ.get("ASTROKIT_DATA_DIR") or (Path(os.environ.get("APPDATA") or Path.home()) / "Astrokit"))


def settings_path() -> Path:
    return data_dir() / "settings.json"


def load() -> dict:
    """The saved settings; an unreadable or missing file means none (the defaults)."""
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save(values: dict) -> None:
    """Write the settings; a failure (read-only disk, ...) must not stop the application, so it is ignored."""
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def session_path() -> Path:
    return data_dir() / "session.json"


def load_session() -> dict | None:
    """The tabs of the last session (see `ViewerWindow.session_state`), or None."""
    try:
        data = json.loads(session_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("tabs"), list) and data["tabs"] else None


def save_session(state: dict) -> None:
    """Remember the tabs; like `save`, a failure is ignored."""
    path = session_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


def workspace() -> Path | None:
    """The workspace folder, or None when none is set or the saved folder no longer exists."""
    text = load().get("workspace")
    if not text:
        return None
    folder = Path(text)
    return folder if folder.is_dir() else None


def set_workspace(folder: str | Path | None) -> None:
    """Remember `folder` as the workspace (None clears it). The folder must exist."""
    values = load()
    if folder is None or str(folder).strip() == "":
        values.pop("workspace", None)
    else:
        path = Path(folder)
        if not path.is_dir():
            raise ValueError(f"작업 폴더가 존재하지 않습니다: {path}")
        values["workspace"] = str(path.resolve())
    save(values)


def start_folder(preferred: str | Path | None = None) -> str:
    """The folder a file dialog should open in: `preferred` if it exists, else the workspace, else "" (system default).

    `preferred` may be a file (its folder is used) or a folder, and may be empty or not exist.
    """
    if preferred:
        path = Path(preferred)
        candidate = path if path.is_dir() else path.parent
        if str(candidate) not in ("", ".") and candidate.is_dir():
            return str(candidate)
    space = workspace()
    return str(space) if space else ""


def default_output_folder(frames_folder: str | Path) -> Path:
    """Where a run on frames from `frames_folder` saves its results by default.

    Without a workspace that is `astrokit_output` next to the frames. With one, results of every target are
    collected in `<workspace>/astrokit_output/<name of the frames' folder>`, so two targets never share
    (and overwrite) one stack.fits.
    """
    frames_folder = Path(frames_folder)
    space = workspace()
    if space is None:
        return frames_folder / OUTPUT_FOLDER_NAME
    name = frames_folder.name or "output"
    return space / OUTPUT_FOLDER_NAME / name
