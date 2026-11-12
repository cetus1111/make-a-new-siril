"""What is carried when image files are dragged out of the library: the files, in a form only this program recognises.

A drag from the library carries the file paths twice: as an `application/x-astrokit-images` list (so the tab bar can tell
a library drag from any other file drag and open every file in a tab of its own) and as ordinary file URLs (so dropping
on the viewer opens the first file there, and other programs see files).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QMimeData, QUrl

IMAGES_MIME = "application/x-astrokit-images"


def pack_paths(paths: Iterable[str | Path]) -> QMimeData:
    paths = [str(p) for p in paths]
    mime = QMimeData()
    mime.setData(IMAGES_MIME, json.dumps(paths, ensure_ascii=False).encode("utf-8"))
    mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
    return mime


def unpack_paths(mime: QMimeData) -> list[str]:
    """The paths of a library drag (empty for any other drag)."""
    if mime is None or not mime.hasFormat(IMAGES_MIME):
        return []
    try:
        names = json.loads(bytes(mime.data(IMAGES_MIME)).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return []
    return [n for n in names if isinstance(n, str)]
