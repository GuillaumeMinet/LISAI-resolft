"""Cross-platform, opt-in cancellation for GUI-owned Python subprocesses.

The Qt host sets ``LISAI_CANCEL_FILE`` only for its launched worker. Calling
``request_cancel`` creates that file; the worker polls at safe boundaries and
writes an acknowledgement before raising ``KeyboardInterrupt``. Neither Qt nor
POSIX signals are required in the numerical/training code.
"""
from __future__ import annotations

import os
from pathlib import Path

CANCEL_FILE_ENV = "LISAI_CANCEL_FILE"


def acknowledgement_path(request_file: str | Path) -> Path:
    return Path(str(request_file) + ".ack")


def request_cancel(request_file: str | Path) -> None:
    """Ask the worker to stop; safe even if it has not started yet."""
    Path(request_file).touch()


def is_cancel_acknowledged(request_file: str | Path) -> bool:
    return acknowledgement_path(request_file).is_file()


def check_cancelled() -> None:
    """Interrupt at a safe boundary when the owning GUI requested cancellation.

    The acknowledgement is best effort: interruption must still work if its
    directory becomes inaccessible. Without the opt-in env var this is a no-op.
    """
    path = os.environ.get(CANCEL_FILE_ENV)
    if path and Path(path).is_file():
        try:
            acknowledgement_path(path).touch()
        except OSError:
            pass
        raise KeyboardInterrupt("LISAI stop requested")
