"""Status texts of the 3D runs that also carry the count they report (no text parsing in the front ends)."""

from __future__ import annotations


class StepText(str):
    """A status text with ``done`` of ``total`` solutions of the analysis ``part`` ("" – the study that runs). A plain
    string for everyone who only shows it; survives the pipe of the 3D processes."""

    def __new__(cls, text: str, done: int = 0, total: int = 0, part: str = ""):
        self = super().__new__(cls, text)
        self.done, self.total, self.part = int(done), int(total), part
        return self


def prefixed(prefix: str, text: str, part: str = "") -> str:
    """``prefix + text`` with the count of ``text`` kept (``part``: the analysis part it belongs to)."""
    if isinstance(text, StepText):
        return StepText(prefix + text, text.done, text.total, part or text.part)
    return prefix + text
