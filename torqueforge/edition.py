"""Build edition and the time backstop compiled into it.

``packaging/build.ps1`` generates the module ``torqueforge_edition`` and builds it into the packaged executable
(both editions). It carries::

    EDITION      = "demo" | "full"
    CLOCK_SECRET = "<hex>"          # keys the clock-rollback HMAC
    EXPIRES      = "YYYY-MM-DD"     # demo only: hard backstop; the program refuses to run after this date

Without that module (source checkouts, ``uv run torqueforge``) this is the full edition. The full edition asks for no
license key; the demo requires a matching, unexpired one at every start (``torqueforge.licensing``). The checks run on
the user's computer, so they keep honest users to the agreed terms but are no copy protection against a determined
attacker. Turning the clock back is detected for time-limited licenses: the latest date seen is stored (with an
HMAC) in the user settings, and an earlier clock afterwards is refused.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac

try:
    import torqueforge_edition as _cfg  # generated for packaged builds only
except ImportError:
    _cfg = None

CLOCK_TOLERANCE = dt.timedelta(days=1)  # time zone changes, small clock corrections
SEEN_KEY = "license/seen"


def build_edition() -> str:
    return getattr(_cfg, "EDITION", "full") if _cfg else "full"


def is_demo() -> bool:
    return build_edition() == "demo"


def backstop() -> dt.date | None:
    """Demo builds: the last day the program runs at all, regardless of the license (inclusive)."""
    stamp = getattr(_cfg, "EXPIRES", "") if _cfg else ""
    return dt.date.fromisoformat(stamp) if stamp else None


def backstop_text() -> str:
    """The backstop for the interface, unambiguous in every language: "2026-12-01" (ISO 8601)."""
    d = backstop()
    return d.isoformat() if d else ""


def past_backstop(today: dt.date | None = None) -> bool:
    d = backstop()
    return d is not None and (today or dt.date.today()) > d


def _clock_secret() -> bytes:
    hex_secret = getattr(_cfg, "CLOCK_SECRET", "") if _cfg else ""
    return bytes.fromhex(hex_secret) if hex_secret else b"source-checkout"


def _seen_mac(stamp: str) -> str:
    return hmac.new(_clock_secret() + b"/clock", stamp.encode("ascii"), hashlib.sha256).hexdigest()


def check_clock(settings, now: dt.datetime | None = None) -> bool:
    """False if the clock was turned back behind the latest time seen (or that record was tampered with);
    otherwise records ``now`` as the latest time. ``settings``: a ``QSettings``."""
    now = now or dt.datetime.now(dt.UTC)
    stored = settings.value(SEEN_KEY, "")
    if stored:
        stamp, _, mac = str(stored).partition("|")
        if not hmac.compare_digest(mac, _seen_mac(stamp)):
            return False
        try:
            seen = dt.datetime.fromisoformat(stamp)
        except ValueError:
            return False
        if now < seen - CLOCK_TOLERANCE:
            return False
        if now <= seen:
            return True
    stamp = now.isoformat(timespec="seconds")
    settings.setValue(SEEN_KEY, f"{stamp}|{_seen_mac(stamp)}")
    return True


def title_suffix() -> str:
    """Appended to the main window title."""
    if is_demo():
        return f" – Demo (valid until {backstop_text()})"
    return ""
