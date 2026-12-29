"""The line to the page. In the browser ``js`` posts messages and waits for events in shared memory; elsewhere (tests with the
program's Python) nothing is shown and :data:`log` keeps what would have been sent."""
import json
import sys
import time

WEB = sys.platform == "emscripten"
if WEB:
    import js

ops: list = []  # what the page has to do, in order
bufs: list = []  # bytes that go with them (pictures, meshes)
log: list = []
answers = None  # (tests) callable(kind, args) -> answer of the page
dpr = 1.0
screen = [1500, 900]
acked = 0  # last event of the page that was handled


def send(*op):
    ops.append(op)


def attach(data) -> int:
    """Bytes for the next message; their number in it."""
    bufs.append(bytes(data) if not isinstance(data, bytes) else data)
    return len(bufs) - 1


def post():
    """Hand over everything collected."""
    global ops, bufs
    if not ops:
        return
    o, b = ops, bufs
    ops, bufs = [], []
    if WEB:
        js.qtPost(json.dumps([acked, o], separators=(",", ":"), default=_q_plain), b)
    else:
        log.append(json.loads(json.dumps(o, default=_q_plain)))


def _q_plain(v):
    import numpy as np
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


def ask(kind, *args):
    """A question the page answers at once (sizes, positions): this worker waits for it."""
    if not WEB:
        return answers(kind, args) if answers else None
    from .QtWidgets import flush
    flush()
    return json.loads(js.qtAsk(json.dumps([kind, *args], default=_q_plain)))


def wait(timeout_s):
    """Events of the page: waits up to ``timeout_s`` (None: until one comes); a list of [number, id, type, data]."""
    if not WEB:
        if timeout_s:
            time.sleep(min(timeout_s, 0.02))
        return []
    text = js.qtWait(-1 if timeout_s is None else timeout_s * 1000)
    return json.loads(text) if text else []


_widths: dict = {}


def text_width(font, text) -> float:
    """Width of ``text`` in the CSS font ``font`` [px]."""
    k = (font, text)
    w = _widths.get(k)
    if w is None:
        if WEB:
            w = js.qtTextWidth(font, text)
        else:
            px = float(font.split("px")[0].split()[-1])
            w = sum(0.3 if c in " iljt.,:;'|![]()" else 0.62 if c.isupper() or c.isdigit() is False and c in "mwMW" else 0.52
                    for c in text) * px
        if len(_widths) > 20000:
            _widths.clear()
        _widths[k] = w
    return w
