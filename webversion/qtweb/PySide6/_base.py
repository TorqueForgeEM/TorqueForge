"""Enumerations, keyword arguments of constructors."""
import enum
from ._enums import DATA


def enums(cls):
    """Give ``cls`` its enumerations, with their members also on the class itself (Qt.AlignLeft)."""
    for name, (kind, members) in DATA.get(cls.__name__, {}).items():
        E = (enum.IntFlag if kind == "F" else enum.IntEnum)(name, {k: v for k, v in members.items() if isinstance(v, int)})
        E.__module__, E.__qualname__ = cls.__module__, f"{cls.__name__}.{name}"
        setattr(cls, name, E)
        for k, v in E.__members__.items():
            if not hasattr(cls, k):
                setattr(cls, k, v)
    return cls


def apply_kwargs(obj, kwargs):
    """QTimer(self, singleShot=True, timeout=slot): properties by their setter, signals connected."""
    from .QtCore import SignalInstance
    for k, v in kwargs.items():
        s = getattr(obj, k, None)
        if isinstance(s, SignalInstance):
            s.connect(v)
        else:
            getattr(obj, "set" + k[0].upper() + k[1:])(v)
