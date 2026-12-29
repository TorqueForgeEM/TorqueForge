"""The part of pyqtgraph's 3D view the program uses, drawn by the page with WebGL (the camera moves there, without Python)."""
from PySide6.QtGui import QColor, QVector3D


class Vector(QVector3D):
    pass


def getConfigOption(_q_n): return "k"
def setConfigOptions(**_q_k): pass
setConfigOption = lambda *_q_a: None
mkColor = QColor
