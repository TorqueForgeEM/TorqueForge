from .QtCore import QObject, QRectF, QSize
from .QtGui import QPainter, QPixmap


class QSvgRenderer(QObject):
    def __init__(self, *a):
        super().__init__()
        v = a[0] if a else None
        self.p = QPixmap()
        self.p.load(v) if isinstance(v, str) else self.p.loadFromData(v) if v else None

    def isValid(self): return not self.p.isNull()
    def defaultSize(self): return QSize(self.p.width(), self.p.height())
    def viewBoxF(self): return QRectF(0, 0, self.p.width(), self.p.height())
    def render(self, painter: QPainter, rect=None):
        r = QRectF(rect) if rect is not None else QRectF(0, 0, painter.dev.width(), painter.dev.height())
        painter.drawPixmap(r, self.p)
