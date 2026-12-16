"""The image canvas, the histogram and the automatic tool controls."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)

from processing.adjust import histogram
from processing.common import gray8, load_image
from .theme import ACCENT, BG, MUTED

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"


def to_qimage(a):
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888).copy()


class Canvas(QWidget):
    """Shows an image with zoom (wheel), pan (drag) and a before/after divider."""
    dropped = Signal(str)
    open_clicked = Signal()

    def __init__(self, hint=""):
        super().__init__()
        self.hint = hint
        self.before = self.after = None
        self.compare, self.split = False, 0.5
        self.zoom, self.center = None, QPointF()     # zoom None = fit to window
        self._drag = None
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumSize(200, 160)

    def set_images(self, after, before=None):
        old = self.after.size() if self.after else None
        self.after = to_qimage(after) if after is not None else None
        self.before = to_qimage(before) if before is not None else None
        if self.after and self.after.size() != old:
            self.fit()
        self.update()

    def set_compare(self, on):
        self.compare = on
        self.update()

    def fit(self):
        self.zoom = None
        self.update()

    def _scale(self):
        if self.zoom:
            return self.zoom
        w, h = self.after.width(), self.after.height()
        return max(0.01, min((self.width() - 24) / w, (self.height() - 24) / h, 8))

    def _rect(self):
        s = self._scale()
        w, h = self.after.width() * s, self.after.height() * s
        c = QPointF(self.width() / 2, self.height() / 2)
        if self.zoom:
            c += self.center
        return QRectF(c.x() - w / 2, c.y() - h / 2, w, h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        if not self.after:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, self.hint)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self._scale() < 2)
        r = self._rect()
        p.drawImage(r, self.after)
        if self.compare and self.before:
            x = r.left() + r.width() * self.split
            p.save()
            p.setClipRect(QRectF(r.left(), r.top(), x - r.left(), r.height()))
            p.drawImage(r, self.before)
            p.restore()
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor("white"), 2))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setBrush(QColor(ACCENT))
            p.drawEllipse(QPointF(x, r.center().y()), 9, 9)
            for text, bx in (("Before", r.left() + 8), ("After", r.right() - 68)):
                box = QRectF(bx, r.top() + 8, 60, 24)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 170))
                p.drawRoundedRect(box, 4, 4)
                p.setPen(QColor("white"))
                p.drawText(box, Qt.AlignCenter, text)

    def wheelEvent(self, e):
        if not self.after:
            return
        r, old = self._rect(), self._scale()
        new = min(32.0, max(0.03, old * (1.2 if e.angleDelta().y() > 0 else 1 / 1.2)))
        pos = e.position()
        mid = QPointF(self.width() / 2, self.height() / 2)
        self.center = pos + (r.center() - pos) * (new / old) - mid   # keep the point under the mouse
        self.zoom = new
        self.update()

    def _near_split(self, pos):
        if not (self.after and self.compare and self.before):
            return False
        r = self._rect()
        return abs(pos.x() - (r.left() + r.width() * self.split)) < 14

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if not self.after:
            self.open_clicked.emit()
        else:
            self._drag = "split" if self._near_split(e.position()) else e.position()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag == "split":
            r = self._rect()
            self.split = min(1, max(0, (pos.x() - r.left()) / r.width()))
            self.update()
        elif self._drag is not None:
            if self.zoom is None:
                self.zoom, self.center = self._scale(), QPointF()
            self.center += pos - self._drag
            self._drag = pos
            self.update()
        else:
            self.setCursor(Qt.SplitHCursor if self._near_split(pos) else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _):
        self._drag = None

    def mouseDoubleClickEvent(self, _):
        self.fit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        path = e.mimeData().urls()[0].toLocalFile()
        if path:
            self.dropped.emit(path)


class Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.curves = []
        self.setMinimumHeight(150)

    def set_image(self, img):
        self.curves = []
        if img is not None:
            for ch, col in ((gray8(img), "#8d949c"), (img[..., 0], "#f0645c"),
                            (img[..., 1], "#5fce7f"), (img[..., 2], "#5b9df5")):
                h = histogram(ch).astype(float)
                self.curves.append((np.sqrt(h / max(h.max(), 1)), col))   # sqrt keeps small counts visible
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(10, 6, -10, -20)
        p.fillRect(r, QColor(BG))
        for i, (h, col) in enumerate(self.curves):
            pts = [QPointF(r.left() + x / 255 * r.width(), r.bottom() - v * r.height()) for x, v in enumerate(h)]
            c = QColor(col)
            if i == 0:
                c.setAlpha(90)
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawPolygon(QPolygonF([r.bottomLeft(), *pts, r.bottomRight()]))
            else:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(c, 1.3))
                p.drawPolyline(QPolygonF(pts))
        p.setPen(QColor(MUTED))
        for v in (0, 64, 128, 192, 255):
            x = r.left() + v / 255 * r.width()
            p.drawText(QRectF(x - 20, r.bottom() + 2, 40, 16), Qt.AlignCenter, str(v))


class ParamControl(QWidget):
    """One labelled control, built from a registry.P description."""
    changed = Signal()

    def __init__(self, param):
        super().__init__()
        self.p = param
        self._value = None
        self.folder = ""
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 2, 0, 6)
        box.setSpacing(3)
        k = param.kind
        if k == "bool":
            self.w = QCheckBox(param.label)
            self.w.setChecked(param.default)
            self.w.toggled.connect(lambda _: self.changed.emit())
            box.addWidget(self.w)
            return
        row = QHBoxLayout()
        row.addWidget(QLabel(param.label))
        box.addLayout(row)
        if k in ("int", "float"):
            self.num = QLabel()
            self.num.setStyleSheet(f"color: {ACCENT}; font-weight: 600;")
            row.addStretch()
            row.addWidget(self.num)
            self.w = QSlider(Qt.Horizontal)
            self.w.setRange(0, round((param.hi - param.lo) / param.step))
            self.w.setValue(round((param.default - param.lo) / param.step))
            self.w.valueChanged.connect(self._slid)
            self._show()
        elif k == "choice":
            self.w = QComboBox()
            for o in param.options:
                self.w.addItem(str(o), o)
            self.w.setCurrentIndex(param.options.index(param.default))
            self.w.currentIndexChanged.connect(lambda _: self.changed.emit())
        elif k == "text":
            self.w = QLineEdit(param.default)
            self.w.textChanged.connect(lambda _: self.changed.emit())
        else:
            self.w = QPushButton("Choose image…" if k == "image" else "Choose images…")
            self.w.clicked.connect(self._choose)
        box.addWidget(self.w)

    def _slid(self, _):
        self._show()
        self.changed.emit()

    def _show(self):
        v = self.value()
        self.num.setText(f"{v:.2f}".rstrip("0").rstrip(".") if self.p.kind == "float" else str(v))

    def _choose(self):
        if self.p.kind == "image":
            path, _ = QFileDialog.getOpenFileName(self, self.p.label, self.folder, IMAGE_FILTER)
            paths = [path] if path else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(self, self.p.label, self.folder, IMAGE_FILTER)
        if paths:
            self.load(paths)

    def load(self, paths):
        try:
            imgs = [load_image(x) for x in paths]
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Could not open", str(e))
            return
        if self.p.kind == "image":
            self._value = imgs[0]
            self.w.setText(Path(paths[0]).name)
        else:
            self._value = imgs
            self.w.setText(f"{len(imgs)} image{'s' if len(imgs) != 1 else ''} chosen")
        self.changed.emit()

    def value(self):
        k = self.p.kind
        if k == "bool":
            return self.w.isChecked()
        if k in ("int", "float"):
            v = self.p.lo + self.w.value() * self.p.step
            return int(round(v)) if k == "int" else round(v, 4)
        if k == "choice":
            return self.w.currentData()
        if k == "text":
            return self.w.text()
        return self._value
