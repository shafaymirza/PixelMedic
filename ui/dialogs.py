"""Dialogs for the standout features."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QTextBrowser, QVBoxLayout)

from .theme import ACCENT, BAD, GOOD, MUTED
from .widgets import Canvas


class PasswordDialog(QDialog):
    def __init__(self, parent, title, text, confirm=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(440)
        box = QVBoxLayout(self)
        info = QLabel(text)
        info.setWordWrap(True)
        box.addWidget(info)
        self.edit = QLineEdit()
        self.edit.setEchoMode(QLineEdit.Password)
        self.edit.setPlaceholderText("Password")
        box.addWidget(self.edit)
        self.again = None
        if confirm:
            self.again = QLineEdit()
            self.again.setEchoMode(QLineEdit.Password)
            self.again.setPlaceholderText("Type it again")
            self.again.textChanged.connect(self._check)
            box.addWidget(self.again)
        show = QCheckBox("Show password")
        show.toggled.connect(self._show)
        box.addWidget(show)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Continue")
        self.ok.setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.edit.textChanged.connect(self._check)
        self._check()

    def _show(self, on):
        for e in (self.edit, self.again):
            if e:
                e.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password)

    def _check(self):
        t = self.edit.text()
        self.ok.setEnabled(bool(t) and (self.again is None or self.again.text() == t))

    def password(self):
        return self.edit.text()


def _pane(title, img, colour=None):
    col = QVBoxLayout()
    lab = QLabel(title)
    lab.setAlignment(Qt.AlignCenter)
    lab.setStyleSheet(f"font-weight: 600; padding: 4px;{' color: ' + colour + ';' if colour else ''}")
    c = Canvas()
    c.setAcceptDrops(False)
    c.set_images(img)
    col.addWidget(lab)
    col.addWidget(c, 1)
    return col


class HealDialog(QDialog):
    """Received image | what was edited | restored image."""

    def __init__(self, parent, img, report):
        super().__init__(parent)
        self.setWindowTitle("Protect & Heal: result")
        self.resize(1300, 720)
        box = QVBoxLayout(self)
        head = QLabel("This image is authentic" if report.intact else "This image was edited")
        head.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {GOOD if report.intact else BAD};")
        msg = QLabel(report.message)
        msg.setWordWrap(True)
        box.addWidget(head)
        box.addWidget(msg)
        row = QHBoxLayout()
        if report.intact:
            row.addLayout(_pane("Verified image", img))
        else:
            row.addLayout(_pane("1. Received", img), 1)
            row.addLayout(_pane("2. What was edited", report.overlay, BAD), 1)
            row.addLayout(_pane("3. Healed", report.healed, GOOD), 1)
        box.addLayout(row, 1)
        foot = QHBoxLayout()
        if not report.intact:
            note = QLabel("Healed areas are rebuilt at reduced detail from copies hidden elsewhere in the image."
                          + (" Purple marks blocks whose copies were also destroyed." if report.lost.any() else ""))
            note.setStyleSheet(f"color: {MUTED};")
            note.setWordWrap(True)
            foot.addWidget(note, 1)
        else:
            foot.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        foot.addWidget(close)
        if not report.intact:
            use = QPushButton("Use the healed image")
            use.setProperty("primary", True)
            use.clicked.connect(self.accept)
            foot.addWidget(use)
        box.addLayout(foot)


class AutoFixDialog(QDialog):
    def __init__(self, parent, before, after, findings):
        super().__init__(parent)
        self.setWindowTitle("Auto-fix: diagnosis")
        self.resize(1200, 700)
        box = QVBoxLayout(self)
        n = len(findings)
        head = QLabel(f"Found {n} problem{'s' if n != 1 else ''}" if n else "No problems found")
        head.setStyleSheet("font-size: 20px; font-weight: 700;")
        box.addWidget(head)
        row = QHBoxLayout()
        c = Canvas()
        c.setAcceptDrops(False)
        c.set_images(after, before)
        c.set_compare(bool(findings))
        row.addWidget(c, 3)
        text = QTextBrowser()
        html = "".join(
            f"<h3 style='color:{ACCENT};margin-bottom:2px'>{i}. {f.problem.replace('&', '&amp;')}</h3>"
            f"<p style='margin-top:0'><b>Evidence:</b> {f.evidence}.<br><b>Fix:</b> {f.action}.<br>"
            f"<span style='color:{MUTED}'>{f.reason}</span></p>" for i, f in enumerate(findings, 1))
        text.setHtml(html or "<p>Noise, lighting, contrast, brightness and sharpness all look normal, "
                             "so nothing was changed.</p>")
        row.addWidget(text, 2)
        box.addLayout(row, 1)
        foot = QHBoxLayout()
        foot.addStretch()
        close = QPushButton("Cancel" if findings else "Close")
        close.clicked.connect(self.reject)
        foot.addWidget(close)
        if findings:
            ok = QPushButton("Apply these fixes")
            ok.setProperty("primary", True)
            ok.clicked.connect(self.accept)
            foot.addWidget(ok)
        box.addLayout(foot)
