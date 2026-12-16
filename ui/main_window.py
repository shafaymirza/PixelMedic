"""The editor window."""
import traceback
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea, QSplitter, QTabWidget,
                               QTextBrowser, QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from features import autofix, selfheal
from processing import analyze
from processing.common import load_image, luminance, save_image
from registry import CATEGORIES, TOOLS
from .dialogs import AutoFixDialog, HealDialog, PasswordDialog
from .theme import ACCENT, MUTED
from .widgets import IMAGE_FILTER, Canvas, Histogram, ParamControl

HISTORY_LIMIT = 25
SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@dataclass
class Step:
    name: str
    image: np.ndarray
    protected: bool = False


class _Signals(QObject):
    done = Signal(int, object, object)      # ticket, result, error text


class Job(QRunnable):
    """Runs one tool in the background so the window never freezes."""

    def __init__(self, ticket, fn):
        super().__init__()
        self.ticket, self.fn, self.sig = ticket, fn, _Signals()
        self.setAutoDelete(False)

    def run(self):
        try:
            self.sig.done.emit(self.ticket, self.fn(), None)
        except ValueError as e:              # an expected problem, already worded for the user
            self.sig.done.emit(self.ticket, None, str(e))
        except Exception as e:
            traceback.print_exc()
            self.sig.done.emit(self.ticket, None, f"Something went wrong: {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1440, 860)
        self.path = None
        self.history, self.pos, self.saved_step = [], -1, None
        self.tool, self.controls, self.preview = None, [], None
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.recent_jobs = deque(maxlen=4)            # keeps finished jobs alive until their thread lets go
        self.ticket, self.job, self.waiting, self.apply_next = 0, None, False, False
        self.timer = QTimer(self, singleShot=True, interval=70)
        self.timer.timeout.connect(self._start_preview)
        self._build()
        self._show_tool(None)

    # ------------------------------------------------------------- building
    def _build(self):
        bar = QToolBar(movable=False)
        bar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(bar)
        self.setContextMenuPolicy(Qt.NoContextMenu)
        self.act = {}

        def add(key, text, slot, tip, shortcut=None, hero=False, checkable=False):
            a = QAction(text, self, checkable=checkable)
            a.setToolTip(tip + (f" ({shortcut})" if shortcut else ""))
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            (a.toggled if checkable else a.triggered).connect(slot)
            bar.addAction(a)
            if hero:
                bar.widgetForAction(a).setProperty("hero", True)
            self.act[key] = a

        add("open", "Open", lambda: self.open_dialog(), "Open an image", "Ctrl+O")
        add("save", "Save as", lambda: self.save(), "Save the image", "Ctrl+S")
        add("log", "Save edit log", lambda: self.save_log(), "Save the list of edits as a text file")
        bar.addSeparator()
        add("undo", "Undo", lambda: self.go(self.pos - 1), "Undo", "Ctrl+Z")
        add("redo", "Redo", lambda: self.go(self.pos + 1), "Redo", "Ctrl+Y")
        add("reset", "Reset", lambda: self.go(0), "Back to the original (you can redo)")
        bar.addSeparator()
        add("compare", "Before / after", lambda on: self.canvas.set_compare(on), "Drag the divider to compare",
            "Ctrl+B", checkable=True)
        add("fit", "Fit", lambda: self.canvas.fit(), "Fit the image to the window", "Ctrl+0")
        bar.addSeparator()
        add("autofix", "Auto-fix", lambda: self.auto_fix(), "Find out what is wrong with the photo and repair it", hero=True)
        add("protect", "Protect", lambda: self.protect(), "Hide self-healing data in the image", hero=True)
        add("heal", "Verify && heal", lambda: self.heal(), "Check for edits and restore the original content", hero=True)

        # left: tools
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(8, 8, 4, 8)
        self.search = QLineEdit(placeholderText="Search tools", clearButtonEnabled=True)
        self.search.textChanged.connect(self._filter)
        self.tree = QTreeWidget(headerHidden=True, indentation=12)
        for c in CATEGORIES:
            top = QTreeWidgetItem(self.tree, [c])
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            top.setFlags(Qt.ItemIsEnabled)
            for i, t in enumerate(TOOLS):
                if t.category == c:
                    it = QTreeWidgetItem(top, [t.name])
                    it.setData(0, Qt.UserRole, i)
                    it.setToolTip(0, f"{t.name} ({t.lab})")
        self.tree.expandAll()
        self.tree.currentItemChanged.connect(self._picked)
        self.tree.itemClicked.connect(self._clicked)
        lv.addWidget(self.search)
        lv.addWidget(self.tree)

        # middle: picture
        self.canvas = Canvas("Click to open an image, or drop one here")
        self.canvas.dropped.connect(self.open_path)
        self.canvas.open_clicked.connect(self.open_dialog)

        # right: controls on top, information below
        self.title = QLabel(wordWrap=True)
        self.title.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.badge = QLabel()
        self.badge.setStyleSheet(f"color: {ACCENT};")
        self.hint = QLabel(wordWrap=True)
        self.hint.setProperty("muted", True)
        self.form = QVBoxLayout()
        self.apply_btn, self.cancel_btn = QPushButton("Apply"), QPushButton("Cancel")
        self.apply_btn.setProperty("primary", True)
        self.apply_btn.clicked.connect(self.apply)
        self.cancel_btn.clicked.connect(self.cancel)
        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(12, 10, 12, 6)
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        head.addWidget(self.badge)
        iv.addLayout(head)
        iv.addWidget(self.hint)
        iv.addLayout(self.form)
        iv.addStretch()
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        panel = QWidget()
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(scroll, 1)
        btns = QHBoxLayout()
        btns.setContentsMargins(12, 4, 12, 10)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.apply_btn, 1)
        pv.addLayout(btns)

        self.hist = Histogram()
        self.metrics = QLabel(wordWrap=True)
        self.metrics.setProperty("muted", True)
        info = QWidget()
        nv = QVBoxLayout(info)
        nv.setContentsMargins(8, 8, 8, 8)
        nv.addWidget(self.hist, 1)
        nv.addWidget(self.metrics)
        self.explain = QTextBrowser()
        self.steps = QListWidget()
        self.steps.itemClicked.connect(lambda it: self.go(self.steps.row(it)))
        self.tabs = QTabWidget()
        self.tabs.addTab(info, "Histogram")
        self.tabs.addTab(self.explain, "Explain")
        self.tabs.addTab(self.steps, "History")
        right = QSplitter(Qt.Vertical)
        right.addWidget(panel)
        right.addWidget(self.tabs)
        right.setSizes([430, 380])
        right.setChildrenCollapsible(False)
        right.setMinimumWidth(300)

        main = QSplitter()
        for w in (left, self.canvas, right):
            main.addWidget(w)
        main.setSizes([235, 860, 345])
        main.setStretchFactor(1, 1)
        main.setChildrenCollapsible(False)
        self.setCentralWidget(main)
        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)

    def _filter(self, text):
        text = text.lower().strip()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            shown = 0
            for j in range(top.childCount()):
                hit = text in top.child(j).text(0).lower() or text in top.text(0).lower()
                top.child(j).setHidden(not hit)
                shown += hit
            top.setHidden(not shown)

    # ---------------------------------------------------------------- state
    @property
    def image(self):
        return self.history[self.pos].image if self.history else None

    def _commit(self, name, img, protected=False):
        self.history = self.history[:self.pos + 1] + [Step(name, img, protected)]
        if len(self.history) > HISTORY_LIMIT:
            del self.history[1]                       # always keep the original at position 0
        self.pos = len(self.history) - 1
        self.preview = None
        self._refresh()

    def go(self, i):
        if self.history and 0 <= i < len(self.history):
            self._stop_preview()
            self.pos = i
            self._refresh()
            self._request()

    def _refresh(self):
        has = bool(self.history)
        img = self.preview if self.preview is not None else self.image
        before = None
        if has:
            before = self.image if self.preview is not None else self.history[0].image
            if before.shape != img.shape:
                before = None                         # cannot be compared pixel by pixel
        self.canvas.set_images(img, before)
        self.hist.set_image(img)
        for k in ("save", "log", "compare", "fit", "autofix", "protect", "heal"):
            self.act[k].setEnabled(has)
        self.act["undo"].setEnabled(self.pos > 0)
        self.act["reset"].setEnabled(self.pos > 0)
        self.act["redo"].setEnabled(has and self.pos < len(self.history) - 1)
        self.apply_btn.setEnabled(has and self.tool is not None)
        self.steps.clear()
        self.steps.addItems([s.name for s in self.history])
        self.steps.setCurrentRow(self.pos)
        self._metrics(img)
        name = Path(self.path).name if self.path else ""
        star = " *" if self._unsaved() else ""
        self.setWindowTitle(f"{name}{star} - PixelMedic" if name else "PixelMedic")

    def _metrics(self, img):
        if img is None:
            self.metrics.setText("Open an image to see its histogram.")
            return
        y = luminance(img)
        text = f"{img.shape[1]} × {img.shape[0]} pixels, mean {y.mean():.0f}, standard deviation {y.std():.0f}"
        ref = self.history[0].image
        if ref.shape == img.shape and ref is not img:
            p = analyze.psnr(ref, img)
            text += ("\nCompared with the original: identical" if p == float("inf") else
                     f"\nCompared with the original: PSNR {p:.1f} dB, SSIM {analyze.ssim(ref, img):.3f}")
        self.metrics.setText(text)

    def say(self, text):
        self.status.setText(text)

    # ------------------------------------------------------------- open/save
    def _unsaved(self):
        return bool(self.history) and self.history[self.pos] is not self.saved_step

    def _ok_to_discard(self):
        if not self._unsaved():
            return True
        ans = QMessageBox.question(self, "Unsaved changes", "Your edits have not been saved. Discard them?",
                                   QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel)
        return ans == QMessageBox.Discard

    def open_dialog(self):
        start = str(Path(self.path).parent) if self.path else str(SAMPLES)
        path, _ = QFileDialog.getOpenFileName(self, "Open image", start, IMAGE_FILTER)
        if path:
            self.open_path(path)

    def open_path(self, path):
        if not self._ok_to_discard():
            return
        try:
            img = load_image(path)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Could not open", str(e))
            return
        self._stop_preview()
        self.path = str(path)
        self.history, self.pos = [Step("Original", img)], 0
        self.saved_step = self.history[0]
        self._refresh()
        self.canvas.fit()
        big = img.shape[0] * img.shape[1] > 6_000_000
        self.say(f"Opened {path}" + (". This is a large image, so previews may be slow." if big else ""))
        self._request()

    def save(self):
        if not self.history:
            return False
        prot = self.history[self.pos].protected
        stem = Path(self.path).stem
        start = Path(self.path).with_name(stem + ("_protected.png" if prot else "_edited.png"))
        kinds = "PNG (*.png);;Bitmap (*.bmp)" if prot else "PNG (*.png);;JPEG (*.jpg);;Bitmap (*.bmp)"
        path, kind = QFileDialog.getSaveFileName(self, "Save image", str(start), kinds)
        if not path:
            return False
        good = (".png", ".bmp") if prot else (".png", ".bmp", ".jpg", ".jpeg")
        if Path(path).suffix.lower() not in good:
            # a protected image must never become a JPEG: that would destroy the hidden data
            path += ".bmp" if "bmp" in kind else ".jpg" if "jpg" in kind else ".png"
            if Path(path).exists() and QMessageBox.question(
                    self, "Replace file?", f"{Path(path).name} already exists. Replace it?") != QMessageBox.Yes:
                return False
        try:
            save_image(path, self.image)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Could not save", str(e))
            return False
        self.path, self.saved_step = path, self.history[self.pos]
        self._refresh()
        self.say(f"Saved {path}")
        return True

    def save_log(self):
        start = Path(self.path).with_name(Path(self.path).stem + "_log.txt")
        path, _ = QFileDialog.getSaveFileName(self, "Save edit log", str(start), "Text (*.txt)")
        if not path:
            return
        lines = [f"PixelMedic edit log, {datetime.now():%d %B %Y, %H:%M}", f"File: {self.path}", ""]
        lines += [f"{i}. {s.name}  ({s.image.shape[1]} x {s.image.shape[0]})"
                  for i, s in enumerate(self.history[:self.pos + 1])]
        try:
            Path(path).write_text("\n".join(lines), encoding="utf-8")
            self.say(f"Saved {path}")
        except OSError as e:
            QMessageBox.warning(self, "Could not save", str(e))

    def closeEvent(self, e):
        if not self._ok_to_discard():
            e.ignore()
            return
        self._stop_preview()
        self.pool.waitForDone(5000)
        e.accept()

    # ----------------------------------------------------------------- tools
    def _picked(self, item, _=None):
        i = item.data(0, Qt.UserRole) if item else None
        if i is not None:
            self._show_tool(TOOLS[i])

    def _clicked(self, item):
        i = item.data(0, Qt.UserRole)
        if i is None:
            item.setExpanded(not item.isExpanded())
        elif self.tool is not TOOLS[i]:               # reopen a tool after Apply or Cancel
            self._show_tool(TOOLS[i])

    def _show_tool(self, tool):
        self._stop_preview()
        self.tool, self.controls = tool, []
        while self.form.count():
            w = self.form.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        self.cancel_btn.setVisible(tool is not None)
        self.apply_btn.setVisible(tool is not None)
        if tool is None:
            self.title.setText("Tools")
            self.badge.clear()
            self.hint.setText("Choose a tool on the left. Nothing changes until you press Apply.")
            self.explain.setHtml("<p>Choose a tool to see its formula and how it works.</p>")
            self.tree.setCurrentItem(None)
        else:
            self.title.setText(tool.name)
            self.badge.setText(tool.lab)
            for p in tool.params:
                c = ParamControl(p)
                c.folder = str(Path(self.path).parent) if self.path else str(SAMPLES)
                c.changed.connect(self._request)
                self.form.addWidget(c)
                self.controls.append(c)
            self.hint.setText("" if tool.params else "This tool has no settings.")
            self.explain.setHtml(self._explain_html(tool))
        self.hint.setVisible(bool(self.hint.text()))
        self._refresh()
        self._request()

    @staticmethod
    def _explain_html(t):
        html = (f"<h3>{t.name.replace('&', '&amp;')}</h3><p style='color:{MUTED}'>{t.lab}</p>"
                f"<p style='font-family:Consolas;font-size:14px;color:{ACCENT}'>"
                + t.formula.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
                + f"</p><p>{t.explain.replace('&', '&amp;')}</p>")
        for title, k in t.kernels:
            rows = "".join("<tr>" + "".join(
                f"<td align='center' width='36'>{v:g}</td>" if float(v).is_integer() else
                f"<td align='center' width='36'>{v:.2f}</td>" for v in r) + "</tr>" for r in k)
            html += (f"<p style='margin-bottom:2px'><b>{title}</b></p>"
                     f"<table border='1' cellspacing='0' cellpadding='4'>{rows}</table>")
        return html

    def values(self):
        return {c.p.key: c.value() for c in self.controls}

    # Only one preview runs at a time; a newer request replaces an older waiting one.
    def _request(self):
        if self.tool is not None and self.history:
            self.timer.start()

    def _stop_preview(self):
        self.timer.stop()
        self.ticket += 1                              # results from older jobs will be ignored
        self.preview, self.waiting, self.apply_next = None, False, False

    def _start_preview(self):
        if self.tool is None or not self.history:
            return
        if self.job is not None:
            self.waiting = True
            return
        self.ticket += 1
        tool, img, vals = self.tool, self.image, self.values()
        self.job = Job(self.ticket, lambda: tool.run(img, vals))
        self.job.sig.done.connect(self._preview_done)
        self.recent_jobs.append(self.job)
        self.say("Working…")
        self.pool.start(self.job)

    def _preview_done(self, ticket, result, error):
        self.job = None
        if self.waiting:
            self.waiting = False
            self._start_preview()
            return
        if ticket != self.ticket:                     # out of date
            if not self.timer.isActive():
                self.say("")
            return
        if error:
            self.apply_next = False
            self.preview = None
            self.say(error)
        else:
            self.preview = result
            need = [c.p for c in self.controls if c.p.kind in ("image", "images") and c.value() is None]
            self.say(f"Choose the {need[0].label.lower()} to see a preview." if need
                     else "Preview. Press Apply to keep it.")
        self._refresh()
        if self.apply_next:
            self.apply_next = False
            self.apply()

    def apply(self):
        if self.tool is None or not self.history:
            return
        if self.timer.isActive() or self.job is not None:
            self.apply_next = True                    # finish the newest preview first
            return
        if self.preview is None:
            self.apply_next = True
            self._start_preview()
            return
        if self.preview is self.image:
            self.say("Choose an image first.")
            return
        shown = ", ".join(f"{c.p.label}: {c.value()}" for c in self.controls if c.p.kind not in ("image", "images"))
        name, img = self.tool.name, self.preview
        self._show_tool(None)
        self._commit(f"{name} ({shown})" if shown else name, img)
        self.say(f"Applied {name}")

    def cancel(self):
        self._show_tool(None)
        self.say("")

    # ------------------------------------------------------ standout features
    def _busy(self, fn):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        error = result = None
        try:
            result = fn()
        except ValueError as e:
            error = str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if error:
            QMessageBox.warning(self, "PixelMedic", error)
        return result

    def _ask(self, *args, **kw):
        d = PasswordDialog(self, *args, **kw)
        return d.password() if d.exec() else None

    def auto_fix(self):
        self._show_tool(None)
        out, found = self._busy(lambda: autofix.auto_fix(self.image))
        if AutoFixDialog(self, self.image, out, found).exec() and found:
            self._commit("Auto-fix: " + ", ".join(f.problem.lower() for f in found), out)
            self.say("Auto-fix applied")

    def protect(self):
        self._show_tool(None)
        pw = self._ask("Protect image", "Choose a password. You will need it to verify and heal the image later.\n\n"
                       "Save the protected image as PNG. JPEG would destroy the hidden data.", confirm=True)
        if not pw:
            return
        out = self._busy(lambda: selfheal.protect(self.image, pw))
        if out is not None:
            self._commit("Protect", out, protected=True)
            self.say("The image is protected. Save it as PNG.")
            self.save()

    def heal(self):
        self._show_tool(None)
        pw = self._ask("Verify and heal", "Enter the password that was used to protect this image.")
        if not pw:
            return
        rep = self._busy(lambda: selfheal.verify(self.image, pw))
        if rep is None:
            return
        self.say(rep.message)
        if not rep.recognised:
            QMessageBox.information(self, "Not verified", rep.message)
        elif HealDialog(self, self.image, rep).exec():
            self._commit("Healed", rep.healed)
