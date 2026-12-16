"""Drives the real window, without showing it on screen."""
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from pathlib import Path
from processing.common import load_image
from registry import TOOLS
from ui import main_window as mw
from ui.theme import apply_theme

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="session")
def app():
    a = QApplication.instance() or QApplication([])
    apply_theme(a)
    return a


@pytest.fixture
def win(app):
    w = mw.MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    w.open_path(SAMPLES / "04_portrait.png")
    yield w
    w.saved_step = w.history[w.pos] if w.history else None
    w.close()


def wait(win, ms=15000):
    QTest.qWait(100)
    for _ in range(ms // 20):
        if win.job is None and not win.timer.isActive():
            return
        QTest.qWait(20)
    raise AssertionError("the preview never finished")


def pick(win, name):
    win._show_tool(next(t for t in TOOLS if t.name == name))


def test_empty_window(app):
    w = mw.MainWindow()
    for k in ("save", "undo", "redo", "reset", "protect", "heal", "autofix"):
        assert not w.act[k].isEnabled()
    for t in TOOLS:
        w._show_tool(t)
    w.close()


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.name)
def test_preview_apply_undo(win, tool):
    start = win.image.copy()
    win._show_tool(tool)
    for c in win.controls:
        if c.p.kind in ("image", "images"):
            c.load([str(SAMPLES / "06_noisy_gaussian.png")])
        elif c.p.kind in ("int", "float") and tool.name != "Crop":
            c.w.setValue(c.w.value() + 2)
    wait(win)
    assert win.preview is not None
    win.apply()
    wait(win)
    assert win.pos == 1 and win.tool is None
    win.act["undo"].trigger()
    assert np.array_equal(win.image, start)
    win.act["redo"].trigger()
    assert win.pos == 1


def test_apply_before_preview_finishes(win):
    pick(win, "Rotate")
    win.controls[0].w.setValue(win.controls[0].w.value() + 33)
    win.apply()                                    # pressed immediately
    wait(win)
    assert win.pos == 1 and "33" in win.history[1].name


def test_fast_slider_drag_keeps_last_value(win):
    pick(win, "Brightness & contrast")
    s = win.controls[0].w
    for v in range(128, 200, 4):
        s.setValue(v)
        QTest.qWait(8)
    wait(win)
    assert np.array_equal(win.preview, win.tool.run(win.image, win.values()))


def test_switching_tools_mid_preview(win):
    for t in TOOLS * 2:
        win._show_tool(t)
        QTest.qWait(15)
    win.cancel()
    wait(win)
    assert win.preview is None and win.pos == 0


def test_tool_waiting_for_second_image_does_not_apply(win):
    pick(win, "Blend two images")
    wait(win)
    win.apply()
    wait(win)
    assert win.pos == 0


def test_error_message_is_shown(win):
    pick(win, "Crop")
    for c in win.controls:
        c.w.setValue(60)
    wait(win)
    assert "crop" in win.status.text().lower() and win.preview is None
    win.apply()
    wait(win)
    assert win.pos == 0


def test_history_limit_keeps_original(win):
    for i in range(40):
        win._commit(str(i), win.image.copy())
    assert len(win.history) == mw.HISTORY_LIMIT and win.history[0].name == "Original"
    win.go(0)
    assert win.pos == 0


def test_edit_after_undo_discards_redo(win):
    win._commit("a", win.image.copy())
    win._commit("b", win.image.copy())
    win.go(1)
    win._commit("c", win.image.copy())
    assert [s.name for s in win.history] == ["Original", "a", "c"]


def test_zoom_pan_compare(win):
    win._commit("neg", 255 - win.image)
    win.act["compare"].trigger()
    c = win.canvas
    assert c.before is not None
    QTest.mousePress(c, Qt.LeftButton, pos=c.rect().center())
    QTest.mouseMove(c, c.rect().center() * 0.8)
    QTest.mouseRelease(c, Qt.LeftButton)
    c.zoom, c.center = 2.0, QPointF(10, 10)
    c.grab()
    win.act["fit"].trigger()
    assert c.zoom is None


def test_search(win):
    win.search.setText("sobel")
    win.search.setText("edge")
    shown = [win.tree.topLevelItem(i).child(j).text(0) for i in range(win.tree.topLevelItemCount())
             for j in range(win.tree.topLevelItem(i).childCount()) if not win.tree.topLevelItem(i).child(j).isHidden()]
    assert "Edge detection" in shown and "Crop" not in shown


def test_save_open_and_log(win, tmp_path, monkeypatch):
    out = tmp_path / "x.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), "PNG (*.png)"))
    win._commit("neg", 255 - win.image)
    assert win._unsaved()
    assert win.save() and not win._unsaved()
    assert np.array_equal(load_image(out), win.image)
    log = tmp_path / "log.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(log), ""))
    win.save_log()
    assert "neg" in log.read_text(encoding="utf-8")


def test_protected_image_never_saved_as_jpeg(win, tmp_path, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "x.jpg"), "PNG (*.png)"))
    win._commit("p", win.image.copy(), protected=True)
    win.save()
    assert [f.suffix for f in tmp_path.iterdir()] == [".png"]


def test_unreadable_file(win, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: seen.append(a))
    bad = tmp_path / "bad.png"
    bad.write_text("this is not an image")
    win.open_path(bad)
    win.open_path(tmp_path / "missing.png")
    empty = tmp_path / "empty.png"
    empty.touch()
    win.open_path(empty)
    assert len(seen) == 3 and win.history


def test_closing_with_unsaved_work_asks(win, monkeypatch):
    win._commit("x", win.image.copy())
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Cancel)
    assert not win.close()


def test_whole_heal_demo(win, tmp_path, monkeypatch):
    """Protect, save, edit the file, reopen, verify, heal."""
    out = tmp_path / "p.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), "PNG (*.png)"))
    monkeypatch.setattr(mw.MainWindow, "_ask", lambda *a, **k: "pw")
    original = win.image.copy()
    win.protect()
    assert out.exists()
    img = load_image(out)
    img[100:160, 100:200] = 0
    mw.save_image(out, img)
    win.open_path(out)
    reports = []
    real = mw.HealDialog

    class Auto(real):
        def __init__(self, parent, im, rep):
            super().__init__(parent, im, rep)
            reports.append(rep)

        def exec(self):
            self.grab()
            return QDialog.Accepted
    monkeypatch.setattr(mw, "HealDialog", Auto)
    win.heal()
    assert reports[0].bad.any() and not reports[0].lost.any()
    assert win.history[-1].name == "Healed"
    assert np.abs(win.image.astype(int) - original).mean() < 3


def test_wrong_password_is_explained(win, monkeypatch):
    seen = []
    monkeypatch.setattr(mw.MainWindow, "_ask", lambda *a, **k: "nope")
    monkeypatch.setattr(QMessageBox, "information", lambda *a: seen.append(a[-1]))
    win.heal()
    assert "password" in seen[0]


def test_auto_fix_dialog(win, monkeypatch):
    win.open_path(SAMPLES / "05_noisy_salt_pepper.png")
    monkeypatch.setattr(mw.AutoFixDialog, "exec", lambda self: self.grab() and QDialog.Accepted or QDialog.Accepted)
    win.auto_fix()
    assert "salt" in win.history[-1].name
