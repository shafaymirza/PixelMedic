"""Take the pictures used in the guide and slides. Run:  python tools/screenshots.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import Qt                                  # noqa: E402
from PySide6.QtTest import QTest                               # noqa: E402
from PySide6.QtWidgets import QApplication                     # noqa: E402

from features import autofix, selfheal                         # noqa: E402
from processing import analyze, combine, noise                 # noqa: E402
from processing.common import load_image, save_image           # noqa: E402
from registry import TOOLS                                     # noqa: E402
from ui.dialogs import AutoFixDialog, HealDialog               # noqa: E402
from ui.main_window import MainWindow                          # noqa: E402
from ui.theme import apply_theme                               # noqa: E402

S, OUT = ROOT / "samples", ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
app = QApplication([])
apply_theme(app)


def hidden(w, size):
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.resize(*size)
    w.show()
    QTest.qWait(250)
    return w


def shot(w, name):
    QTest.qWait(200)
    w.grab().save(str(OUT / name))


win = hidden(MainWindow(), (1440, 860))
shot(win, "ui_empty.png")


def tool(name, sample, tab=0, compare=False, **sliders):
    win.saved_step = win.history[win.pos] if win.history else None
    win.open_path(S / sample)
    win._show_tool(next(t for t in TOOLS if t.name == name))
    for c in win.controls:
        if c.p.key in sliders:
            v = sliders[c.p.key]
            if c.p.kind in ("int", "float"):
                c.w.setValue(round((v - c.p.lo) / c.p.step))
            elif c.p.kind == "choice":
                c.w.setCurrentIndex(c.p.options.index(v))
    win.tabs.setCurrentIndex(tab)
    win.act["compare"].setChecked(compare)
    QTest.qWait(150)
    while win.job or win.timer.isActive():
        QTest.qWait(30)
    for i in range(win.tree.topLevelItemCount()):
        for j in range(win.tree.topLevelItem(i).childCount()):
            it = win.tree.topLevelItem(i).child(j)
            if it.text(0) == name:
                win.tree.blockSignals(True)
                win.tree.setCurrentItem(it)
                win.tree.blockSignals(False)


tool("High-boost filter", "04_portrait.png", compare=True, boost=4)
shot(win, "ui_main.png")
tool("Edge detection", "04_portrait.png", tab=1)
shot(win, "ui_explain.png")
tool("Fix uneven lighting", "10_uneven_lighting_page.png", compare=True)
shot(win, "ui_lighting.png")

img = load_image(S / "03_marksheet_tampered.png")
rep = selfheal.verify(img, "demo123")
print(rep.message)
shot(hidden(HealDialog(None, img, rep), (1400, 620)), "ui_heal.png")
save_image(OUT / "heal_overlay.png", rep.overlay)
save_image(OUT / "heal_healed.png", rep.healed)
noisy = load_image(S / "05_noisy_salt_pepper.png")
out, found = autofix.auto_fix(noisy)
shot(hidden(AutoFixDialog(None, noisy, out, found), (1250, 640)), "ui_autofix.png")

img = load_image(S / "04_portrait.png")
save_image(OUT / "planes.png", analyze.bit_plane_sheet(img))
shots = [load_image(p) for p in sorted((S / "burst").glob("*.png"))]
save_image(OUT / "burst_one.png", shots[0])
save_image(OUT / "burst_noalign.png", combine.average(shots[0], shots[1:], False))
save_image(OUT / "burst_avg.png", combine.average(shots[0], shots[1:]))
for n in ("05_noisy_salt_pepper", "06_noisy_gaussian", "07_noisy_exponential", "08_too_dark", "09_low_contrast", "10_uneven_lighting_page"):
    a = load_image(S / f"{n}.png")
    o, f = autofix.auto_fix(a)
    print(n, [x.problem for x in f])
    save_image(OUT / f"fix_{n}.png", o)
win.saved_step = win.history[win.pos]
