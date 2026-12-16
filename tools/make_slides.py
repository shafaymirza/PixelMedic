"""Build docs/PixelMedic_Slides.pptx. Run:  python tools/make_slides.py"""
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from registry import CATEGORIES, TOOLS                         # noqa: E402

IMG, S = ROOT / "docs" / "img", ROOT / "samples"
R = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BG, WHITE, TEAL, MUTED = (RGBColor.from_string(c) for c in ("16191D", "F2F4F5", "3CCBB0", "A3ACB5"))


def text(s, t, x, y, w, h, size=20, color=WHITE, bold=False):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(t if isinstance(t, list) else [t]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(size * 0.6)
        r = para.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(size), bold, "Segoe UI", color


def pic(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    s.shapes.add_picture(str(path), Inches(x + (w - iw * k) / 2), Inches(y + (h - ih * k) / 2), Inches(iw * k), Inches(ih * k))


def slide(title=None, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    if title:
        text(s, title, 0.6, 0.4, 12.1, 0.9, 32, WHITE, True)
    s.notes_slide.notes_text_frame.text = notes
    return s


s = slide(notes="Introduce the group. Then: if someone edits a protected image, our program shows where and brings the original back.")
text(s, "PixelMedic", 0.8, 2.3, 8, 1.2, 60, TEAL, True)
text(s, "The photo editor that heals images", 0.8, 3.5, 9, 0.8, 28)
text(s, "CEN-444 Digital Image Processing, Fall 2026\n[Add your names and roll numbers]", 0.8, 4.5, 9, 1.2, 18, MUTED)

s = slide("Anyone can fake an image in seconds", "Ask the class which marksheet is real. The right one was edited: 47 F became 92 A.")
pic(s, S / "02_marksheet_protected.png", 0.6, 1.5, 6, 4.4)
pic(s, S / "03_marksheet_tampered.png", 6.8, 1.5, 6, 4.4)
text(s, "One of these grades is fake. Our program knows which, and can undo it.", 0.6, 6.2, 12, 0.8, 22, TEAL)

s = slide("A complete editor built from our labs", "Every tool has live preview, undo, and an Explain tab.")
pic(s, IMG / "ui_main.png", 4.6, 1.4, 8.3, 5.6)
text(s, [f"{len(TOOLS)} tools in {len(CATEGORIES)} groups", "Live preview and undo", "Before/after divider", "Formula and kernel for every tool"], 0.6, 1.8, 3.8, 4, 20)

s = slide("Protect & Heal finds the edit and reverses it", "Do the live demo here.")
pic(s, IMG / "ui_heal.png", 0.6, 1.4, 12.1, 5.6)

s = slide("Each block secretly backs up two others", "384 = 8 x 8 x 3 x 2. If a block is edited, its own data dies but its copies elsewhere survive.")
text(s, ["Every 8×8 block hides 384 bits in bit planes 0 and 1", "64 bits: a check code that reveals any edit", "160 bits: a small copy of a block half an image away",
         "160 bits: a small copy of a secret random block", "No pixel changes by more than 3 levels out of 255"], 0.6, 1.6, 5.6, 5, 22)
pic(s, IMG / "planes.png", 6.6, 1.7, 6.2, 4.2)
text(s, "Bit planes 7 to 0: the last two look like noise", 6.6, 6.0, 6.2, 0.6, 16, MUTED)

d = R["heal"]["detection"]
s = slide("Edits up to half the image heal fully", "Be honest: above half, a block and its copy are lost together.")
pic(s, IMG / "chart_heal.png", 0.6, 1.4, 12.1, 4.2)
text(s, f"{d['found']:,} of {d['touched_blocks']:,} edited blocks found, {d['false_alarms']} false alarms. The change is invisible: about 44 dB PSNR on photos.", 0.6, 5.9, 12, 1, 22, TEAL)

a = R["autofix"]
s = slide("Auto-fix diagnoses a photo and explains the cure", "It measures noise in flat areas. Skewness and kurtosis identify the type.")
pic(s, IMG / "ui_autofix.png", 4.9, 1.4, 8, 5.4)
text(s, [f"Named the noise correctly in {a['named_correctly']} of {a['runs']} tests", f"Average quality rose from {a['psnr_before']:.0f} to {a['psnr_after']:.0f} dB",
         "Also fixes lighting, contrast, brightness and softness"], 0.6, 1.8, 4.1, 4.5, 20)

s = slide("The engine and the window are separate", "To add a tool: one function and one registry entry.")
for i, (t, b) in enumerate((("Window (ui/)", "PySide6: sliders, canvas, undo"), ("Registry", "One entry describes each tool"), ("Engine (processing/)", "NumPy: the image maths"),
                            ("Features", "Protect & Heal, Auto-fix"))):
    x = 0.6 + i * 3.1
    sh = s.shapes.add_shape(5, Inches(x), Inches(2), Inches(2.8), Inches(2))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string("1F4D45")
    sh.line.fill.background()
    sh.text_frame.word_wrap = True
    for j, (line, sz) in enumerate(((t, 20), (b, 15))):
        para = sh.text_frame.paragraphs[0] if j == 0 else sh.text_frame.add_paragraph()
        r = para.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(sz), j == 0, "Segoe UI", WHITE
text(s, "The main algorithms are our own NumPy code, checked automatically against SciPy and OpenCV.", 0.6, 4.6, 12, 1, 22, TEAL)

s = slide("Limits and next steps", "Saying the limits first earns trust.")
text(s, ["Protected images must stay PNG: JPEG destroys the hidden data", "Healed areas lose some detail", "Exponential and gamma noise are easily confused",
         "Next: survive mild JPEG, add frequency-domain filters and brushes"], 0.6, 1.7, 12, 4, 24)

s = slide()
text(s, "Try to fool it", 0.8, 2.6, 11, 1.2, 54, TEAL, True)
text(s, "Change anything in Paint. We will get it back.", 0.8, 3.9, 11, 1, 28)

prs.save(ROOT / "docs" / "PixelMedic_Slides.pptx")
print("slides ready")
