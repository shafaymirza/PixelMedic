"""Colours and fonts for the whole window."""
from PySide6.QtGui import QColor, QFont, QPalette

BG, PANEL, FIELD, LINE = "#16191d", "#1e2227", "#2a2f36", "#383f48"
TEXT, MUTED, ACCENT, GOOD, BAD = "#e8eaed", "#9aa3ad", "#2fb39a", "#4cc38a", "#f0645c"
OFF = "#5d656e"

QSS = f"""
QToolBar {{ background: {PANEL}; border: 0; border-bottom: 1px solid {LINE}; padding: 5px 8px; spacing: 4px; }}
QToolButton {{ padding: 6px 11px; border-radius: 5px; color: {TEXT}; }}
QToolButton:hover {{ background: {FIELD}; }}
QToolButton:checked {{ background: {ACCENT}; color: #08120f; }}
QToolButton:disabled {{ color: {OFF}; }}
QToolButton[hero="true"] {{ background: #1f4d45; color: #d6fff5; font-weight: 600; margin-left: 3px; }}
QToolButton[hero="true"]:hover {{ background: #28695d; }}
QToolButton[hero="true"]:disabled {{ background: {FIELD}; color: {OFF}; }}
QTreeWidget, QListWidget, QTextBrowser {{ background: {PANEL}; border: 0; outline: 0; }}
QTreeWidget::item {{ padding: 4px 2px; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {ACCENT}; color: #08120f; }}
QListWidget::item {{ padding: 5px 8px; }}
QLineEdit {{ background: {FIELD}; border: 1px solid {LINE}; border-radius: 5px; padding: 6px 8px; }}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QPushButton {{ background: {FIELD}; border: 1px solid {LINE}; border-radius: 5px; padding: 7px 14px; }}
QPushButton:hover, QPushButton:focus {{ border-color: {MUTED}; }}
QPushButton:disabled {{ color: {OFF}; }}
QPushButton[primary="true"] {{ background: {ACCENT}; border-color: {ACCENT}; color: #08120f; font-weight: 600; }}
QPushButton[primary="true"]:disabled {{ background: {FIELD}; border-color: {LINE}; color: {OFF}; }}
QTabWidget::pane {{ border: 0; border-top: 1px solid {LINE}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 12px; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QSplitter::handle {{ background: {LINE}; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; }}
QLabel[muted="true"] {{ color: {MUTED}; }}
"""


def apply_theme(app):
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    p = QPalette()
    for role, col in ((QPalette.Window, PANEL), (QPalette.Base, FIELD), (QPalette.AlternateBase, PANEL),
                      (QPalette.Button, FIELD), (QPalette.WindowText, TEXT), (QPalette.Text, TEXT),
                      (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, FIELD), (QPalette.ToolTipText, TEXT),
                      (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#08120f"),
                      (QPalette.PlaceholderText, MUTED), (QPalette.Link, ACCENT), (QPalette.BrightText, BAD)):
        p.setColor(role, QColor(col))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(OFF))
    app.setPalette(p)
    app.setStyleSheet(QSS)
