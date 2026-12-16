"""Start PixelMedic:  python main.py [image]"""
import sys

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow
from ui.theme import apply_theme


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("PixelMedic")
    apply_theme(app)
    win = MainWindow()
    win.showMaximized()
    if len(sys.argv) > 1:
        win.open_path(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
