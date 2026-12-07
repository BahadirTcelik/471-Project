"""Start the EE471 Load Flow user interface:  python main.py [case.json]"""

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        win.load(Path(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
