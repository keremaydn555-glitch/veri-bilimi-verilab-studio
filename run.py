"""Entry point for VeriLab Studio desktop application."""

import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication


def main() -> int:
    smoke = "--smoke-test" in sys.argv
    if smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from src.datasets import BUILTIN_DATASETS, load_csv
    from src.main_window import MainWindow

    if smoke:
        for spec in BUILTIN_DATASETS:
            df = load_csv(spec.path)
            if df.empty:
                raise RuntimeError(f"Empty dataset: {spec.path}")

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("VeriLab Studio")
    app.setOrganizationName("Turkcell-Veri-Bilimi-Projesi")
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    if smoke:
        app.processEvents()
        window.close()
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
