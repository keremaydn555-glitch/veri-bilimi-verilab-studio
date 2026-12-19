"""Capture 8 high-resolution offscreen screenshots of VeriLab Studio."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from src.main_window import MainWindow
from src.ml_engine import run_classification, run_clustering, run_regression

SHOTS_DIR = ROOT / "screenshots"


def register_windows_fonts() -> str:
    """Explicitly load Windows Segoe UI fonts so QT_QPA_PLATFORM=offscreen renders crisp glyphs."""
    loaded = []
    for path in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\segoeuii.ttf",
    ):
        if Path(path).is_file():
            fid = QFontDatabase.addApplicationFont(path)
            if fid >= 0:
                loaded.extend(QFontDatabase.applicationFontFamilies(fid))
    return loaded[0] if loaded else "Segoe UI"


def pump(app: QApplication, ticks: int = 8) -> None:
    for _ in range(ticks):
        app.processEvents()


def grab(window: MainWindow, app: QApplication, filename: str) -> None:
    pump(app, 12)
    out = SHOTS_DIR / filename
    pix = window.grab()
    if not pix.save(str(out), "PNG"):
        raise RuntimeError(f"Failed to save screenshot: {out}")
    print(f"[SHOT] {filename} ({pix.width()}x{pix.height()}, {out.stat().st_size:,} bytes)")


def main() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    for old in SHOTS_DIR.glob("*.png"):
        old.unlink()

    app = QApplication(sys.argv)
    family = register_windows_fonts()
    app.setFont(QFont(family, 10))
    win = MainWindow()
    win.resize(1420, 880)
    win.show()
    pump(app, 15)

    # 1. EDA (Dark Studio, Telco Churn — shows +11 gizli boşluk!)
    win.switch_page(0)
    grab(win, app, "01_eda_dark.png")

    # 2. Preprocessing (11 -> 0 effective missing after cleaning)
    win.switch_page(1)
    win._on_apply_preprocessing()
    win.switch_page(1)
    grab(win, app, "02_preprocessing.png")

    # 3. Statistics & Hypothesis test (Welch t-test MonthlyCharges vs Churn)
    win.switch_page(2)
    win.cmb_test_type.setCurrentIndex(win.cmb_test_type.findData("two_group"))
    win.cmb_stat_col1.setCurrentText("MonthlyCharges")
    win.cmb_stat_col2.setCurrentText("Churn")
    win._on_run_stat_test()
    grab(win, app, "03_statistics.png")

    # 4. Visualization Studio (Histogram + KDE with Churn hue)
    win.switch_page(3)
    win.cmb_viz_type.setCurrentIndex(win.cmb_viz_type.findData("hist"))
    win.cmb_viz_x.setCurrentText("MonthlyCharges")
    hue_idx = win.cmb_viz_hue.findData("Churn")
    if hue_idx >= 0:
        win.cmb_viz_hue.setCurrentIndex(hue_idx)
    win._render_viz_chart()
    grab(win, app, "04_visualization.png")

    # 5. ML Classification (Telco Churn + 5-Fold CV column)
    win.switch_page(4)
    clf_res = run_classification(
        win.df,
        win.current_spec.default_target,
        list(win.current_spec.default_features),
        test_size=0.2,
        scaler="standard",
        n_estimators=80,
        max_depth=12,
        cv_folds=5,
    )
    win._on_ml_finished(clf_res)
    win.ml_tabs.setCurrentIndex(0)
    grab(win, app, "05_ml_classification.png")

    # 6. ML Regression (California Housing — Actual vs Predicted + 5-Fold CV)
    h_idx = win.ds_combo.findData("california_housing")
    win.ds_combo.setCurrentIndex(h_idx)
    pump(app, 10)
    win._on_apply_preprocessing()
    win.switch_page(4)
    reg_res = run_regression(
        win.df,
        win.current_spec.default_target,
        list(win.current_spec.default_features),
        test_size=0.2,
        scaler="standard",
        n_estimators=80,
        max_depth=12,
        cv_folds=5,
    )
    win._on_ml_finished(reg_res)
    win.ml_tabs.setCurrentIndex(1)
    grab(win, app, "06_ml_regression.png")

    # 7. ML Clustering (Mall Customers — PCA 2D Clusters)
    m_idx = win.ds_combo.findData("mall_customers")
    win.ds_combo.setCurrentIndex(m_idx)
    pump(app, 10)
    win.switch_page(4)
    clu_res = run_clustering(
        win.df,
        list(win.current_spec.default_features),
        k=None,
        k_range=(2, 8),
        scaler="standard",
    )
    win._on_ml_finished(clu_res)
    win.ml_tabs.setCurrentIndex(1)
    grab(win, app, "07_ml_clustering.png")

    # 8. Live Prediction & CRISP-DM + Export Buttons (Light theme, Telco Churn)
    t_idx = win.ds_combo.findData("telco_churn")
    win.ds_combo.setCurrentIndex(t_idx)
    pump(app, 10)
    win._on_apply_preprocessing()
    win.stat_done = True
    win.viz_done = True
    win._on_ml_finished(clf_res)
    win.switch_page(5)
    win._on_run_prediction()
    win.apply_theme("light")
    grab(win, app, "08_prediction_light.png")

    print("All 8 screenshots captured successfully.")
    win.close()


if __name__ == "__main__":
    main()
