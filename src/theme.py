"""Refined Soft Dark & Eye-Friendly Light themes + Qt QSS generator for VeriLab Studio."""

from __future__ import annotations

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "name": "dark",
        "bg": "#121621",
        "surface": "#1a2030",
        "surface_alt": "#222a3d",
        "sidebar_top": "#0e121b",
        "sidebar_bot": "#151c2b",
        "border": "#2b354b",
        "border_soft": "#222b3e",
        "text": "#e5ecf6",
        "text_muted": "#9aa6bd",
        "text_subtle": "#728099",
        "accent": "#5b8def",
        "accent_hover": "#467be6",
        "accent_soft": "#1f2e4b",
        "banner_start": "#1a2740",
        "banner_end": "#1c2336",
        "insight_bg": "#182133",
        "insight_border": "#2c3954",
        "turkcell_gold": "#e2b94b",
        "purple": "#9f7aea",
        "cyan": "#38b2ac",
        "success": "#34b88a",
        "success_soft": "#152e2b",
        "warning": "#e0a23b",
        "warning_soft": "#302617",
        "danger": "#e06464",
        "danger_soft": "#341d22",
        "chart_bg": "#1a2030",
        "chart_grid": "#2a344a",
        "chart_fg": "#cbd5e1",
        "chart_palette": "#5b8def,#e2b94b,#34b88a,#e88d55,#9f7aea,#d975a4,#38b2ac,#9ec856",
    },
    "light": {
        "name": "light",
        "bg": "#e8edf3",
        "surface": "#f3f6f9",
        "surface_alt": "#e3e8f0",
        "sidebar_top": "#1c2434",
        "sidebar_bot": "#232e42",
        "border": "#cdd6e2",
        "border_soft": "#dce3ec",
        "text": "#232d3f",
        "text_muted": "#546277",
        "text_subtle": "#6d7c92",
        "accent": "#3b6fd4",
        "accent_hover": "#2f5ec0",
        "accent_soft": "#dce7f7",
        "banner_start": "#e4ecf8",
        "banner_end": "#eef2f8",
        "insight_bg": "#edf1f7",
        "insight_border": "#cad4e2",
        "turkcell_gold": "#c28e18",
        "purple": "#7452c7",
        "cyan": "#1f8c96",
        "success": "#1e8e68",
        "success_soft": "#ddf0e9",
        "warning": "#b97716",
        "warning_soft": "#f4ead7",
        "danger": "#c44545",
        "danger_soft": "#f5e2e2",
        "chart_bg": "#f3f6f9",
        "chart_grid": "#d5dde8",
        "chart_fg": "#2c384a",
        "chart_palette": "#3b6fd4,#c28e18,#1e8e68,#d16d36,#7452c7,#bd4e84,#1f8c96,#6c942c",
    },
}


def build_qss(theme_name: str = "dark") -> str:
    t = THEMES.get(theme_name, THEMES["dark"])
    return f"""
QWidget {{
    font-family: 'Segoe UI';
    font-size: 13px;
    color: {t['text']};
}}
QMainWindow, QWidget#workspace, QWidget#page, QScrollArea, QWidget#scrollContent {{
    background-color: {t['bg']};
    border: none;
}}
QFrame#sidebar {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {t['sidebar_top']}, stop:1 {t['sidebar_bot']});
    border-right: 1px solid #253048;
}}
QFrame#brandBox {{
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid #293652;
    border-left: 4px solid #e2b94b;
    border-radius: 12px;
}}
QLabel#brandTitle {{
    color: #f3f6fb;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.2px;
}}
QLabel#brandSub {{
    color: #9cb5dc;
    font-size: 11px;
    font-weight: 500;
}}
QLabel#brandTag {{
    color: #e2b94b;
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 1px;
}}
QLabel#sideCaption {{
    color: #7d8ca6;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.9px;
}}
QLabel#sideFooter {{
    color: #8b9ab3;
    font-size: 10.5px;
}}
QFrame#sideProgressCard {{
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid #26344f;
    border-radius: 10px;
}}
QLabel#sideProgressLabel {{
    color: #d1dcf0;
    font-size: 11px;
    font-weight: 700;
}}
QProgressBar#sideProgressBar {{
    background: #1d283d;
    border: none;
    border-radius: 4px;
    height: 7px;
}}
QProgressBar#sideProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #e2b94b, stop:1 #34b88a);
    border-radius: 4px;
}}
QPushButton#navBtn {{
    color: #c4d0e4;
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 9px;
    text-align: left;
    padding: 10px 13px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#navBtn:hover {{
    background: rgba(255, 255, 255, 0.06);
    color: #f4f7fc;
}}
QPushButton#navBtn:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #2b4c8c, stop:1 #3862b0);
    border-left: 4px solid #e2b94b;
    color: #ffffff;
    font-weight: 700;
}}
QPushButton#sideAction {{
    background: rgba(255, 255, 255, 0.05);
    color: #dce4f2;
    border: 1px solid #2c3a57;
    border-radius: 9px;
    padding: 8px 12px;
    font-weight: 600;
    text-align: center;
}}
QPushButton#sideAction:hover {{
    background: rgba(91, 141, 239, 0.18);
    border-color: #5b8def;
    color: #ffffff;
}}
QPushButton#sideAutoBtn {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #246b56, stop:1 #2b8268);
    color: #f4fbf8;
    border: 1px solid #34a07e;
    border-radius: 9px;
    padding: 9px 12px;
    font-weight: 700;
    text-align: center;
}}
QPushButton#sideAutoBtn:hover {{
    background: #2f8f72;
    border-color: #4cc29c;
}}
QPushButton#sideGoldBtn {{
    background: rgba(226, 185, 75, 0.10);
    color: #ebd07f;
    border: 1px solid rgba(226, 185, 75, 0.45);
    border-radius: 9px;
    padding: 8px 12px;
    font-weight: 700;
    text-align: center;
}}
QPushButton#sideGoldBtn:hover {{
    background: rgba(226, 185, 75, 0.18);
    border-color: #e2b94b;
    color: #f7e4a8;
}}
QComboBox#sideCombo {{
    background: rgba(255, 255, 255, 0.05);
    color: #edf2fa;
    border: 1px solid #2c3a57;
    border-radius: 9px;
    padding: 8px 10px;
    font-weight: 600;
}}
QComboBox#sideCombo:hover {{
    border-color: #5b8def;
}}
QComboBox#sideCombo::drop-down {{ border: none; width: 24px; }}
QComboBox#sideCombo QAbstractItemView {{
    background: #171f30;
    color: #edf2fa;
    selection-background-color: #355da8;
    border: 1px solid #2c3a57;
}}
QLabel#pageTitle {{
    font-size: 23px;
    font-weight: 800;
    color: {t['text']};
}}
QLabel#pageSubtitle {{
    font-size: 13px;
    color: {t['text_muted']};
}}
QLabel#sectionTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {t['text']};
}}
QLabel#kpiLabel {{
    font-size: 10.5px;
    font-weight: 700;
    color: {t['text_muted']};
    letter-spacing: 0.5px;
}}
QLabel#kpiValue {{
    font-size: 23px;
    font-weight: 800;
    color: {t['text']};
}}
QLabel#kpiNote {{
    font-size: 11px;
    color: {t['text_subtle']};
}}
QLabel#muted {{
    color: {t['text_muted']};
}}
QLabel#tagPill {{
    background: {t['surface_alt']};
    color: {t['accent']};
    border: 1px solid {t['border']};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 700;
}}
QLabel#badgeSuccess {{
    background: {t['success_soft']};
    color: {t['success']};
    border: 1px solid {t['success']};
    border-radius: 9px;
    padding: 4px 11px;
    font-weight: 700;
    font-size: 12px;
}}
QLabel#badgeWarning {{
    background: {t['warning_soft']};
    color: {t['warning']};
    border: 1px solid {t['warning']};
    border-radius: 9px;
    padding: 4px 11px;
    font-weight: 700;
    font-size: 12px;
}}
QLabel#badgeDanger {{
    background: {t['danger_soft']};
    color: {t['danger']};
    border: 1px solid {t['danger']};
    border-radius: 9px;
    padding: 4px 11px;
    font-weight: 700;
    font-size: 12px;
}}
QLabel#badgeAccent {{
    background: {t['accent_soft']};
    color: {t['accent']};
    border: 1px solid {t['accent']};
    border-radius: 9px;
    padding: 4px 12px;
    font-weight: 700;
    font-size: 12px;
}}
QLabel#badgeGold {{
    background: {t['warning_soft']};
    color: {t['turkcell_gold']};
    border: 1px solid {t['turkcell_gold']};
    border-radius: 9px;
    padding: 4px 11px;
    font-weight: 700;
    font-size: 12px;
}}
QFrame#card {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 14px;
}}
QFrame#bannerCard {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {t['banner_start']}, stop:1 {t['banner_end']});
    border: 1px solid {t['border']};
    border-left: 4px solid {t['turkcell_gold']};
    border-radius: 13px;
}}
QFrame#insightCard {{
    background-color: {t['insight_bg']};
    border: 1px solid {t['insight_border']};
    border-left: 4px solid {t['accent']};
    border-radius: 12px;
}}
QFrame#actionCard {{
    background-color: {t['insight_bg']};
    border: 1px solid {t['insight_border']};
    border-left: 4px solid {t['success']};
    border-radius: 12px;
}}
QFrame#kpiCard, QFrame#kpiBlue {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-top: 3px solid {t['accent']};
    border-radius: 13px;
}}
QFrame#kpiGold {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-top: 3px solid {t['turkcell_gold']};
    border-radius: 13px;
}}
QFrame#kpiEmerald {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-top: 3px solid {t['success']};
    border-radius: 13px;
}}
QFrame#kpiAmber {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-top: 3px solid {t['warning']};
    border-radius: 13px;
}}
QFrame#kpiPurple {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-top: 3px solid {t['purple']};
    border-radius: 13px;
}}
QPushButton {{
    background-color: {t['surface_alt']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 9px;
    padding: 8px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    border-color: {t['accent']};
    background-color: {t['accent_soft']};
}}
QPushButton:disabled {{
    color: {t['text_subtle']};
    background-color: {t['surface_alt']};
}}
QPushButton#primaryBtn {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {t['accent']}, stop:1 {t['accent_hover']});
    color: #ffffff;
    border: 1px solid {t['accent']};
    border-radius: 9px;
    padding: 9px 16px;
    font-weight: 700;
}}
QPushButton#primaryBtn:hover {{
    background: {t['accent_hover']};
    border-color: {t['accent_hover']};
}}
QPushButton#primaryBtn:disabled {{
    background: {t['border']};
    border-color: {t['border']};
    color: {t['text_muted']};
}}
QPushButton#nextBtn {{
    background: {t['accent_soft']};
    color: {t['accent']};
    border: 1px solid {t['accent']};
    border-radius: 9px;
    padding: 7px 14px;
    font-weight: 700;
}}
QPushButton#nextBtn:hover {{
    background: {t['accent']};
    color: #ffffff;
}}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {t['surface_alt']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 8px;
    padding: 7px 10px;
    min-height: 20px;
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: {t['accent']};
}}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox QAbstractItemView {{
    background-color: {t['surface']};
    color: {t['text']};
    selection-background-color: {t['accent']};
    selection-color: #ffffff;
    border: 1px solid {t['border']};
}}
QCheckBox {{
    color: {t['text']};
    spacing: 8px;
    font-weight: 500;
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border-radius: 5px;
    border: 2px solid {t['border']};
    background: {t['surface_alt']};
}}
QCheckBox::indicator:checked {{
    background: {t['accent']};
    border: 2px solid {t['turkcell_gold']};
}}
QListWidget, QTextEdit {{
    background-color: {t['surface_alt']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 9px;
    padding: 6px;
}}
QListWidget::item {{
    padding: 5px 6px;
    border-radius: 5px;
}}
QListWidget::item:selected {{
    background: {t['accent_soft']};
    color: {t['text']};
}}
QTableWidget {{
    background-color: {t['surface']};
    color: {t['text']};
    border: none;
    gridline-color: {t['border_soft']};
    selection-background-color: {t['accent_soft']};
    selection-color: {t['text']};
    alternate-background-color: {t['surface_alt']};
}}
QTableWidget::item {{
    padding: 0 8px;
}}
QHeaderView::section {{
    background-color: {t['surface_alt']};
    color: {t['text_muted']};
    border: none;
    border-bottom: 1px solid {t['border']};
    padding: 9px 8px;
    font-weight: 700;
    font-size: 12px;
}}
QTabWidget::pane {{
    border: 1px solid {t['border']};
    border-radius: 12px;
    background: {t['surface']};
    padding: 8px 6px 4px 6px;
    top: -1px;
}}
QTabBar::tab {{
    background: {t['surface_alt']};
    color: {t['text_muted']};
    border: 1px solid {t['border']};
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 15px;
    margin-right: 4px;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    background: {t['surface']};
    color: {t['accent']};
    border-color: {t['border']};
    border-top: 2px solid {t['turkcell_gold']};
    font-weight: 700;
}}
QProgressBar {{
    background: {t['surface_alt']};
    border: 1px solid {t['border']};
    border-radius: 7px;
    text-align: center;
    color: {t['text']};
    font-weight: 700;
    height: 20px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {t['accent']}, stop:1 {t['cyan']});
    border-radius: 6px;
}}
QDialog {{
    background-color: {t['bg']};
}}
QScrollBar:vertical {{
    background: {t['bg']};
    width: 9px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {t['border']};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{
    background: {t['bg']};
    height: 9px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {t['border']};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
"""
