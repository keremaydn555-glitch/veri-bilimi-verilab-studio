"""Dark Studio and Clean Light themes + Qt QSS generator for VeriLab Studio."""

from __future__ import annotations

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "name": "dark",
        "bg": "#0b1120",
        "surface": "#111a2e",
        "surface_alt": "#16213a",
        "sidebar": "#070c18",
        "border": "#22304f",
        "border_soft": "#1a2640",
        "text": "#eef2ff",
        "text_muted": "#94a3b8",
        "text_subtle": "#64748b",
        "accent": "#3b82f6",
        "accent_hover": "#2563eb",
        "accent_soft": "#172b52",
        "turkcell_gold": "#facc15",
        "success": "#10b981",
        "success_soft": "#0d2e26",
        "warning": "#f59e0b",
        "warning_soft": "#33250c",
        "danger": "#ef4444",
        "danger_soft": "#381519",
        "chart_bg": "#111a2e",
        "chart_grid": "#243352",
        "chart_fg": "#cbd5e1",
        "chart_palette": "#3b82f6,#facc15,#10b981,#f97316,#a855f7,#ec4899,#06b6d4,#eab308",
    },
    "light": {
        "name": "light",
        "bg": "#f4f6fb",
        "surface": "#ffffff",
        "surface_alt": "#f1f5f9",
        "sidebar": "#0f172a",
        "border": "#dbe3ef",
        "border_soft": "#e8edf5",
        "text": "#0f172a",
        "text_muted": "#475569",
        "text_subtle": "#64748b",
        "accent": "#2563eb",
        "accent_hover": "#1d4ed8",
        "accent_soft": "#e8f0fe",
        "turkcell_gold": "#eab308",
        "success": "#059669",
        "success_soft": "#e6f7f1",
        "warning": "#d97706",
        "warning_soft": "#fef3e2",
        "danger": "#dc2626",
        "danger_soft": "#fdecec",
        "chart_bg": "#ffffff",
        "chart_grid": "#e2e8f0",
        "chart_fg": "#1e293b",
        "chart_palette": "#2563eb,#d97706,#059669,#ea580c,#7c3aed,#db2777,#0891b2,#65a30d",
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
    background-color: {t['sidebar']};
    border-right: 1px solid #1b2844;
}}
QLabel#brandTitle {{
    color: #f8fafc;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 0.2px;
}}
QLabel#brandTag {{
    color: #facc15;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}}
QLabel#sideCaption {{
    color: #64748b;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
}}
QLabel#sideFooter {{
    color: #94a3b8;
    font-size: 11px;
}}
QPushButton#navBtn {{
    color: #cbd5e1;
    background: transparent;
    border: none;
    border-radius: 10px;
    text-align: left;
    padding: 11px 14px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#navBtn:hover {{
    background: #17233b;
    color: #ffffff;
}}
QPushButton#navBtn:checked {{
    background: #1d4ed8;
    color: #ffffff;
}}
QPushButton#sideAction {{
    background: #132038;
    color: #e2e8f0;
    border: 1px solid #243659;
    border-radius: 9px;
    padding: 9px 12px;
    font-weight: 600;
    text-align: center;
}}
QPushButton#sideAction:hover {{
    background: #1d2f52;
    border-color: #3b82f6;
}}
QComboBox#sideCombo {{
    background: #132038;
    color: #f1f5f9;
    border: 1px solid #243659;
    border-radius: 9px;
    padding: 8px 10px;
    font-weight: 600;
}}
QComboBox#sideCombo::drop-down {{ border: none; width: 24px; }}
QComboBox#sideCombo QAbstractItemView {{
    background: #0f172a;
    color: #f1f5f9;
    selection-background-color: #1d4ed8;
    border: 1px solid #243659;
}}
QLabel#pageTitle {{
    font-size: 25px;
    font-weight: 700;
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
    font-size: 11px;
    font-weight: 700;
    color: {t['text_muted']};
    letter-spacing: 0.4px;
}}
QLabel#kpiValue {{
    font-size: 24px;
    font-weight: 700;
    color: {t['text']};
}}
QLabel#kpiNote {{
    font-size: 11px;
    color: {t['text_subtle']};
}}
QLabel#muted {{
    color: {t['text_muted']};
}}
QLabel#badgeSuccess {{
    background: {t['success_soft']};
    color: {t['success']};
    border: 1px solid {t['success']};
    border-radius: 8px;
    padding: 4px 10px;
    font-weight: 700;
    font-size: 12px;
}}
QLabel#badgeWarning {{
    background: {t['warning_soft']};
    color: {t['warning']};
    border: 1px solid {t['warning']};
    border-radius: 8px;
    padding: 4px 10px;
    font-weight: 700;
    font-size: 12px;
}}
QLabel#badgeAccent {{
    background: {t['accent_soft']};
    color: {t['accent']};
    border: 1px solid {t['accent']};
    border-radius: 8px;
    padding: 4px 10px;
    font-weight: 700;
    font-size: 12px;
}}
QFrame#card {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 14px;
}}
QFrame#bannerCard {{
    background-color: {t['accent_soft']};
    border: 1px solid {t['accent']};
    border-radius: 12px;
}}
QFrame#kpiCard {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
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
    background-color: {t['accent']};
    color: #ffffff;
    border: 1px solid {t['accent']};
    border-radius: 9px;
    padding: 9px 16px;
    font-weight: 700;
}}
QPushButton#primaryBtn:hover {{
    background-color: {t['accent_hover']};
    border-color: {t['accent_hover']};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {t['border']};
    border-color: {t['border']};
    color: {t['text_muted']};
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
    border-radius: 4px;
    border: 1px solid {t['border']};
    background: {t['surface_alt']};
}}
QCheckBox::indicator:checked {{
    background: {t['accent']};
    border-color: {t['accent']};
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
}}
QProgressBar {{
    background: {t['surface_alt']};
    border: 1px solid {t['border']};
    border-radius: 7px;
    text-align: center;
    color: {t['text']};
    font-weight: 600;
    height: 18px;
}}
QProgressBar::chunk {{
    background: {t['accent']};
    border-radius: 6px;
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
