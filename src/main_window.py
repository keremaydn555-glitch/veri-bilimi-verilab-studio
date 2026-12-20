"""VeriLab Studio — Main Qt6 window implementing the 6-stage CRISP-DM workflow."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.charts import MplChartWidget
from src.datasets import BUILTIN_DATASETS, DatasetSpec, detect_id_columns, load_csv
from src.ml_engine import (
    ClusteringResult,
    MLResult,
    export_model_bundle,
    load_model_bundle,
    predict_single,
    run_classification,
    run_clustering,
    run_regression,
)
from src.preprocessing import (
    PreprocessConfig,
    PreprocessReport,
    apply_preprocessing,
    effective_missing_series,
    profile_dataframe,
    split_columns,
)
from src.report_exporter import export_crisp_dm_html
from src.statistics_engine import (
    anova_test,
    chi_square_test,
    correlation_analysis,
    correlation_matrix,
    descriptive_stats,
    normality_test,
    two_group_test,
)
from src.theme import THEMES, build_qss


def _fmt_int(val: int) -> str:
    return f"{val:,}".replace(",", ".")


def _make_card(object_name: str = "card") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName(object_name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)
    return frame, layout


def _make_kpi(
    label_text: str,
    value_text: str = "—",
    note_text: str = "",
    card_style: str = "kpiBlue",
) -> tuple[QFrame, QLabel, QLabel]:
    frame = QFrame()
    frame.setObjectName(card_style)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 13, 16, 13)
    layout.setSpacing(4)
    lbl = QLabel(label_text.upper())
    lbl.setObjectName("kpiLabel")
    val = QLabel(value_text)
    val.setObjectName("kpiValue")
    note = QLabel(note_text)
    note.setObjectName("kpiNote")
    layout.addWidget(lbl)
    layout.addWidget(val)
    layout.addWidget(note)
    return frame, val, note


STAT_TEST_GUIDES: dict[str, str] = {
    "normality": (
        "<b>Shapiro-Wilk Normallik Testi:</b> H₀: Veri normal dağılıma uyar. "
        "p &lt; 0.05 ise normal dağılım varsayımı reddedilir ve parametrik olmayan testler (Mann-Whitney U, Spearman) tercih edilir."
    ),
    "two_group": (
        "<b>İki Grup Karşılaştırması:</b> İki bağımsız kategori arasında sayısal değişken ortalaması/sıralaması farkını test eder. "
        "Welch t-testi (varyans eşitliği gerekmez) ve Mann-Whitney U birlikte raporlanır."
    ),
    "anova": (
        "<b>Tek Yönlü ANOVA:</b> 3 veya daha fazla grubun ortalamaları arasında istatistiksel olarak anlamlı fark olup olmadığını (F istatistiği) ölçer."
    ),
    "chi_square": (
        "<b>Ki-Kare Bağımsızlık Testi:</b> İki kategorik değişkenin birbirinden bağımsız olup olmadığını test eder. "
        "Cramér's V değeri ilişkinin gücünü (0 = yok, 1 = tam) gösterir."
    ),
    "correlation": (
        "<b>Korelasyon Analizi:</b> Pearson doğrusal ilişkiyi, Spearman ise monoton (sıralı) ilişkiyi ölçer. "
        "|r| &ge; 0.50 güçlü, 0.30–0.49 orta düzey ilişki olarak yorumlanır."
    ),
}


def _make_table(columns: list[str] | None = None, min_height: int = 210) -> QTableWidget:
    table = QTableWidget(0, len(columns) if columns else 0)
    if columns:
        table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().hide()
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.horizontalHeader().setStretchLastSection(True)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.setMinimumHeight(min_height)
    table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    return table


def _fill_table(table: QTableWidget, headers: list[str], rows: list[list[object]], stretch_all: bool = False) -> None:
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        table.setRowHeight(r, 32)
        for c, val in enumerate(row):
            text = "—" if (val is None or (isinstance(val, float) and np.isnan(val))) else str(val)
            item = QTableWidgetItem(text)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            else:
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r, c, item)
    mode = QHeaderView.ResizeMode.Stretch if stretch_all else QHeaderView.ResizeMode.ResizeToContents
    for c in range(len(headers)):
        table.horizontalHeader().setSectionResizeMode(c, mode)
    if not stretch_all and headers:
        table.horizontalHeader().setStretchLastSection(True)


def _wrap_scroll(widget: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    widget.setObjectName("scrollContent")
    scroll.setWidget(widget)
    return scroll


class MLWorker(QThread):
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        df: pd.DataFrame,
        task_type: str,
        target_col: str | None,
        feature_cols: list[str],
        test_size: float,
        cluster_k: int | None,
        scaler: str,
        n_estimators: int = 80,
        max_depth: int = 12,
        cv_folds: int = 5,
    ):
        super().__init__()
        self.df = df
        self.task_type = task_type
        self.target_col = target_col
        self.feature_cols = feature_cols
        self.test_size = test_size
        self.cluster_k = cluster_k
        self.scaler = scaler
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.cv_folds = cv_folds

    def run(self) -> None:
        try:
            if self.task_type == "classification":
                res = run_classification(
                    self.df,
                    self.target_col or "",
                    self.feature_cols,
                    test_size=self.test_size,
                    scaler=self.scaler,
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    cv_folds=self.cv_folds,
                )
            elif self.task_type == "regression":
                res = run_regression(
                    self.df,
                    self.target_col or "",
                    self.feature_cols,
                    test_size=self.test_size,
                    scaler=self.scaler,
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    cv_folds=self.cv_folds,
                )
            else:
                res = run_clustering(
                    self.df,
                    self.feature_cols,
                    k=self.cluster_k,
                    scaler=self.scaler,
                )
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VeriLab Studio — Veri Bilimi & CRISP-DM Analiz Platformu")
        self.resize(1420, 880)
        self.setMinimumSize(1160, 740)

        self.theme_name = "dark"
        self.raw_df: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.current_spec: DatasetSpec | None = None
        self.current_name: str = ""
        self.last_report: PreprocessReport | None = None
        self.stat_done: bool = False
        self.viz_done: bool = False
        self.ml_result: MLResult | ClusteringResult | None = None
        self.pred_done: bool = False
        self.worker: MLWorker | None = None
        self.pred_inputs: dict[str, QWidget] = {}
        self.all_charts: list[MplChartWidget] = []

        self._build_shell()
        self.apply_theme("dark")
        self.load_builtin_dataset(BUILTIN_DATASETS[0].key)

    # ---------------- Shell & Navigation ----------------

    def _build_shell(self) -> None:
        central = QWidget()
        central.setObjectName("workspace")
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(266)
        s_lay = QVBoxLayout(sidebar)
        s_lay.setContentsMargins(15, 18, 15, 15)
        s_lay.setSpacing(9)

        brand_box = QFrame()
        brand_box.setObjectName("brandBox")
        bb_lay = QVBoxLayout(brand_box)
        bb_lay.setContentsMargins(12, 11, 12, 11)
        bb_lay.setSpacing(2)
        tag = QLabel("TURKCELL GELECEĞİ YAZANLAR")
        tag.setObjectName("brandTag")
        brand = QLabel("VeriLab Studio")
        brand.setObjectName("brandTitle")
        brand_sub = QLabel("Veri Bilimi & CRISP-DM Platformu")
        brand_sub.setObjectName("brandSub")
        bb_lay.addWidget(tag)
        bb_lay.addWidget(brand)
        bb_lay.addWidget(brand_sub)
        s_lay.addWidget(brand_box)

        s_lay.addSpacing(4)
        ds_cap = QLabel("AKTİF VERİ SETİ")
        ds_cap.setObjectName("sideCaption")
        s_lay.addWidget(ds_cap)

        self.ds_combo = QComboBox()
        self.ds_combo.setObjectName("sideCombo")
        for spec in BUILTIN_DATASETS:
            self.ds_combo.addItem(spec.title, spec.key)
        self.ds_combo.currentIndexChanged.connect(self._on_dataset_combo_changed)
        s_lay.addWidget(self.ds_combo)

        btn_csv = QPushButton("+ Kendi CSV Dosyanı Yükle...")
        btn_csv.setObjectName("sideAction")
        btn_csv.clicked.connect(self._on_load_custom_csv)
        s_lay.addWidget(btn_csv)

        s_lay.addSpacing(6)
        nav_cap = QLabel("CRISP-DM İŞ AKIŞI")
        nav_cap.setObjectName("sideCaption")
        s_lay.addWidget(nav_cap)

        self.nav_buttons: list[QPushButton] = []
        nav_items = [
            "01  •  Veri Keşfi (EDA)",
            "02  •  Veri Ön İşleme",
            "03  •  İstatistik && Hipotez",
            "04  •  Veri Görselleştirme",
            "05  •  Makine Öğrenmesi",
            "06  •  Canlı Tahmin && Döngü",
        ]
        for idx, text in enumerate(nav_items):
            btn = QPushButton(text)
            btn.setObjectName("navBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked=False, i=idx: self.switch_page(i))
            self.nav_buttons.append(btn)
            s_lay.addWidget(btn)

        s_lay.addSpacing(6)
        prog_card = QFrame()
        prog_card.setObjectName("sideProgressCard")
        pc_lay = QVBoxLayout(prog_card)
        pc_lay.setContentsMargins(11, 9, 11, 9)
        pc_lay.setSpacing(6)
        self.side_prog_lbl = QLabel("CRISP-DM İlerlemesi: 2 / 6")
        self.side_prog_lbl.setObjectName("sideProgressLabel")
        self.side_prog_bar = QProgressBar()
        self.side_prog_bar.setObjectName("sideProgressBar")
        self.side_prog_bar.setRange(0, 6)
        self.side_prog_bar.setValue(2)
        self.side_prog_bar.setTextVisible(False)
        pc_lay.addWidget(self.side_prog_lbl)
        pc_lay.addWidget(self.side_prog_bar)
        s_lay.addWidget(prog_card)

        s_lay.addStretch(1)

        self.btn_auto_pilot = QPushButton("Tek Tıkla Hızlı Analiz")
        self.btn_auto_pilot.setObjectName("sideAutoBtn")
        self.btn_auto_pilot.setToolTip(
            "Ön işleme, istatistik testi ve makine öğrenmesi eğitimini tek tıkla sırayla çalıştırır."
        )
        self.btn_auto_pilot.clicked.connect(self._on_quick_autopilot)
        s_lay.addWidget(self.btn_auto_pilot)

        btn_guide = QPushButton("Proje && CRISP-DM Rehberi")
        btn_guide.setObjectName("sideGoldBtn")
        btn_guide.clicked.connect(self._on_show_project_guide)
        s_lay.addWidget(btn_guide)

        self.theme_btn = QPushButton("Yumuşak Açık Tema")
        self.theme_btn.setObjectName("sideAction")
        self.theme_btn.clicked.connect(self.toggle_theme)
        s_lay.addWidget(self.theme_btn)

        footer = QLabel("v2.0 • Python 3.14 • PySide6 • Scikit-learn\nSciPy • Pandas • Matplotlib")
        footer.setObjectName("sideFooter")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s_lay.addWidget(footer)

        root.addWidget(sidebar)

        def _prep_card_wrap(widget: QWidget) -> QScrollArea:
            scroll = _wrap_scroll(widget)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            return scroll

        # Pages Stack
        self.stack = QStackedWidget()
        self.stack.addWidget(_prep_card_wrap(self._build_page_eda()))
        self.stack.addWidget(_prep_card_wrap(self._build_page_preprocess()))
        self.stack.addWidget(_prep_card_wrap(self._build_page_stats()))
        self.stack.addWidget(_prep_card_wrap(self._build_page_viz()))
        self.stack.addWidget(_prep_card_wrap(self._build_page_ml()))
        self.stack.addWidget(_prep_card_wrap(self._build_page_predict()))
        root.addWidget(self.stack, 1)

        # Avoid QScrollArea forcing horizontal scrollbar because of table/label hints
        for lbl in (
            self.eda_desc_body,
            self.eda_desc_title,
            self.eda_goal_label,
            self.eda_insights_label,
            self.prep_guide_label,
            self.stat_guide_label,
            self.stat_result_title,
            self.stat_result_metrics,
            self.stat_result_secondary,
            self.stat_result_interp,
            self.viz_insight_label,
            self.ml_insight_label,
            self.pred_action_text,
        ):
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setCentralWidget(central)
        self.nav_buttons[0].setChecked(True)

    def _page_header(
        self,
        title: str,
        subtitle: str,
        next_page: tuple[int, str] | None = None,
    ) -> tuple[QHBoxLayout, QLabel]:
        row = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("pageTitle")
        s = QLabel(subtitle)
        s.setObjectName("pageSubtitle")
        s.setWordWrap(True)
        col.addWidget(t)
        col.addWidget(s)
        row.addLayout(col, 1)
        badge = QLabel("")
        badge.setObjectName("badgeAccent")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        if next_page is not None:
            target_idx, next_label = next_page
            btn_next = QPushButton(f"{next_label} →")
            btn_next.setObjectName("nextBtn")
            btn_next.clicked.connect(lambda checked=False, i=target_idx: self.switch_page(i))
            row.addWidget(btn_next, 0, Qt.AlignmentFlag.AlignTop)
        return row, badge

    def _on_quick_autopilot(self) -> None:
        """One-click guided pipeline: Clean -> Stat Test -> Train ML."""
        if self.raw_df is None:
            return
        self._on_apply_preprocessing()
        self.viz_done = True
        try:
            self._on_run_stat_test()
        except Exception:
            pass
        self.switch_page(4)
        self._on_train_ml()

    def switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == idx)
        if idx == 3:
            self.viz_done = True
            self._update_crisp_checklist()
        if idx == 5:
            self._update_crisp_checklist()

    def apply_theme(self, theme_name: str) -> None:
        self.theme_name = theme_name
        palette = THEMES[theme_name]
        self.setStyleSheet(build_qss(theme_name))
        self.theme_btn.setText("Yumuşak Açık Tema" if theme_name == "dark" else "Gece Koyu Tema")
        for chart in self.all_charts:
            chart.apply_theme(palette)

    def toggle_theme(self) -> None:
        self.apply_theme("light" if self.theme_name == "dark" else "dark")

    def _on_show_project_guide(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("VeriLab Studio — Proje & CRISP-DM Rehberi")
        dlg.resize(740, 580)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        hdr = QLabel("Turkcell Geleceği Yazanlar — VeriLab Studio Rehberi")
        hdr.setObjectName("pageTitle")
        hdr.setStyleSheet("font-size: 20px;")
        sub = QLabel(
            "Uçtan uca veri bilimi proje döngüsünü (CRISP-DM) tek bir etkileşimli masaüstü uygulamasında "
            "uygulamalı olarak göstermek için tasarlanmıştır."
        )
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(hdr)
        lay.addWidget(sub)

        body = QTextEdit()
        body.setReadOnly(True)
        body.setHtml(
            """
            <h3 style='margin-top:4px;'>1. CRISP-DM 6 Aşamalı İş Akışı</h3>
            <ul>
              <li><b>Aşama 1 — İşi Anlama (Business Understanding):</b> Her veri seti için sektör, iş problemi ve başarı kriteri tanımlanır.</li>
              <li><b>Aşama 2 — Veriyi Anlama (EDA):</b> Veri kalitesi skoru, sütun profili, gizli boşluklar, otomatik korelasyon ve hedef dağılımı çıkarılır.</li>
              <li><b>Aşama 3 — Veriyi Hazırlama:</b> Metin görünümlü sayılar (örn. TotalCharges) dönüştürülür; tekrarlanan satırlar, eksik değerler ve IQR aykırı değerleri temizlenir.</li>
              <li><b>Aşama 4 — İstatistik & Görselleştirme:</b> Shapiro-Wilk, Welch t-testi, Mann-Whitney U, ANOVA, Ki-Kare ve Korelasyon testleri ile hipotezler doğrulanır.</li>
              <li><b>Aşama 5 — Modelleme & Değerlendirme:</b> Otomatik <code>Pipeline + ColumnTransformer</code> ile 5-Fold Çapraz Doğrulama (CV) destekli Sınıflandırma, Regresyon ve K-Means + PCA modelleri karşılaştırılır.</li>
              <li><b>Aşama 6 — Kullanıma Alma (Deployment):</b> En iyi model <code>.joblib</code> olarak kaydedilip yüklenebilir, canlı tekil tahmin ile iş aksiyonu önerisi alınır ve gömülü grafikli HTML5 rapor dışa aktarılır.</li>
            </ul>
            <h3>2. Turkcell Geleceği Yazanlar Müfredat Eşleşmesi</h3>
            <ul>
              <li><b>Veri Okuryazarlığı & Python (101–401):</b> Modüler mimari (<code>src/</code>), dataclass, <code>QThread</code> asenkron eğitim.</li>
              <li><b>Veri Manipülasyonu & Ön İşleme:</b> Pandas 3.x, NumPy, tip dönüşümü, gizli boşluk tespiti, IQR baskılama/çıkarma.</li>
              <li><b>Veri Bilimi için İstatistik (101–201):</b> Betimsel istatistikler (çarpıklık, basıklık) ve 5 farklı SciPy hipotez testi.</li>
              <li><b>Makine Öğrenmesi (101–501):</b> Sınıflandırma (Accuracy/F1/ROC-AUC), Regresyon (MAE/RMSE/R²), Kümeleme (Silhouette/Davies-Bouldin/PCA).</li>
            </ul>
            <h3>3. Entegre Açık Kaynak Veri Setleri</h3>
            <ul>
              <li><b>Telco Customer Churn (7.043 × 21):</b> Sınıflandırma — Telekom müşteri kaybı tahmini.</li>
              <li><b>California Housing (20.640 × 10):</b> Regresyon — Bölgesel konut fiyat değerlemesi.</li>
              <li><b>Mall Customers (200 × 5):</b> Kümeleme — Denetimsiz müşteri segmentasyonu.</li>
            </ul>
            """
        )
        lay.addWidget(body, 1)

        btn_close = QPushButton("Kapat")
        btn_close.setObjectName("primaryBtn")
        btn_close.clicked.connect(dlg.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)
        dlg.exec()

    # ---------------- Page 1: EDA ----------------

    def _build_page_eda(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 22, 24, 24)
        lay.setSpacing(15)

        hdr, self.eda_badge = self._page_header(
            "Veri Keşfi ve Profilleme (EDA)",
            "Veri setinin boyutu, veri kalitesi skoru, otomatik içgörüler ve CRISP-DM iş problemi bağlamı.",
            next_page=(1, "Sonraki: Ön İşleme"),
        )
        lay.addLayout(hdr)

        banner, b_lay = _make_card("bannerCard")
        b_top = QHBoxLayout()
        self.eda_desc_title = QLabel("")
        self.eda_desc_title.setObjectName("sectionTitle")
        self.eda_domain_badge = QLabel("")
        self.eda_domain_badge.setObjectName("badgeGold")
        self.eda_quality_badge = QLabel("Veri Kalitesi: —")
        self.eda_quality_badge.setObjectName("badgeSuccess")
        b_top.addWidget(self.eda_desc_title, 1)
        b_top.addWidget(self.eda_domain_badge)
        b_top.addWidget(self.eda_quality_badge)
        b_lay.addLayout(b_top)

        self.eda_desc_body = QLabel("")
        self.eda_desc_body.setObjectName("muted")
        self.eda_desc_body.setWordWrap(True)
        b_lay.addWidget(self.eda_desc_body)

        self.eda_goal_label = QLabel("")
        self.eda_goal_label.setWordWrap(True)
        self.eda_goal_label.setStyleSheet("font-size: 12.5px;")
        b_lay.addWidget(self.eda_goal_label)

        self.eda_tags_row = QHBoxLayout()
        self.eda_tags_row.setSpacing(6)
        b_lay.addLayout(self.eda_tags_row)
        lay.addWidget(banner)

        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(12)
        c1, self.kpi_rows, self.kpi_rows_note = _make_kpi("Satır Sayısı", card_style="kpiBlue")
        c2, self.kpi_cols, self.kpi_cols_note = _make_kpi("Sütun Sayısı", card_style="kpiGold")
        c3, self.kpi_miss, self.kpi_miss_note = _make_kpi("Eksik Hücre", card_style="kpiAmber")
        c4, self.kpi_dup, self.kpi_dup_note = _make_kpi("Tekrarlanan Satır", card_style="kpiPurple")
        c5, self.kpi_mem, self.kpi_mem_note = _make_kpi("Bellek Kullanımı", card_style="kpiEmerald")
        for i, card in enumerate((c1, c2, c3, c4, c5)):
            kpi_grid.addWidget(card, 0, i)
        lay.addLayout(kpi_grid)

        insight_card, ins_lay = _make_card("insightCard")
        ins_title = QLabel("Otomatik Veri İçgörüleri ve Önerilen CRISP-DM Akışı")
        ins_title.setObjectName("sectionTitle")
        self.eda_insights_label = QLabel("")
        self.eda_insights_label.setWordWrap(True)
        self.eda_insights_label.setStyleSheet("line-height: 145%; font-size: 12.5px;")
        ins_lay.addWidget(ins_title)
        ins_lay.addWidget(self.eda_insights_label)
        lay.addWidget(insight_card)

        prof_card, p_lay = _make_card()
        pt = QLabel("Sütun Profili Özeti")
        pt.setObjectName("sectionTitle")
        p_lay.addWidget(pt)
        self.eda_profile_table = _make_table(min_height=220)
        p_lay.addWidget(self.eda_profile_table)
        lay.addWidget(prof_card)

        prev_card, pv_lay = _make_card()
        pvt = QLabel("Veri Önizleme (İlk 30 Kayıt)")
        pvt.setObjectName("sectionTitle")
        pv_lay.addWidget(pvt)
        self.eda_preview_table = _make_table(min_height=230)
        pv_lay.addWidget(self.eda_preview_table)
        lay.addWidget(prev_card)
        return page

    # ---------------- Page 2: Preprocessing ----------------

    def _build_page_preprocess(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 22, 24, 24)
        lay.setSpacing(16)

        hdr, self.prep_badge = self._page_header(
            "Veri Ön İşleme Laboratuvarı",
            "Metin olarak saklanan sayıları dönüştürün, eksik ve aykırı değerleri temizleyin, tekrarları kaldırın.",
            next_page=(2, "Sonraki: İstatistik"),
        )
        lay.addLayout(hdr)

        top = QHBoxLayout()
        top.setSpacing(16)

        ctrl_card, c_lay = _make_card()
        ctrl_card.setFixedWidth(400)
        ct = QLabel("Temizleme ve Hazırlama Ayarları")
        ct.setObjectName("sectionTitle")
        c_lay.addWidget(ct)

        self.chk_coerce = QCheckBox("Metin sayıları dönüştür (örn. TotalCharges)")
        self.chk_coerce.setChecked(True)
        self.chk_dups = QCheckBox("Tekrarlanan (duplike) satırları kaldır")
        self.chk_dups.setChecked(True)
        c_lay.addWidget(self.chk_coerce)
        c_lay.addWidget(self.chk_dups)

        form = QFormLayout()
        form.setSpacing(10)
        self.cmb_missing = QComboBox()
        self.cmb_missing.addItem("Medyan (sayısal) / Mod (kategorik)", "median_mode")
        self.cmb_missing.addItem("Ortalama (sayısal) / Mod (kategorik)", "mean_mode")
        self.cmb_missing.addItem("Eksik satırları sil", "drop_rows")
        form.addRow("Eksik Değer:", self.cmb_missing)

        self.cmb_outlier = QComboBox()
        self.cmb_outlier.addItem("Dokunma", "none")
        self.cmb_outlier.addItem("IQR ile Baskıla (Clip)", "iqr_clip")
        self.cmb_outlier.addItem("IQR ile Satırları Çıkar", "iqr_drop")
        form.addRow("Aykırı Değer:", self.cmb_outlier)

        self.cmb_scaler = QComboBox()
        self.cmb_scaler.addItem("StandardScaler (Z-skoru)", "standard")
        self.cmb_scaler.addItem("MinMaxScaler [0, 1]", "minmax")
        self.cmb_scaler.addItem("Ölçekleme Yok", "none")
        form.addRow("ML Ölçekleyici:", self.cmb_scaler)
        c_lay.addLayout(form)

        btn_row = QHBoxLayout()
        btn_apply = QPushButton("Ön İşlemeyi Uygula")
        btn_apply.setObjectName("primaryBtn")
        btn_apply.clicked.connect(self._on_apply_preprocessing)
        btn_reset = QPushButton("Ham Veriye Dön")
        btn_reset.clicked.connect(self._on_reset_raw)
        btn_row.addWidget(btn_apply)
        btn_row.addWidget(btn_reset)
        c_lay.addLayout(btn_row)

        btn_save_csv = QPushButton("Temiz CSV Kaydet")
        btn_save_csv.clicked.connect(self._on_save_clean_csv)
        c_lay.addWidget(btn_save_csv)
        c_lay.addStretch(1)
        top.addWidget(ctrl_card, 0)

        chart_card, ch_lay = _make_card()
        cht = QLabel("Eksik Değer Dağılımı")
        cht.setObjectName("sectionTitle")
        ch_lay.addWidget(cht)
        self.prep_chart = MplChartWidget(height=2.9)
        self.prep_chart.setMinimumHeight(250)
        self.all_charts.append(self.prep_chart)
        ch_lay.addWidget(self.prep_chart)
        top.addWidget(chart_card, 1)
        lay.addLayout(top)

        cmp_grid = QGridLayout()
        cmp_grid.setSpacing(12)
        p1, self.prep_rows_before, self.prep_rows_before_note = _make_kpi("Önce: Satır", note_text="Ham veri seti", card_style="kpiBlue")
        p2, self.prep_rows_after, self.prep_rows_after_note = _make_kpi("Sonra: Satır", note_text="Aktif çalışma verisi", card_style="kpiPurple")
        p3, self.prep_miss_before, self.prep_miss_before_note = _make_kpi("Önce: Eksik Hücre", note_text="NaN + gizli boşluk", card_style="kpiAmber")
        p4, self.prep_miss_after, self.prep_miss_after_note = _make_kpi("Sonra: Eksik Hücre", note_text="Temizlik sonrası", card_style="kpiEmerald")
        for i, card in enumerate((p1, p2, p3, p4)):
            cmp_grid.addWidget(card, 0, i)
        lay.addLayout(cmp_grid)

        guide_card, g_lay = _make_card("insightCard")
        gt = QLabel("Ön İşleme Yöntem Rehberi")
        gt.setObjectName("sectionTitle")
        self.prep_guide_label = QLabel(
            "<b>Medyan / Mod:</b> Aykırı değerlere karşı dayanıklıdır, çarpık dağılımlarda ortalamadan daha güvenlidir.  •  "
            "<b>IQR Baskılama (Clip):</b> Uç değerleri silmeden Q1 − 1.5·IQR ve Q3 + 1.5·IQR sınırına çeker.  •  "
            "<b>StandardScaler:</b> Özellikleri ortalama 0, standart sapma 1 ölçeğine getirir (Logistic Regression ve K-Means için kritiktir)."
        )
        self.prep_guide_label.setWordWrap(True)
        self.prep_guide_label.setStyleSheet("line-height: 140%; font-size: 12.5px;")
        g_lay.addWidget(gt)
        g_lay.addWidget(self.prep_guide_label)
        lay.addWidget(guide_card)

        log_card, l_lay = _make_card()
        lt = QLabel("İşlem Günlüğü")
        lt.setObjectName("sectionTitle")
        l_lay.addWidget(lt)
        self.prep_log = QTextEdit()
        self.prep_log.setReadOnly(True)
        self.prep_log.setMinimumHeight(130)
        self.prep_log.setMaximumHeight(175)
        l_lay.addWidget(self.prep_log)
        lay.addWidget(log_card)
        return page

    # ---------------- Page 3: Statistics ----------------

    def _build_page_stats(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 22, 24, 24)
        lay.setSpacing(16)

        hdr, self.stat_badge = self._page_header(
            "İstatistik ve Hipotez Testleri",
            "Betimsel istatistikler, normallik, Welch t-testi, Mann-Whitney U, ANOVA, Ki-Kare ve korelasyon.",
            next_page=(3, "Sonraki: Görselleştirme"),
        )
        lay.addLayout(hdr)

        desc_card, d_lay = _make_card()
        dt = QLabel("Betimsel İstatistik Tablosu (Sayısal Değişkenler)")
        dt.setObjectName("sectionTitle")
        d_lay.addWidget(dt)
        self.stat_desc_table = _make_table(min_height=205)
        d_lay.addWidget(self.stat_desc_table)
        lay.addWidget(desc_card)

        bottom = QHBoxLayout()
        bottom.setSpacing(16)

        test_card, t_lay = _make_card()
        test_card.setFixedWidth(400)
        tt = QLabel("Etkileşimli Hipotez Testi")
        tt.setObjectName("sectionTitle")
        t_lay.addWidget(tt)

        form = QFormLayout()
        form.setSpacing(9)
        self.cmb_test_type = QComboBox()
        self.cmb_test_type.addItem("Normallik Testi (Shapiro-Wilk)", "normality")
        self.cmb_test_type.addItem("İki Grup (Welch t / Mann-Whitney U)", "two_group")
        self.cmb_test_type.addItem("Çoklu Grup (One-Way ANOVA)", "anova")
        self.cmb_test_type.addItem("Bağımsızlık (Ki-Kare)", "chi_square")
        self.cmb_test_type.addItem("Korelasyon (Pearson & Spearman)", "correlation")
        self.cmb_test_type.currentIndexChanged.connect(self._sync_stat_selectors)
        form.addRow("Test Türü:", self.cmb_test_type)

        self.cmb_stat_col1 = QComboBox()
        self.cmb_stat_col2 = QComboBox()
        self.lbl_stat_col1 = QLabel("Değişken 1:")
        self.lbl_stat_col2 = QLabel("Değişken 2:")
        form.addRow(self.lbl_stat_col1, self.cmb_stat_col1)
        form.addRow(self.lbl_stat_col2, self.cmb_stat_col2)
        t_lay.addLayout(form)

        btn_run_stat = QPushButton("Testi Çalıştır")
        btn_run_stat.setObjectName("primaryBtn")
        btn_run_stat.clicked.connect(self._on_run_stat_test)
        t_lay.addWidget(btn_run_stat)

        guide_box, sg_lay = _make_card("insightCard")
        self.stat_guide_label = QLabel(STAT_TEST_GUIDES["normality"])
        self.stat_guide_label.setWordWrap(True)
        self.stat_guide_label.setStyleSheet("font-size: 12px; line-height: 138%;")
        sg_lay.addWidget(self.stat_guide_label)
        t_lay.addWidget(guide_box)

        res_box, r_lay = _make_card("bannerCard")
        self.stat_result_title = QLabel("Henüz test çalıştırılmadı")
        self.stat_result_title.setObjectName("sectionTitle")
        self.stat_result_title.setWordWrap(True)
        self.stat_result_metrics = QLabel("Test türünü seçip 'Testi Çalıştır' düğmesine tıklayın.")
        self.stat_result_metrics.setWordWrap(True)
        self.stat_result_secondary = QLabel("")
        self.stat_result_secondary.setObjectName("muted")
        self.stat_result_secondary.setWordWrap(True)
        self.stat_result_interp = QLabel("")
        self.stat_result_interp.setWordWrap(True)
        r_lay.addWidget(self.stat_result_title)
        r_lay.addWidget(self.stat_result_metrics)
        r_lay.addWidget(self.stat_result_secondary)
        r_lay.addWidget(self.stat_result_interp)
        t_lay.addWidget(res_box)
        t_lay.addStretch(1)
        bottom.addWidget(test_card, 0)

        ch_card, c_lay = _make_card()
        ct = QLabel("İstatistiksel Grafik")
        ct.setObjectName("sectionTitle")
        c_lay.addWidget(ct)
        self.stat_chart = MplChartWidget(width=5.2, height=3.4)
        self.stat_chart.setMinimumHeight(320)
        self.all_charts.append(self.stat_chart)
        c_lay.addWidget(self.stat_chart)
        bottom.addWidget(ch_card, 1)
        lay.addLayout(bottom)
        return page

    # ---------------- Page 4: Visualization Studio ----------------

    def _build_page_viz(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 22, 24, 24)
        lay.setSpacing(16)

        hdr, self.viz_badge = self._page_header(
            "Veri Görselleştirme Stüdyosu",
            "Histogram, kutu grafiği, saçılım, kategori çubuk grafiği ve korelasyon ısı haritası üretin.",
            next_page=(4, "Sonraki: Makine Öğrenmesi"),
        )
        lay.addLayout(hdr)

        ctrl_card, c_lay = _make_card()
        row = QHBoxLayout()
        row.setSpacing(12)

        self.cmb_viz_type = QComboBox()
        self.cmb_viz_type.addItem("Histogram + KDE", "hist")
        self.cmb_viz_type.addItem("Kutu Grafiği (Boxplot)", "box")
        self.cmb_viz_type.addItem("Saçılım (Scatter)", "scatter")
        self.cmb_viz_type.addItem("Kategori Çubuk Grafiği", "bar")
        self.cmb_viz_type.addItem("Korelasyon Isı Haritası", "heatmap")
        self.cmb_viz_type.currentIndexChanged.connect(self._render_viz_chart)

        self.cmb_viz_x = QComboBox()
        self.cmb_viz_y = QComboBox()
        self.cmb_viz_hue = QComboBox()
        for w in (self.cmb_viz_x, self.cmb_viz_y, self.cmb_viz_hue):
            w.setMinimumWidth(120)
            w.setMaximumWidth(175)
            w.currentIndexChanged.connect(self._render_viz_chart)

        row.addWidget(QLabel("Grafik:"))
        row.addWidget(self.cmb_viz_type)
        row.addWidget(QLabel("X:"))
        row.addWidget(self.cmb_viz_x)
        row.addWidget(QLabel("Y:"))
        row.addWidget(self.cmb_viz_y)
        row.addWidget(QLabel("Grup:"))
        row.addWidget(self.cmb_viz_hue)
        row.addStretch(1)

        btn_save = QPushButton("PNG Kaydet")
        btn_save.setObjectName("primaryBtn")
        btn_save.clicked.connect(self._on_save_viz_png)
        row.addWidget(btn_save)
        c_lay.addLayout(row)
        lay.addWidget(ctrl_card)

        ch_card, ch_lay = _make_card()
        self.viz_chart = MplChartWidget(width=9.0, height=4.8)
        self.viz_chart.setMinimumHeight(455)
        self.all_charts.append(self.viz_chart)
        ch_lay.addWidget(self.viz_chart)
        lay.addWidget(ch_card, 1)

        viz_ins_card, vi_lay = _make_card("insightCard")
        self.viz_insight_label = QLabel("Grafik yorumu ve temel dağılım özeti burada gösterilir.")
        self.viz_insight_label.setWordWrap(True)
        self.viz_insight_label.setStyleSheet("font-size: 12.5px; line-height: 140%;")
        vi_lay.addWidget(self.viz_insight_label)
        lay.addWidget(viz_ins_card)
        return page

    # ---------------- Page 5: Machine Learning ----------------

    def _build_page_ml(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 22, 24, 24)
        lay.setSpacing(16)

        hdr, self.ml_badge = self._page_header(
            "Makine Öğrenmesi & Model Karşılaştırma",
            "Sınıflandırma, regresyon ve kümeleme modellerini otomatik boru hattıyla (Pipeline) eğitip karşılaştırın.",
            next_page=(5, "Sonraki: Canlı Tahmin"),
        )
        lay.addLayout(hdr)

        body = QHBoxLayout()
        body.setSpacing(16)

        cfg_card, c_lay = _make_card()
        cfg_card.setFixedWidth(300)
        ct = QLabel("Model Konfigürasyonu")
        ct.setObjectName("sectionTitle")
        c_lay.addWidget(ct)

        form = QFormLayout()
        form.setSpacing(8)
        self.cmb_ml_task = QComboBox()
        self.cmb_ml_task.addItem("Sınıflandırma", "classification")
        self.cmb_ml_task.addItem("Regresyon", "regression")
        self.cmb_ml_task.addItem("Kümeleme (K-Means)", "clustering")
        self.cmb_ml_task.currentIndexChanged.connect(self._on_ml_task_changed)
        form.addRow("Görev:", self.cmb_ml_task)

        self.cmb_ml_target = QComboBox()
        self.lbl_ml_target = QLabel("Hedef (y):")
        form.addRow(self.lbl_ml_target, self.cmb_ml_target)

        self.spin_test_size = QSpinBox()
        self.spin_test_size.setRange(10, 40)
        self.spin_test_size.setValue(20)
        self.spin_test_size.setSuffix(" %")
        self.lbl_test_size = QLabel("Test Oranı:")
        form.addRow(self.lbl_test_size, self.spin_test_size)

        self.cmb_cluster_k = QComboBox()
        self.cmb_cluster_k.addItem("Otomatik (En İyi Silhouette)", None)
        for kv in range(2, 9):
            self.cmb_cluster_k.addItem(f"{kv} Küme", kv)
        self.lbl_cluster_k = QLabel("Küme:")
        form.addRow(self.lbl_cluster_k, self.cmb_cluster_k)

        self.spin_n_estimators = QSpinBox()
        self.spin_n_estimators.setRange(20, 300)
        self.spin_n_estimators.setSingleStep(20)
        self.spin_n_estimators.setValue(80)
        self.lbl_n_estimators = QLabel("Ağaç Sayısı:")
        form.addRow(self.lbl_n_estimators, self.spin_n_estimators)

        self.spin_max_depth = QSpinBox()
        self.spin_max_depth.setRange(2, 30)
        self.spin_max_depth.setValue(12)
        self.lbl_max_depth = QLabel("Maks. Derinlik:")
        form.addRow(self.lbl_max_depth, self.spin_max_depth)
        c_lay.addLayout(form)

        self.chk_cv = QCheckBox("5-Fold Çapraz Doğrulama (CV)")
        self.chk_cv.setChecked(True)
        c_lay.addWidget(self.chk_cv)

        c_lay.addWidget(QLabel("Özellikler (ID sütunları hariç):"))
        self.lst_ml_features = QListWidget()
        self.lst_ml_features.setMinimumHeight(210)
        c_lay.addWidget(self.lst_ml_features, 1)

        sel_row = QHBoxLayout()
        b_all = QPushButton("Tümünü Seç")
        b_all.clicked.connect(lambda: self._set_all_features(True))
        b_none = QPushButton("Temizle")
        b_none.clicked.connect(lambda: self._set_all_features(False))
        sel_row.addWidget(b_all)
        sel_row.addWidget(b_none)
        c_lay.addLayout(sel_row)

        self.btn_train = QPushButton("Modelleri Eğit ve Karşılaştır")
        self.btn_train.setObjectName("primaryBtn")
        self.btn_train.clicked.connect(self._on_train_ml)
        c_lay.addWidget(self.btn_train)

        self.ml_progress = QProgressBar()
        self.ml_progress.setRange(0, 0)
        self.ml_progress.setFixedHeight(8)
        self.ml_progress.setTextVisible(False)
        self.ml_progress.setVisible(False)
        c_lay.addWidget(self.ml_progress)

        self.ml_status = QLabel("Hazır")
        self.ml_status.setObjectName("muted")
        self.ml_status.setWordWrap(True)
        c_lay.addWidget(self.ml_status)

        body.addWidget(cfg_card, 0)

        # Right results column
        right = QVBoxLayout()
        right.setSpacing(14)

        met_card, m_lay = _make_card()
        m_hdr = QHBoxLayout()
        mt = QLabel("Model Performans Tablosu")
        mt.setObjectName("sectionTitle")
        self.ml_best_badge = QLabel("Model bekleniyor")
        self.ml_best_badge.setObjectName("badgeSuccess")
        self.btn_save_model_ml = QPushButton("Modeli Kaydet (.joblib)")
        self.btn_save_model_ml.setEnabled(False)
        self.btn_save_model_ml.clicked.connect(self._on_save_model)
        m_hdr.addWidget(mt)
        m_hdr.addStretch(1)
        m_hdr.addWidget(self.ml_best_badge)
        m_hdr.addWidget(self.btn_save_model_ml)
        m_lay.addLayout(m_hdr)
        self.ml_metrics_table = _make_table(min_height=135)
        self.ml_metrics_table.setMaximumHeight(168)
        m_lay.addWidget(self.ml_metrics_table)
        self.ml_insight_label = QLabel(
            "Model eğitildiğinde en iyi algoritmanın değerlendirme özeti ve önerisi burada görüntülenir."
        )
        self.ml_insight_label.setObjectName("muted")
        self.ml_insight_label.setWordWrap(True)
        self.ml_insight_label.setStyleSheet("font-size: 12px;")
        m_lay.addWidget(self.ml_insight_label)
        right.addWidget(met_card)

        self.ml_tabs = QTabWidget()
        self.ml_chart_1 = MplChartWidget(width=5.5, height=3.6)
        self.ml_chart_2 = MplChartWidget(width=5.5, height=3.6)
        self.ml_chart_3 = MplChartWidget(width=5.5, height=3.6)
        self.ml_chart_4 = MplChartWidget(width=5.5, height=3.6)
        for ch in (self.ml_chart_1, self.ml_chart_2, self.ml_chart_3, self.ml_chart_4):
            ch.setMinimumHeight(330)
            self.all_charts.append(ch)
        self.ml_tabs.addTab(self.ml_chart_1, "Karşılaştırma")
        self.ml_tabs.addTab(self.ml_chart_2, "Değerlendirme 1")
        self.ml_tabs.addTab(self.ml_chart_3, "Değerlendirme 2")
        self.ml_tabs.addTab(self.ml_chart_4, "Özellik Önemi")
        right.addWidget(self.ml_tabs, 1)

        body.addLayout(right, 1)
        lay.addLayout(body, 1)
        return page

    # ---------------- Page 6: Live Prediction & CRISP-DM ----------------

    def _build_page_predict(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 22, 24, 24)
        lay.setSpacing(16)

        hdr, self.pred_badge = self._page_header(
            "Canlı Tahmin ve CRISP-DM Proje Döngüsü",
            "Eğitilen en iyi modeli kullanarak yeni bir kayıt için anında tahmin alın ve proje aşamalarını izleyin.",
        )
        lay.addLayout(hdr)

        top = QHBoxLayout()
        top.setSpacing(16)

        form_card, f_lay = _make_card()
        ft = QLabel("Tahmin Girdi Formu")
        ft.setObjectName("sectionTitle")
        f_lay.addWidget(ft)

        self.pred_hint = QLabel("Önce '5. Makine Öğrenmesi' sekmesinden bir model eğitin.")
        self.pred_hint.setObjectName("muted")
        self.pred_hint.setWordWrap(True)
        f_lay.addWidget(self.pred_hint)

        self.pred_form_host = QWidget()
        self.pred_form_grid = QGridLayout(self.pred_form_host)
        self.pred_form_grid.setContentsMargins(0, 2, 0, 2)
        self.pred_form_grid.setSpacing(6)
        f_lay.addWidget(self.pred_form_host)

        self.btn_predict = QPushButton("Tahmin Et")
        self.btn_predict.setObjectName("primaryBtn")
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self._on_run_prediction)
        f_lay.addWidget(self.btn_predict)
        f_lay.addStretch(1)
        top.addWidget(form_card, 3)

        out_card, o_lay = _make_card()
        out_card.setMinimumWidth(340)
        ot = QLabel("Tahmin Sonucu")
        ot.setObjectName("sectionTitle")
        o_lay.addWidget(ot)

        self.pred_result_val = QLabel("—")
        self.pred_result_val.setObjectName("pageTitle")
        self.pred_result_val.setWordWrap(True)
        self.pred_result_sub = QLabel("Model eğitildikten sonra canlı sonuç burada görüntülenir.")
        self.pred_result_sub.setObjectName("muted")
        self.pred_result_sub.setWordWrap(True)
        o_lay.addWidget(self.pred_result_val)
        o_lay.addWidget(self.pred_result_sub)

        self.pred_prob_box = QVBoxLayout()
        self.pred_prob_box.setSpacing(8)
        o_lay.addLayout(self.pred_prob_box)

        action_card, act_lay = _make_card("actionCard")
        act_hdr = QHBoxLayout()
        act_title = QLabel("Karar & İş Aksiyonu Önerisi")
        act_title.setObjectName("sectionTitle")
        self.pred_risk_badge = QLabel("Bekleniyor")
        self.pred_risk_badge.setObjectName("badgeAccent")
        act_hdr.addWidget(act_title, 1)
        act_hdr.addWidget(self.pred_risk_badge)
        act_lay.addLayout(act_hdr)
        self.pred_action_text = QLabel(
            "Tahmin çalıştırıldığında bu kayıt için risk seviyesi, istatistiksel kıyaslama ve "
            "önerilen iş aksiyonu burada otomatik olarak oluşturulur."
        )
        self.pred_action_text.setWordWrap(True)
        self.pred_action_text.setStyleSheet("font-size: 12.5px; line-height: 145%;")
        act_lay.addWidget(self.pred_action_text)
        o_lay.addWidget(action_card)
        o_lay.addStretch(1)
        top.addWidget(out_card, 2)
        lay.addLayout(top)

        crisp_card, cr_lay = _make_card()
        cr_hdr = QHBoxLayout()
        crt = QLabel("CRISP-DM 6 Aşama İlerleme Takibi")
        crt.setObjectName("sectionTitle")
        self.btn_save_model_pred = QPushButton("Modeli Kaydet (.joblib)")
        self.btn_save_model_pred.setEnabled(False)
        self.btn_save_model_pred.clicked.connect(self._on_save_model)
        btn_load_model = QPushButton("Model Yükle (.joblib)")
        btn_load_model.clicked.connect(self._on_load_model)
        btn_export_html = QPushButton("HTML Raporu Dışa Aktar")
        btn_export_html.setObjectName("primaryBtn")
        btn_export_html.clicked.connect(self._on_export_html_report)
        cr_hdr.addWidget(crt)
        cr_hdr.addStretch(1)
        cr_hdr.addWidget(btn_load_model)
        cr_hdr.addWidget(self.btn_save_model_pred)
        cr_hdr.addWidget(btn_export_html)
        cr_lay.addLayout(cr_hdr)
        self.crisp_progress = QProgressBar()
        self.crisp_progress.setRange(0, 6)
        cr_lay.addWidget(self.crisp_progress)
        self.crisp_list = QLabel("")
        self.crisp_list.setWordWrap(True)
        self.crisp_list.setStyleSheet("line-height: 140%; font-size: 12.5px;")
        cr_lay.addWidget(self.crisp_list)
        lay.addWidget(crisp_card)
        return page

    # ---------------- Dataset Loading & Sync ----------------

    def _on_dataset_combo_changed(self, index: int) -> None:
        key = self.ds_combo.itemData(index)
        if key:
            self.load_builtin_dataset(key)

    def load_builtin_dataset(self, key: str) -> None:
        spec = next((s for s in BUILTIN_DATASETS if s.key == key), None)
        if spec is None:
            return
        try:
            df = load_csv(spec.path)
        except Exception as exc:
            QMessageBox.critical(self, "Veri Yükleme Hatası", f"{spec.title} yüklenemedi:\n{exc}")
            return
        self.current_spec = spec
        self.current_name = spec.title
        self._set_dataframe(df)

    def _on_load_custom_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "CSV Veri Seti Seç",
            str(Path.home()),
            "CSV Dosyaları (*.csv);;Tüm Dosyalar (*.*)",
        )
        if not path:
            return
        try:
            df = load_csv(path)
        except Exception as exc:
            QMessageBox.critical(self, "CSV Hatası", str(exc))
            return
        self.current_spec = None
        self.current_name = Path(path).name
        self._set_dataframe(df)

    def _set_dataframe(self, df: pd.DataFrame) -> None:
        self.raw_df = df.copy()
        self.df = df.copy()
        self.last_report = None
        self.stat_done = False
        self.viz_done = False
        self.ml_result = None
        self.pred_done = False
        self._refresh_all_views()

    def _refresh_all_views(self) -> None:
        if self.df is None:
            return
        badge_text = self.current_name
        for b in (self.eda_badge, self.prep_badge, self.stat_badge, self.viz_badge, self.ml_badge, self.pred_badge):
            b.setText(badge_text)

        self._refresh_eda()
        self._refresh_preprocess_view()
        self._refresh_stat_selectors()
        self._refresh_viz_selectors()
        self._refresh_ml_controls()
        self._rebuild_prediction_form()
        self._update_crisp_checklist()

    def _refresh_eda(self) -> None:
        df = self.df
        if df is None:
            return
        prof = profile_dataframe(df)
        eff_miss = prof.missing_cells + prof.hidden_missing_cells
        total_cells = max(1, prof.rows * prof.cols)
        miss_ratio = eff_miss / total_cells
        dup_ratio = prof.duplicate_rows / max(1, prof.rows)
        quality_score = max(0, min(100, int(round(100 - (miss_ratio * 220) - (dup_ratio * 120) - (3 if prof.hidden_missing_cells > 0 else 0)))))

        # Clear old tag pills
        while self.eda_tags_row.count():
            item = self.eda_tags_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if self.current_spec is not None:
            self.eda_desc_title.setText(f"{self.current_spec.title} — {self.current_spec.subtitle}")
            self.eda_domain_badge.setText(self.current_spec.domain)
            self.eda_desc_body.setText(
                f"{self.current_spec.description}  •  Kaynak: {self.current_spec.source_name}"
            )
            self.eda_goal_label.setText(f"<b>CRISP-DM İş Hedefi:</b> {self.current_spec.business_goal}")
            for tag_txt in self.current_spec.curriculum_tags:
                pill = QLabel(f"# {tag_txt}")
                pill.setObjectName("tagPill")
                self.eda_tags_row.addWidget(pill)
        else:
            self.eda_desc_title.setText(f"Özel Veri Seti — {self.current_name}")
            self.eda_domain_badge.setText("Özel CSV")
            self.eda_desc_body.setText(
                "Kullanıcı tarafından yüklenen özel CSV dosyası üzerinde tüm CRISP-DM adımları aktif olarak çalışır."
            )
            self.eda_goal_label.setText(
                "<b>CRISP-DM İş Hedefi:</b> Veri kalitesini değerlendirip istatistiksel testler ve makine öğrenmesi ile öngörü üretmek."
            )
            for tag_txt in ("Özel Veri Seti", "CRISP-DM", "Otomatik Pipeline"):
                pill = QLabel(f"# {tag_txt}")
                pill.setObjectName("tagPill")
                self.eda_tags_row.addWidget(pill)
        self.eda_tags_row.addStretch(1)

        self.eda_quality_badge.setText(f"Veri Kalitesi: {quality_score}/100")
        self.eda_quality_badge.setObjectName("badgeSuccess" if quality_score >= 92 else "badgeWarning")
        self.eda_quality_badge.style().unpolish(self.eda_quality_badge)
        self.eda_quality_badge.style().polish(self.eda_quality_badge)

        self.kpi_rows.setText(_fmt_int(prof.rows))
        self.kpi_rows_note.setText("Toplam gözlem")
        self.kpi_cols.setText(str(prof.cols))
        self.kpi_cols_note.setText(f"{len(prof.numeric_cols)} sayısal, {len(prof.categorical_cols)} kategorik")
        self.kpi_miss.setText(_fmt_int(eff_miss))
        if prof.hidden_missing_cells > 0:
            self.kpi_miss_note.setText(f"{prof.missing_cells} NaN + {prof.hidden_missing_cells} gizli boşluk")
        else:
            self.kpi_miss_note.setText(f"Toplamın %{prof.missing_pct:.2f}'i")
        self.kpi_dup.setText(_fmt_int(prof.duplicate_rows))
        self.kpi_dup_note.setText("Tekrarlanan kayıt")
        self.kpi_mem.setText(f"{prof.memory_kb:.1f} KB")
        self.kpi_mem_note.setText("Bellek boyutu")

        # Build dynamic EDA insights
        bullets: list[str] = []
        if eff_miss > 0:
            miss_s = effective_missing_series(df)
            top_m = miss_s[miss_s > 0].sort_values(ascending=False)
            if not top_m.empty:
                top_col = str(top_m.index[0])
                top_cnt = int(top_m.iloc[0])
                bullets.append(
                    f"<b>Eksik Veri Uyarısı:</b> En fazla eksik/boşluk <b>{top_col}</b> sütununda ({_fmt_int(top_cnt)} kayıt). "
                    "2. sekmede tek tıkla temizleyebilirsiniz."
                )
        else:
            bullets.append("<b>Temiz Veri:</b> Aktif çalışma verisinde eksik veya gizli boşluklu hücre bulunmuyor.")

        corr = correlation_matrix(df)
        if corr.shape[0] >= 2:
            best_pair = None
            best_val = 0.0
            cols = list(corr.columns)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    val = float(corr.iloc[i, j])
                    if not np.isnan(val) and abs(val) > abs(best_val):
                        best_val = val
                        best_pair = (cols[i], cols[j])
            if best_pair is not None:
                bullets.append(
                    f"<b>En Güçlü Sayısal Korelasyon:</b> <b>{best_pair[0]}</b> ↔ <b>{best_pair[1]}</b> (r = {best_val:+.3f})."
                )

        if self.current_spec is not None:
            for ins in self.current_spec.key_insights[:2]:
                bullets.append(ins)
            if self.current_spec.recommended_workflow:
                bullets.append(f"<b>Önerilen Akış:</b> {self.current_spec.recommended_workflow}")
        self.eda_insights_label.setText("<br>".join(f"• {b}" for b in bullets))

        prof_rows = [
            [c.name, c.dtype, c.kind, c.missing_count, f"%{c.missing_pct:.2f}", c.unique_count, c.summary]
            for c in prof.columns
        ]
        _fill_table(
            self.eda_profile_table,
            ["Sütun", "Tip", "Tür", "Eksik", "Eksik %", "Benzersiz", "Özet İstatistik"],
            prof_rows,
        )

        head_df = df.head(30)
        _fill_table(
            self.eda_preview_table,
            [str(c) for c in head_df.columns],
            head_df.values.tolist(),
        )

    # ---------------- Preprocessing Actions ----------------

    def _refresh_preprocess_view(self) -> None:
        if self.raw_df is None or self.df is None:
            return
        self.prep_chart.plot_missing_bars(self.df)
        raw_miss = int(effective_missing_series(self.raw_df).sum())
        cur_miss = int(effective_missing_series(self.df).sum())
        self.prep_rows_before.setText(_fmt_int(len(self.raw_df)))
        self.prep_rows_after.setText(_fmt_int(len(self.df)))
        self.prep_miss_before.setText(_fmt_int(raw_miss))
        self.prep_miss_after.setText(_fmt_int(cur_miss))
        self.prep_miss_after_note.setText("Temiz veri (OK)" if cur_miss == 0 else f"{cur_miss} eksik kaldı")
        if self.last_report is None:
            self.prep_log.setPlainText(
                "Henüz ön işleme uygulanmadı. Soldaki parametreleri ayarlayıp 'Ön İşlemeyi Uygula' düğmesine tıklayın."
            )
        else:
            self.prep_log.setPlainText("\n".join(f"• {line}" for line in self.last_report.logs))

    def _on_apply_preprocessing(self) -> None:
        if self.raw_df is None:
            return
        cfg = PreprocessConfig(
            coerce_numeric_strings=self.chk_coerce.isChecked(),
            drop_duplicates=self.chk_dups.isChecked(),
            missing_strategy=self.cmb_missing.currentData(),
            outlier_strategy=self.cmb_outlier.currentData(),
            scaler=self.cmb_scaler.currentData(),
        )
        id_cols = set(detect_id_columns(self.raw_df))
        cleaned, report = apply_preprocessing(self.raw_df, cfg, exclude_cols=id_cols)
        self.df = cleaned
        self.last_report = report
        self.ml_result = None
        self.pred_done = False
        self._refresh_all_views()

    def _on_reset_raw(self) -> None:
        if self.raw_df is None:
            return
        self.df = self.raw_df.copy()
        self.last_report = None
        self.ml_result = None
        self.pred_done = False
        self._refresh_all_views()

    def _on_save_clean_csv(self) -> None:
        if self.df is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Temiz CSV Kaydet", "temiz_veri.csv", "CSV Dosyaları (*.csv)"
        )
        if not path:
            return
        try:
            self.df.to_csv(path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "Kaydedildi", f"Temiz veri seti kaydedildi:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", str(exc))

    # ---------------- Statistics Actions ----------------

    def _refresh_stat_selectors(self) -> None:
        if self.df is None:
            return
        desc = descriptive_stats(self.df)
        if not desc.empty:
            _fill_table(self.stat_desc_table, list(desc.columns), desc.values.tolist())
        else:
            _fill_table(self.stat_desc_table, ["Bilgi"], [["Sayısal sütun bulunamadı."]], stretch_all=True)
        self._sync_stat_selectors()
        corr = correlation_matrix(self.df)
        if not corr.empty:
            self.stat_chart.plot_heatmap(corr)
        else:
            self.stat_chart.show_message("Isı haritası için en az 2 sayısal sütun gereklidir.")

    def _sync_stat_selectors(self) -> None:
        if self.df is None:
            return
        num_cols, cat_cols = split_columns(self.df)
        ttype = self.cmb_test_type.currentData()
        self.cmb_stat_col1.blockSignals(True)
        self.cmb_stat_col2.blockSignals(True)
        self.cmb_stat_col1.clear()
        self.cmb_stat_col2.clear()

        if ttype == "normality":
            self.lbl_stat_col1.setText("Sayısal Sütun:")
            self.lbl_stat_col2.setVisible(False)
            self.cmb_stat_col2.setVisible(False)
            self.cmb_stat_col1.addItems(num_cols)
        elif ttype in ("two_group", "anova"):
            self.lbl_stat_col1.setText("Sayısal Sütun:")
            self.lbl_stat_col2.setText("Grup Sütunu:")
            self.lbl_stat_col2.setVisible(True)
            self.cmb_stat_col2.setVisible(True)
            self.cmb_stat_col1.addItems(num_cols)
            self.cmb_stat_col2.addItems(cat_cols)
        elif ttype == "chi_square":
            self.lbl_stat_col1.setText("Kategori 1:")
            self.lbl_stat_col2.setText("Kategori 2:")
            self.lbl_stat_col2.setVisible(True)
            self.cmb_stat_col2.setVisible(True)
            self.cmb_stat_col1.addItems(cat_cols)
            self.cmb_stat_col2.addItems(cat_cols)
            if len(cat_cols) > 1:
                self.cmb_stat_col2.setCurrentIndex(1)
        else:
            self.lbl_stat_col1.setText("Sayısal X:")
            self.lbl_stat_col2.setText("Sayısal Y:")
            self.lbl_stat_col2.setVisible(True)
            self.cmb_stat_col2.setVisible(True)
            self.cmb_stat_col1.addItems(num_cols)
            self.cmb_stat_col2.addItems(num_cols)
            if len(num_cols) > 1:
                self.cmb_stat_col2.setCurrentIndex(1)

        self.cmb_stat_col1.blockSignals(False)
        self.cmb_stat_col2.blockSignals(False)
        self.stat_guide_label.setText(STAT_TEST_GUIDES.get(ttype, ""))

    def _on_run_stat_test(self) -> None:
        if self.df is None:
            return
        ttype = self.cmb_test_type.currentData()
        c1 = self.cmb_stat_col1.currentText()
        c2 = self.cmb_stat_col2.currentText()
        try:
            if ttype == "normality":
                res = normality_test(self.df[c1], c1)
                self.stat_chart.plot_histogram_kde(self.df, c1)
            elif ttype == "two_group":
                res = two_group_test(self.df, c1, c2)
                self.stat_chart.plot_boxplot(self.df, c1, c2)
            elif ttype == "anova":
                res = anova_test(self.df, c1, c2)
                self.stat_chart.plot_boxplot(self.df, c1, c2)
            elif ttype == "chi_square":
                res = chi_square_test(self.df, c1, c2)
                self.stat_chart.plot_category_bar(self.df, c1, c2)
            else:
                res = correlation_analysis(self.df, c1, c2)
                self.stat_chart.plot_scatter(self.df, c1, c2)
        except Exception as exc:
            QMessageBox.warning(self, "Test Hatası", str(exc))
            return

        status_txt = "Anlamlı (p < 0.05)" if res.significant else "Anlamlı Değil (p ≥ 0.05)"
        self.stat_result_title.setText(f"{res.test_name} — {status_txt}")
        self.stat_result_metrics.setText(f"{res.statistic_label} = {res.statistic:.4f}   |   p-değeri = {res.p_value:.4g}")
        self.stat_result_secondary.setText(res.secondary_info)
        self.stat_result_interp.setText(res.interpretation)
        self.stat_done = True
        self._update_crisp_checklist()

    # ---------------- Visualization Actions ----------------

    def _refresh_viz_selectors(self) -> None:
        if self.df is None:
            return
        all_cols = list(self.df.columns)
        num_cols, cat_cols = split_columns(self.df)
        for combo in (self.cmb_viz_x, self.cmb_viz_y, self.cmb_viz_hue):
            combo.blockSignals(True)
            combo.clear()
        self.cmb_viz_x.addItems(num_cols + cat_cols)
        self.cmb_viz_y.addItems(num_cols)
        if len(num_cols) > 1:
            self.cmb_viz_y.setCurrentIndex(1)
        self.cmb_viz_hue.addItem("(Yok)", None)
        for c in cat_cols:
            if self.df[c].nunique(dropna=True) <= 12:
                self.cmb_viz_hue.addItem(c, c)
        for combo in (self.cmb_viz_x, self.cmb_viz_y, self.cmb_viz_hue):
            combo.blockSignals(False)
        self._render_viz_chart()

    def _render_viz_chart(self) -> None:
        if self.df is None:
            return
        vtype = self.cmb_viz_type.currentData()
        x = self.cmb_viz_x.currentText()
        y = self.cmb_viz_y.currentText()
        hue = self.cmb_viz_hue.currentData()

        self.cmb_viz_x.setEnabled(vtype != "heatmap")
        self.cmb_viz_y.setEnabled(vtype == "scatter")
        self.cmb_viz_hue.setEnabled(vtype in ("hist", "box", "scatter", "bar"))

        try:
            if vtype == "hist" and x:
                self.viz_chart.plot_histogram_kde(self.df, x, hue)
                s = pd.to_numeric(self.df[x], errors="coerce").dropna()
                if not s.empty:
                    self.viz_insight_label.setText(
                        f"<b>Histogram + KDE ({x}):</b> Ortalama = <b>{s.mean():.2f}</b> • Medyan = <b>{s.median():.2f}</b> • "
                        f"Std = <b>{s.std():.2f}</b> • Aralık: [{s.min():.2f}, {s.max():.2f}]."
                        + (f" Grup kırılımı: <b>{hue}</b>." if hue else "")
                    )
            elif vtype == "box" and x:
                self.viz_chart.plot_boxplot(self.df, x, hue)
                s = pd.to_numeric(self.df[x], errors="coerce").dropna()
                if not s.empty:
                    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                    iqr = q3 - q1
                    self.viz_insight_label.setText(
                        f"<b>Kutu Grafiği ({x}):</b> Q1 = <b>{q1:.2f}</b> • Medyan = <b>{s.median():.2f}</b> • "
                        f"Q3 = <b>{q3:.2f}</b> • IQR = <b>{iqr:.2f}</b>. Bıyıkların dışındaki noktalar olası aykırı değerleri gösterir."
                    )
            elif vtype == "scatter" and x and y:
                self.viz_chart.plot_scatter(self.df, x, y, hue)
                sx = pd.to_numeric(self.df[x], errors="coerce")
                sy = pd.to_numeric(self.df[y], errors="coerce")
                valid = pd.concat([sx, sy], axis=1).dropna()
                if len(valid) > 2:
                    r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
                    self.viz_insight_label.setText(
                        f"<b>Saçılım Grafiği ({x} vs {y}):</b> Pearson korelasyon katsayısı <b>r = {r:+.3f}</b> "
                        f"({len(valid):,} geçerli gözlem)."
                    )
            elif vtype == "bar" and x:
                self.viz_chart.plot_category_bar(self.df, x, hue)
                vc = self.df[x].astype(str).value_counts()
                if not vc.empty:
                    top_k, top_v = str(vc.index[0]), int(vc.iloc[0])
                    pct = 100.0 * top_v / max(1, len(self.df))
                    self.viz_insight_label.setText(
                        f"<b>Kategori Dağılımı ({x}):</b> Toplam <b>{len(vc)}</b> benzersiz kategori. "
                        f"En sık görülen: <b>{top_k}</b> ({_fmt_int(top_v)} kayıt, %{pct:.1f})."
                    )
            elif vtype == "heatmap":
                corr = correlation_matrix(self.df)
                self.viz_chart.plot_heatmap(corr)
                self.viz_insight_label.setText(
                    f"<b>Korelasyon Isı Haritası:</b> {corr.shape[0]} sayısal değişken arasındaki doğrusal ilişkiler "
                    "(+1'e yakın güçlü pozitif, -1'e yakın güçlü negatif ilişki)."
                )
        except Exception as exc:
            self.viz_chart.show_message(f"Grafik oluşturulamadı: {exc}")
            self.viz_insight_label.setText(f"Grafik yorumlanamadı: {exc}")

    def _on_save_viz_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Grafiği Kaydet", "grafik.png", "PNG Dosyası (*.png)")
        if not path:
            return
        try:
            self.viz_chart.save_png(path, dpi=180)
            QMessageBox.information(self, "Kaydedildi", f"Grafik başarıyla kaydedildi:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", str(exc))

    # ---------------- ML Actions ----------------

    def _refresh_ml_controls(self) -> None:
        if self.df is None:
            return
        self.cmb_ml_task.blockSignals(True)
        if self.current_spec is not None:
            idx = self.cmb_ml_task.findData(self.current_spec.task_type)
            if idx >= 0:
                self.cmb_ml_task.setCurrentIndex(idx)
        self.cmb_ml_task.blockSignals(False)

        self.cmb_ml_target.blockSignals(True)
        self.cmb_ml_target.clear()
        self.cmb_ml_target.addItems(list(self.df.columns))
        if self.current_spec and self.current_spec.default_target in self.df.columns:
            self.cmb_ml_target.setCurrentText(self.current_spec.default_target)
        elif len(self.df.columns) > 0:
            self.cmb_ml_target.setCurrentIndex(len(self.df.columns) - 1)
        self.cmb_ml_target.blockSignals(False)

        id_cols = set(detect_id_columns(self.df))
        default_target = self.current_spec.default_target if self.current_spec else None
        default_feats = set(self.current_spec.default_features) if self.current_spec else None
        self.lst_ml_features.clear()
        for col in self.df.columns:
            item = QListWidgetItem(col)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if default_feats is not None:
                checked = col in default_feats
            else:
                checked = col not in id_cols and col != default_target
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.lst_ml_features.addItem(item)

        self._on_ml_task_changed()
        self.ml_best_badge.setText("Model bekleniyor")
        self.ml_status.setText("Hazır")
        self.ml_insight_label.setText(
            "Model eğitildiğinde en iyi algoritmanın değerlendirme özeti ve önerisi burada görüntülenir."
        )
        self.btn_save_model_ml.setEnabled(False)
        self.btn_save_model_pred.setEnabled(False)
        self.ml_progress.setVisible(False)
        self.ml_metrics_table.setRowCount(0)
        for ch in (self.ml_chart_1, self.ml_chart_2, self.ml_chart_3, self.ml_chart_4):
            ch.show_message("Sonuçları görmek için 'Modelleri Eğit ve Karşılaştır' düğmesine tıklayın.")

    def _on_ml_task_changed(self) -> None:
        task = self.cmb_ml_task.currentData()
        is_cluster = task == "clustering"
        self.lbl_ml_target.setVisible(not is_cluster)
        self.cmb_ml_target.setVisible(not is_cluster)
        self.lbl_test_size.setVisible(not is_cluster)
        self.spin_test_size.setVisible(not is_cluster)
        self.lbl_n_estimators.setVisible(not is_cluster)
        self.spin_n_estimators.setVisible(not is_cluster)
        self.lbl_max_depth.setVisible(not is_cluster)
        self.spin_max_depth.setVisible(not is_cluster)
        self.chk_cv.setVisible(not is_cluster)
        self.lbl_cluster_k.setVisible(is_cluster)
        self.cmb_cluster_k.setVisible(is_cluster)

    def _set_all_features(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.lst_ml_features.count()):
            self.lst_ml_features.item(i).setCheckState(state)

    def _checked_features(self) -> list[str]:
        return [
            self.lst_ml_features.item(i).text()
            for i in range(self.lst_ml_features.count())
            if self.lst_ml_features.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _on_train_ml(self) -> None:
        if self.df is None:
            return
        task = self.cmb_ml_task.currentData()
        target = self.cmb_ml_target.currentText() if task != "clustering" else None
        feats = self._checked_features()
        if target and target in feats:
            feats.remove(target)
        if not feats:
            QMessageBox.warning(self, "Eksik Seçim", "Lütfen en az bir özellik sütunu işaretleyin.")
            return

        self.btn_train.setEnabled(False)
        self.ml_progress.setVisible(True)
        self.ml_status.setText("Modeller eğitiliyor ve çapraz doğrulama yapılıyor...")
        self.worker = MLWorker(
            df=self.df.copy(),
            task_type=task,
            target_col=target,
            feature_cols=feats,
            test_size=self.spin_test_size.value() / 100.0,
            cluster_k=self.cmb_cluster_k.currentData(),
            scaler=self.cmb_scaler.currentData(),
            n_estimators=self.spin_n_estimators.value(),
            max_depth=self.spin_max_depth.value(),
            cv_folds=5 if self.chk_cv.isChecked() else 0,
        )
        self.worker.finished_result.connect(self._on_ml_finished)
        self.worker.failed.connect(self._on_ml_failed)
        self.worker.start()

    def _on_ml_finished(self, result: MLResult | ClusteringResult) -> None:
        self.btn_train.setEnabled(True)
        self.ml_progress.setVisible(False)
        self.btn_save_model_ml.setEnabled(True)
        self.btn_save_model_pred.setEnabled(True)
        self.ml_result = result
        self.pred_done = False

        if isinstance(result, ClusteringResult):
            self.ml_best_badge.setText(f"k = {result.chosen_k}  |  Silhouette: {result.silhouette:.3f}")
            self.ml_status.setText(
                f"Kümeleme tamamlandı (Davies-Bouldin: {result.davies_bouldin:.3f}, Inertia: {result.inertia:.1f})."
            )
            sil_quality = (
                "güçlü ayrışma" if result.silhouette >= 0.50
                else ("orta-iyi ayrışma" if result.silhouette >= 0.35 else "zayıf/örtüşen ayrışma")
            )
            self.ml_insight_label.setText(
                f"<b>Kümeleme Özeti:</b> K-Means algoritması <b>k = {result.chosen_k}</b> küme ile en iyi "
                f"Silhouette skorunu (<b>{result.silhouette:.3f}</b> — {sil_quality}) elde etti. "
                f"PCA 2B eksenleri toplam varyansın <b>%{sum(result.pca_variance) * 100:.1f}</b>'ini açıklıyor."
            )
            _fill_table(
                self.ml_metrics_table,
                list(result.cluster_profile.columns),
                result.cluster_profile.values.tolist(),
            )
            self.ml_tabs.setTabText(0, "Elbow && Silhouette")
            self.ml_tabs.setTabText(1, "PCA 2B Kümeler")
            self.ml_tabs.setTabText(2, "Küme Dağılımı")
            self.ml_tabs.setTabText(3, "Küme Profilleri")
            self.ml_chart_1.plot_elbow_silhouette(
                result.k_values, result.inertias, result.silhouettes, result.chosen_k
            )
            self.ml_chart_2.plot_pca_clusters(result.pca_coords, result.labels, result.pca_variance)
            counts_df = pd.DataFrame({"Küme": [f"Küme {int(c)}" for c in result.labels]})
            self.ml_chart_3.plot_category_bar(counts_df, "Küme")
            num_cols = [c for c in result.cluster_profile.columns if c.startswith("Ort. ")]
            if len(num_cols) >= 2:
                norm_df = result.cluster_profile.set_index("Küme")[num_cols]
                self.ml_chart_4.plot_heatmap(norm_df.corr(), title="Küme Ortalamaları Korelasyonu")
            else:
                self.ml_chart_4.show_message("Küme profillerini yukarıdaki tablodan inceleyebilirsiniz.")
        else:
            self.ml_best_badge.setText(f"En İyi: {result.best_model_name}")
            self.ml_status.setText(
                f"Tamamlandı ({result.train_size} eğitim, {result.test_size} test kaydı)."
            )
            top_row = result.metrics_table.iloc[0]
            if result.task_type == "classification":
                acc = float(top_row.get("Accuracy", 0.0))
                f1 = float(top_row.get("F1", 0.0))
                auc = top_row.get("ROC-AUC", None)
                auc_txt = f" • ROC-AUC: <b>{float(auc):.3f}</b>" if auc is not None and not pd.isna(auc) else ""
                top_feat = result.feature_importances[0][0] if result.feature_importances else "—"
                self.ml_insight_label.setText(
                    f"<b>Değerlendirme Özeti:</b> <b>{result.best_model_name}</b> en yüksek performansı gösterdi "
                    f"(Accuracy: <b>%{acc * 100:.1f}</b> • F1: <b>{f1:.3f}</b>{auc_txt}). "
                    f"Kararda en belirleyici özellik: <b>{top_feat}</b>."
                )
            else:
                r2 = float(top_row.get("R²", 0.0))
                rmse = float(top_row.get("RMSE", 0.0))
                top_feat = result.feature_importances[0][0] if result.feature_importances else "—"
                self.ml_insight_label.setText(
                    f"<b>Değerlendirme Özeti:</b> <b>{result.best_model_name}</b> hedef varyansın "
                    f"<b>%{max(0.0, r2) * 100:.1f}</b>'ini açıklıyor (R² = <b>{r2:.3f}</b>, RMSE = <b>{rmse:,.2f}</b>). "
                    f"En etkili değişken: <b>{top_feat}</b>."
                )
            _fill_table(
                self.ml_metrics_table,
                list(result.metrics_table.columns),
                result.metrics_table.values.tolist(),
                stretch_all=False,
            )
            self.ml_metrics_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            for col_i in range(1, self.ml_metrics_table.columnCount()):
                self.ml_metrics_table.horizontalHeader().setSectionResizeMode(col_i, QHeaderView.ResizeMode.Stretch)
            self.ml_tabs.setTabText(0, "Model Karşılaştırma")
            self.ml_tabs.setTabText(3, "Özellik Önemi")
            self.ml_chart_1.plot_model_comparison(result.metrics_table, result.task_type)
            self.ml_chart_4.plot_feature_importance(result.feature_importances, result.best_model_name)
            if result.task_type == "classification":
                self.ml_tabs.setTabText(1, "Karışıklık Matrisi")
                self.ml_tabs.setTabText(2, "ROC Eğrileri")
                self.ml_chart_2.plot_confusion_matrix(
                    result.confusion, result.class_labels, result.best_model_name
                )
                self.ml_chart_3.plot_roc_curves(result.roc_curves)
            else:
                self.ml_tabs.setTabText(1, "Gerçek vs Tahmin")
                self.ml_tabs.setTabText(2, "Artık (Residual)")
                self.ml_chart_2.plot_actual_vs_pred(
                    result.y_test_sample, result.y_pred_sample, result.best_model_name
                )
                self.ml_chart_3.plot_residuals(
                    result.y_test_sample, result.y_pred_sample, result.best_model_name
                )

        self._rebuild_prediction_form()
        self._update_crisp_checklist()

    def _on_ml_failed(self, err: str) -> None:
        self.btn_train.setEnabled(True)
        self.ml_progress.setVisible(False)
        self.ml_status.setText(f"Hata: {err}")
        QMessageBox.warning(self, "Model Eğitimi Hatası", err)

    def _on_save_model(self) -> None:
        if self.ml_result is None:
            QMessageBox.information(self, "Bilgi", "Kaydetmek için önce bir model eğitin.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Eğitilen Modeli Kaydet", "verilab_model.joblib", "Joblib Model (*.joblib)"
        )
        if not path:
            return
        try:
            export_model_bundle(self.ml_result, path)
            QMessageBox.information(self, "Kaydedildi", f"Model başarıyla kaydedildi:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", str(exc))

    def _on_load_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Kayıtlı Model Yükle", str(Path.home()), "Joblib Model (*.joblib)"
        )
        if not path:
            return
        try:
            loaded = load_model_bundle(path)
        except Exception as exc:
            QMessageBox.critical(self, "Model Yükleme Hatası", str(exc))
            return
        self.ml_result = loaded
        self.pred_done = False
        self.btn_save_model_ml.setEnabled(True)
        self.btn_save_model_pred.setEnabled(True)
        self._rebuild_prediction_form()
        self._update_crisp_checklist()
        QMessageBox.information(self, "Model Yüklendi", f"Model canlı tahmine hazır:\n{Path(path).name}")

    def _figure_to_png_bytes(self, chart: MplChartWidget) -> bytes:
        buf = BytesIO()
        chart.figure.savefig(buf, format="png", dpi=140, facecolor=THEMES[self.theme_name]["chart_bg"])
        return buf.getvalue()

    def _on_export_html_report(self) -> None:
        if self.df is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "CRISP-DM HTML Raporu Kaydet", "crisp_dm_rapor.html", "HTML Dosyası (*.html)"
        )
        if not path:
            return
        try:
            prof = profile_dataframe(self.df)
            stat_df = descriptive_stats(self.df)
            steps = self._current_crisp_steps()
            charts: list[tuple[str, bytes]] = []
            if self.ml_result is not None:
                t0 = self.ml_tabs.tabText(0).replace("&&", "&")
                t1 = self.ml_tabs.tabText(1).replace("&&", "&")
                charts.append((t0, self._figure_to_png_bytes(self.ml_chart_1)))
                charts.append((t1, self._figure_to_png_bytes(self.ml_chart_2)))
                if not isinstance(self.ml_result, ClusteringResult) and self.ml_result.feature_importances:
                    charts.append(("Özellik Önemi", self._figure_to_png_bytes(self.ml_chart_4)))
            export_crisp_dm_html(
                path=path,
                dataset_name=self.current_name,
                df=self.df,
                profile=prof,
                preprocess_report=self.last_report,
                stat_summary=stat_df,
                ml_result=self.ml_result,
                crisp_steps=steps,
                charts_png_bytes=charts,
                business_goal=self.current_spec.business_goal if self.current_spec else "",
            )
            QMessageBox.information(self, "Rapor Oluşturuldu", f"HTML raporu kaydedildi:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Rapor Hatası", str(exc))

    def _current_crisp_steps(self) -> list[tuple[str, bool]]:
        return [
            ("1. İşi Anlama (Business Understanding)", self.df is not None),
            ("2. Veriyi Anlama (Data Understanding / EDA)", self.df is not None),
            ("3. Veriyi Hazırlama (Data Preparation)", self.last_report is not None),
            ("4. İstatistik & Görsel Keşif", self.stat_done or self.viz_done),
            ("5. Modelleme & Değerlendirme (ML)", self.ml_result is not None),
            ("6. Kullanıma Alma (Canlı Tahmin)", self.pred_done),
        ]

    # ---------------- Live Prediction & CRISP-DM ----------------

    def _rebuild_prediction_form(self) -> None:
        while self.pred_form_grid.count():
            item = self.pred_form_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.pred_inputs.clear()
        self._clear_prob_bars()

        if self.ml_result is None:
            self.pred_hint.setText("Önce '5. Makine Öğrenmesi' sekmesinden bir model eğitin.")
            self.btn_predict.setEnabled(False)
            self.pred_result_val.setText("—")
            self.pred_result_sub.setText("Model eğitildikten sonra canlı sonuç burada görüntülenir.")
            self.pred_risk_badge.setText("Bekleniyor")
            self.pred_risk_badge.setObjectName("badgeAccent")
            self.pred_risk_badge.style().unpolish(self.pred_risk_badge)
            self.pred_risk_badge.style().polish(self.pred_risk_badge)
            self.pred_action_text.setText(
                "Tahmin çalıştırıldığında bu kayıt için risk seviyesi, istatistiksel kıyaslama ve "
                "önerilen iş aksiyonu burada otomatik olarak oluşturulur."
            )
            return

        if isinstance(self.ml_result, ClusteringResult):
            self.pred_hint.setText(
                f"Aktif Model: K-Means (k={self.ml_result.chosen_k}, Silhouette={self.ml_result.silhouette:.3f}). "
                "Değerleri düzenleyip 'Tahmin Et'e basın."
            )
        else:
            self.pred_hint.setText(
                f"Aktif Model: {self.ml_result.best_model_name} • Hedef: {self.ml_result.target_col}. "
                "Varsayılan değerler medyan/mod olarak doldurulmuştur."
            )

        for idx, fm in enumerate(self.ml_result.feature_meta):
            row = idx // 2
            col_offset = (idx % 2) * 2
            lbl = QLabel(fm.name)
            if fm.kind == "numeric":
                spin = QDoubleSpinBox()
                spin.setDecimals(3)
                span_min = min(-1e9, (fm.min_val or 0.0) * 2 - 100)
                span_max = max(1e9, (fm.max_val or 100.0) * 2 + 100)
                spin.setRange(span_min, span_max)
                spin.setValue(float(fm.default_value))
                widget = spin
            else:
                cmb = QComboBox()
                cmb.addItems(fm.categories)
                if str(fm.default_value) in fm.categories:
                    cmb.setCurrentText(str(fm.default_value))
                widget = cmb
            self.pred_form_grid.addWidget(lbl, row, col_offset)
            self.pred_form_grid.addWidget(widget, row, col_offset + 1)
            self.pred_inputs[fm.name] = widget

        self.btn_predict.setEnabled(True)

    def _clear_prob_bars(self) -> None:
        while self.pred_prob_box.count():
            item = self.pred_prob_box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _on_run_prediction(self) -> None:
        if self.ml_result is None:
            return
        values: dict[str, object] = {}
        for name, widget in self.pred_inputs.items():
            if isinstance(widget, QDoubleSpinBox):
                values[name] = widget.value()
            elif isinstance(widget, QComboBox):
                values[name] = widget.currentText()
        try:
            out = predict_single(self.ml_result, values)
        except Exception as exc:
            QMessageBox.warning(self, "Tahmin Hatası", str(exc))
            return

        self._clear_prob_bars()
        if out["task_type"] == "classification":
            self.pred_result_val.setText(f"Tahmin: {out['label']}")
            self.pred_result_sub.setText(f"Model: {self.ml_result.best_model_name} • Sınıf Olasılıkları:")
            probs_sorted = sorted(out["probabilities"].items(), key=lambda x: x[1], reverse=True)
            for cls_name, pct in probs_sorted:
                lbl = QLabel(f"{cls_name}: %{pct:.1f}")
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setValue(int(round(pct)))
                self.pred_prob_box.addWidget(lbl)
                self.pred_prob_box.addWidget(bar)

            # Decision & Business Action recommendation
            pos_pct = out["probabilities"].get("Yes", out["probabilities"].get("1", probs_sorted[0][1]))
            is_churn = self.ml_result.target_col.lower() == "churn"
            if is_churn:
                if pos_pct >= 60.0:
                    badge_txt, badge_style = "Yüksek Kayıp Riski", "badgeDanger"
                    action_html = (
                        f"<b>Acil Elde Tutma Aksiyonu (Churn Olasılığı %{pos_pct:.1f}):</b> "
                        "Müşteri abonelik iptaline çok yakın. 12/24 aylık indirimli sözleşme teklifi, "
                        "ek internet/güvenlik paketi ve proaktif müşteri temsilcisi araması önerilir."
                    )
                elif pos_pct >= 35.0:
                    badge_txt, badge_style = "Orta Risk — İzleme", "badgeWarning"
                    action_html = (
                        f"<b>Önleyici Sadakat Aksiyonu (Churn Olasılığı %{pos_pct:.1f}):</b> "
                        "Müşteri kararsız bölgede. Aylık sözleşmeden yıllık plana geçiş teşviki ve "
                        "otomatik ödeme indirimi ile bağlılık güçlendirilmelidir."
                    )
                else:
                    badge_txt, badge_style = "Düşük Risk — Sadık", "badgeSuccess"
                    action_html = (
                        f"<b>Sadakat & Çapraz Satış (Churn Olasılığı %{pos_pct:.1f}):</b> "
                        "Müşteri profili stabil görünüyor. Mevcut memnuniyeti korumak için sadakat "
                        "puanı veya üst paket (upsell) fırsatları değerlendirilebilir."
                    )
            else:
                top_cls, top_p = probs_sorted[0]
                badge_txt = f"Güven: %{top_p:.1f}"
                badge_style = "badgeSuccess" if top_p >= 70.0 else "badgeWarning"
                action_html = (
                    f"<b>Karar Özeti:</b> Model <b>{top_cls}</b> sınıfını <b>%{top_p:.1f}</b> güvenle tahmin etti. "
                    + ("Yüksek güven seviyesi doğrudan karar desteği için uygundur."
                       if top_p >= 70.0 else "Sınıf olasılıkları birbirine yakın; ek uzman incelemesi önerilir.")
                )
            self.pred_risk_badge.setText(badge_txt)
            self.pred_risk_badge.setObjectName(badge_style)
            self.pred_action_text.setText(action_html)

        elif out["task_type"] == "regression":
            val = float(out["value"])
            self.pred_result_val.setText(f"{val:,.2f}".replace(",", " ").replace(".", ","))
            self.pred_result_sub.setText(
                f"Hedef '{self.ml_result.target_col}' için {self.ml_result.best_model_name} tahmini."
            )
            if self.df is not None and self.ml_result.target_col in self.df.columns:
                target_s = pd.to_numeric(self.df[self.ml_result.target_col], errors="coerce").dropna()
                mean_v = float(target_s.mean())
                med_v = float(target_s.median())
                pct_rank = float((target_s <= val).mean() * 100.0)
                diff_pct = ((val - mean_v) / mean_v * 100.0) if mean_v != 0 else 0.0
                if pct_rank >= 75:
                    badge_txt, badge_style = f"Üst Dilim (%{pct_rank:.0f})", "badgeSuccess"
                elif pct_rank >= 30:
                    badge_txt, badge_style = f"Orta Segment (%{pct_rank:.0f})", "badgeAccent"
                else:
                    badge_txt, badge_style = f"Alt Dilim (%{pct_rank:.0f})", "badgeWarning"
                self.pred_risk_badge.setText(badge_txt)
                self.pred_risk_badge.setObjectName(badge_style)
                self.pred_action_text.setText(
                    f"<b>Piyasa Kıyaslaması:</b> Tahmin edilen değer veri seti ortalamasının "
                    f"(<b>{mean_v:,.1f}</b>) <b>{diff_pct:+.1f}%</b> kadar "
                    f"{'üzerinde' if diff_pct >= 0 else 'altında'} ve medyanın (<b>{med_v:,.1f}</b>) "
                    f"yaklaşık <b>%{pct_rank:.0f}</b> yüzdelik diliminde yer alıyor."
                )
        else:
            self.pred_result_val.setText(out["label"])
            prof = out.get("profile", {})
            lines = [f"{k}: {v}" for k, v in prof.items() if k != "Küme"]
            self.pred_result_sub.setText("Seçilen müşterinin atandığı segment profili:\n" + "\n".join(lines))
            self.pred_risk_badge.setText(out["label"])
            self.pred_risk_badge.setObjectName("badgeGold")
            self.pred_action_text.setText(
                f"<b>Segmentasyon Önerisi:</b> Bu kayıt <b>{out['label']}</b> profiline en yakın merkeze atandı. "
                "Segmentin ortalama gelir/harcama özelliklerine göre özel kampanya, sadakat indirimi "
                "veya hedef kitle mesajı kurgulanabilir."
            )

        self.pred_risk_badge.style().unpolish(self.pred_risk_badge)
        self.pred_risk_badge.style().polish(self.pred_risk_badge)
        self.pred_done = True
        self._update_crisp_checklist()

    def _update_crisp_checklist(self) -> None:
        steps = self._current_crisp_steps()
        done_count = sum(1 for _, ok in steps if ok)
        self.crisp_progress.setValue(done_count)
        self.crisp_progress.setFormat(f"{done_count} / 6 Aşama Tamamlandı")
        self.side_prog_lbl.setText(f"CRISP-DM İlerlemesi: {done_count} / 6")
        self.side_prog_bar.setValue(done_count)

        step_details = [
            f"Aktif veri seti ve iş problemi tanımlandı ({self.current_name}).",
            "Veri kalitesi skoru, sütun profili ve otomatik içgörüler çıkarıldı.",
            "Eksik/gizli boşluk, duplike ve aykırı değer temizliği tamamlandı." if self.last_report else "Henüz ön işleme uygulanmadı (2. sekme).",
            "Hipotez testleri ve görsel dağılım keşfi gerçekleştirildi." if (self.stat_done or self.viz_done) else "İstatistik veya görselleştirme sekmesi bekleniyor.",
            (f"En iyi model hazır ({self.ml_result.best_model_name})." if isinstance(self.ml_result, MLResult)
             else (f"K-Means kümeleme tamamlandı (k={self.ml_result.chosen_k})." if isinstance(self.ml_result, ClusteringResult)
                   else "Model eğitimi henüz çalıştırılmadı (5. sekme).")),
            "Canlı tekil tahmin ve iş aksiyonu önerisi üretildi." if self.pred_done else "Canlı tahmin çalıştırılması bekleniyor.",
        ]
        html_lines = [
            f"<span style='color:{'#10b981' if ok else '#94a3b8'}; font-weight:700;'>"
            f"{'[OK]' if ok else '[--]'}</span>  <b>{title}</b> "
            f"<span style='color:#64748b;'>— {detail}</span>"
            for (title, ok), detail in zip(steps, step_details)
        ]
        self.crisp_list.setText("<br>".join(html_lines))
