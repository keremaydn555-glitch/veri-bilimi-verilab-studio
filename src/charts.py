"""Matplotlib QtAgg chart widget with Dark Studio & Clean Light theme support."""

from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from scipy import stats

from src.preprocessing import effective_missing_series
from src.theme import THEMES


class MplChartWidget(QWidget):
    def __init__(self, width: float = 6.0, height: float = 3.6, dpi: int = 100, parent=None):
        super().__init__(parent)
        self._palette = THEMES["dark"]
        self.figure = Figure(figsize=(width, height), dpi=dpi, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self._last_draw = None
        self.apply_theme(self._palette)

    def _colors(self) -> list[str]:
        return self._palette["chart_palette"].split(",")

    def apply_theme(self, palette: dict[str, str]) -> None:
        self._palette = palette
        self.figure.patch.set_facecolor(palette["chart_bg"])
        self.canvas.setStyleSheet(f"background-color: {palette['chart_bg']}; border: none;")
        if self._last_draw is not None:
            fn, args, kwargs = self._last_draw
            fn(*args, **kwargs)
        else:
            self.canvas.draw_idle()

    def _remember(self, fn, *args, **kwargs):
        self._last_draw = (fn, args, kwargs)

    def _style_ax(self, ax, title: str = "", xlabel: str = "", ylabel: str = "", grid_axis: str = "both"):
        p = self._palette
        ax.set_facecolor(p["chart_bg"])
        ax.tick_params(colors=p["chart_fg"], labelsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color(p["chart_grid"])
        if grid_axis:
            ax.grid(True, axis=grid_axis, color=p["chart_grid"], linestyle="--", linewidth=0.7, alpha=0.65)
            ax.set_axisbelow(True)
        if title:
            ax.set_title(title, color=p["text"], fontsize=11, fontweight="bold", pad=10)
        if xlabel:
            ax.set_xlabel(xlabel, color=p["chart_fg"], fontsize=9.5, labelpad=6)
        if ylabel:
            ax.set_ylabel(ylabel, color=p["chart_fg"], fontsize=9.5, labelpad=6)

    def _finalize(self):
        self.canvas.draw_idle()

    def show_message(self, message: str) -> None:
        self._remember(self.show_message, message)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(self._palette["chart_bg"])
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            color=self._palette["text_muted"],
            fontsize=11,
            wrap=True,
        )
        self._finalize()

    def save_png(self, path: str, dpi: int = 160) -> None:
        self.figure.savefig(path, dpi=dpi, facecolor=self._palette["chart_bg"], bbox_inches="tight")

    # ---------------- EDA / Preprocessing ----------------

    def plot_missing_bars(self, df: pd.DataFrame, title: str = "Sütun Bazında Eksik / Gizli Boşluk Sayısı") -> None:
        self._remember(self.plot_missing_bars, df, title)
        self.figure.clear()
        miss = effective_missing_series(df)
        miss = miss[miss > 0].sort_values(ascending=True)
        if miss.empty:
            self.show_message("Harika! Bu veri setinde eksik veya gizli boşluklu hücre bulunmuyor.")
            self._remember(self.plot_missing_bars, df, title)
            return
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        bars = ax.barh(miss.index.astype(str), miss.values, color=colors[1], height=0.6)
        for bar, val in zip(bars, miss.values):
            ax.text(
                val + max(miss.values) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{int(val)}",
                va="center",
                color=self._palette["text"],
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xlim(0, max(miss.values) * 1.18)
        self._style_ax(ax, title=title, xlabel="Eksik Kayıt Sayısı", grid_axis="x")
        self._finalize()

    # ---------------- Statistics & Visualization ----------------

    def plot_histogram_kde(self, df: pd.DataFrame, col: str, hue: str | None = None) -> None:
        self._remember(self.plot_histogram_kde, df, col, hue)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        if hue and hue in df.columns and hue != col:
            top_groups = df[hue].dropna().astype(str).value_counts().index.tolist()[:5]
            for i, grp in enumerate(top_groups):
                vals = pd.to_numeric(df.loc[df[hue].astype(str) == grp, col], errors="coerce").dropna()
                if len(vals) < 2:
                    continue
                ax.hist(vals, bins=24, alpha=0.45, density=True, label=grp, color=colors[i % len(colors)])
                if vals.nunique() > 3:
                    xs = np.linspace(vals.min(), vals.max(), 120)
                    kde = stats.gaussian_kde(vals)
                    ax.plot(xs, kde(xs), color=colors[i % len(colors)], linewidth=1.8)
            leg = ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5)
            if leg:
                leg.set_title(hue, prop={"size": 8.5, "weight": "bold"})
                leg.get_title().set_color(self._palette["text"])
            title = f"{col} Dağılımı ({hue} kırılımı)"
        else:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) < 2:
                self.show_message(f"'{col}' için yeterli sayısal veri bulunamadı.")
                return
            ax.hist(vals, bins=28, alpha=0.72, density=True, color=colors[0], edgecolor=self._palette["chart_bg"])
            if vals.nunique() > 3:
                xs = np.linspace(vals.min(), vals.max(), 150)
                kde = stats.gaussian_kde(vals)
                ax.plot(xs, kde(xs), color=colors[1], linewidth=2.2, label="KDE")
            ax.axvline(vals.mean(), color=colors[2], linestyle="--", linewidth=1.6, label=f"Ort: {vals.mean():.2f}")
            ax.axvline(vals.median(), color=colors[3], linestyle=":", linewidth=1.8, label=f"Med: {vals.median():.2f}")
            ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5)
            title = f"{col} Histogram ve Yoğunluk (KDE)"
        self._style_ax(ax, title=title, xlabel=col, ylabel="Yoğunluk", grid_axis="y")
        self._finalize()

    def plot_boxplot(self, df: pd.DataFrame, col: str, group_col: str | None = None) -> None:
        self._remember(self.plot_boxplot, df, col, group_col)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        if group_col and group_col in df.columns and group_col != col:
            top_groups = df[group_col].dropna().astype(str).value_counts().index.tolist()[:8]
            data = []
            labels = []
            for grp in top_groups:
                vals = pd.to_numeric(df.loc[df[group_col].astype(str) == grp, col], errors="coerce").dropna()
                if len(vals) > 0:
                    data.append(vals.to_numpy())
                    labels.append(grp[:16])
            if not data:
                self.show_message("Kutu grafiği için geçerli veri bulunamadı.")
                return
            bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55)
            for i, box in enumerate(bp["boxes"]):
                box.set(facecolor=colors[i % len(colors)], alpha=0.65, edgecolor=self._palette["chart_fg"])
            for elem in ("whiskers", "caps", "medians"):
                for line in bp[elem]:
                    line.set_color(self._palette["text"])
            if len(labels) > 4:
                ax.tick_params(axis="x", rotation=20)
            title = f"{col} Kutu Grafiği ({group_col} grupları)"
            xlabel = group_col
        else:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) == 0:
                self.show_message("Kutu grafiği için geçerli sayısal veri bulunamadı.")
                return
            bp = ax.boxplot([vals.to_numpy()], tick_labels=[col], patch_artist=True, widths=0.4)
            bp["boxes"][0].set(facecolor=colors[0], alpha=0.65, edgecolor=self._palette["chart_fg"])
            for elem in ("whiskers", "caps", "medians"):
                for line in bp[elem]:
                    line.set_color(self._palette["text"])
            title = f"{col} Kutu Grafiği (Aykırı Değer Analizi)"
            xlabel = ""
        self._style_ax(ax, title=title, xlabel=xlabel, ylabel=col, grid_axis="y")
        self._finalize()

    def plot_scatter(self, df: pd.DataFrame, x_col: str, y_col: str, hue: str | None = None) -> None:
        self._remember(self.plot_scatter, df, x_col, y_col, hue)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        work = df.copy()
        if len(work) > 2500:
            work = work.sample(n=2500, random_state=42)
        work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
        work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
        work = work.dropna(subset=[x_col, y_col])
        if work.empty:
            self.show_message("Saçılım grafiği için eşleşen sayısal veri bulunamadı.")
            return
        if hue and hue in work.columns and hue not in (x_col, y_col):
            top_groups = work[hue].dropna().astype(str).value_counts().index.tolist()[:6]
            for i, grp in enumerate(top_groups):
                sub = work[work[hue].astype(str) == grp]
                ax.scatter(
                    sub[x_col],
                    sub[y_col],
                    alpha=0.65,
                    s=24,
                    color=colors[i % len(colors)],
                    label=grp[:18],
                    edgecolors="none",
                )
            leg = ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5)
            if leg:
                leg.set_title(hue, prop={"size": 8.5, "weight": "bold"})
                leg.get_title().set_color(self._palette["text"])
            title = f"{x_col} vs {y_col} ({hue})"
        else:
            ax.scatter(work[x_col], work[y_col], alpha=0.6, s=22, color=colors[0], edgecolors="none")
            title = f"{x_col} vs {y_col}"
        self._style_ax(ax, title=title, xlabel=x_col, ylabel=y_col)
        self._finalize()

    def plot_category_bar(self, df: pd.DataFrame, col: str, hue: str | None = None) -> None:
        self._remember(self.plot_category_bar, df, col, hue)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        if hue and hue in df.columns and hue != col:
            top_cats = df[col].dropna().astype(str).value_counts().index.tolist()[:8]
            top_hues = df[hue].dropna().astype(str).value_counts().index.tolist()[:4]
            sub = df[df[col].astype(str).isin(top_cats) & df[hue].astype(str).isin(top_hues)]
            ct = pd.crosstab(sub[col].astype(str), sub[hue].astype(str))
            x = np.arange(len(ct.index))
            width = 0.78 / max(1, len(ct.columns))
            for i, hval in enumerate(ct.columns):
                ax.bar(
                    x + (i - (len(ct.columns) - 1) / 2) * width,
                    ct[hval].values,
                    width=width,
                    label=str(hval)[:16],
                    color=colors[i % len(colors)],
                )
            ax.set_xticks(x)
            ax.set_xticklabels([s[:14] for s in ct.index], rotation=18 if len(ct.index) > 4 else 0)
            ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5, title=hue)
            title = f"{col} Frekansları ({hue} kırılımı)"
        else:
            vc = df[col].dropna().astype(str).value_counts().head(10)
            if vc.empty:
                self.show_message("Çubuk grafik için veri bulunamadı.")
                return
            bars = ax.bar(range(len(vc)), vc.values, color=colors[0], width=0.62)
            ax.set_xticks(range(len(vc)))
            ax.set_xticklabels([s[:14] for s in vc.index], rotation=18 if len(vc) > 4 else 0)
            for bar, val in zip(bars, vc.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max(vc.values) * 0.02,
                    f"{int(val)}",
                    ha="center",
                    color=self._palette["text"],
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax.set_ylim(0, max(vc.values) * 1.15)
            title = f"{col} Kategori Dağılımı"
        self._style_ax(ax, title=title, xlabel=col, ylabel="Kayıt Sayısı", grid_axis="y")
        self._finalize()

    def plot_heatmap(self, corr: pd.DataFrame, title: str = "Sayısal Değişkenler Korelasyon Isı Haritası") -> None:
        self._remember(self.plot_heatmap, corr, title)
        self.figure.clear()
        if corr.empty or corr.shape[0] < 2:
            self.show_message("Isı haritası için en az 2 sayısal sütun gereklidir.")
            return
        ax = self.figure.add_subplot(111)
        data = corr.to_numpy(dtype=float)
        im = ax.imshow(data, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        labels = [str(c)[:14] for c in corr.columns]
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=28, ha="right", color=self._palette["chart_fg"], fontsize=8.5)
        ax.set_yticklabels(labels, color=self._palette["chart_fg"], fontsize=8.5)
        if len(labels) <= 12:
            for i in range(len(labels)):
                for j in range(len(labels)):
                    v = data[i, j]
                    txt_color = "#0f172a" if abs(v) < 0.55 else "#ffffff"
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")
        cbar = self.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.ax.tick_params(colors=self._palette["chart_fg"], labelsize=8)
        ax.set_title(title, color=self._palette["text"], fontsize=11, fontweight="bold", pad=10)
        self._finalize()

    # ---------------- ML Evaluation Charts ----------------

    def plot_model_comparison(self, metrics_df: pd.DataFrame, task_type: str) -> None:
        self._remember(self.plot_model_comparison, metrics_df, task_type)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        models = metrics_df["Model"].tolist()
        if task_type == "classification":
            cols = [c for c in ("Accuracy", "F1", "ROC-AUC") if c in metrics_df.columns and metrics_df[c].notna().any()]
            ylabel = "Skor (0 - 1)"
            ylim = (0.0, 1.12)
            title = "Sınıflandırma Modelleri Karşılaştırması"
        else:
            cols = ["R2"]
            ylabel = "R² Skoru"
            min_r2 = float(metrics_df["R2"].min())
            ylim = (min(0.0, min_r2 - 0.1), 1.08)
            title = "Regresyon Modelleri R² Karşılaştırması"

        x = np.arange(len(models))
        width = 0.72 / max(1, len(cols))
        for i, c in enumerate(cols):
            vals = metrics_df[c].fillna(0).to_numpy(dtype=float)
            bars = ax.bar(x + (i - (len(cols) - 1) / 2) * width, vals, width=width, label=c, color=colors[i % len(colors)])
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.02 if v >= 0 else v - 0.06,
                    f"{v:.3f}",
                    ha="center",
                    color=self._palette["text"],
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(*ylim)
        if len(cols) > 1:
            ax.legend(
                frameon=False,
                labelcolor=self._palette["chart_fg"],
                fontsize=8.8,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.0),
                ncol=len(cols),
            )
            ax.set_title(title, color=self._palette["text"], fontsize=11, fontweight="bold", pad=26)
            self._style_ax(ax, ylabel=ylabel, grid_axis="y")
        else:
            self._style_ax(ax, title=title, ylabel=ylabel, grid_axis="y")
        self._finalize()

    def plot_confusion_matrix(self, cm: np.ndarray, class_labels: list[str], model_name: str) -> None:
        self._remember(self.plot_confusion_matrix, cm, class_labels, model_name)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ticks = range(len(class_labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_labels, color=self._palette["chart_fg"], fontsize=9.5)
        ax.set_yticklabels(class_labels, color=self._palette["chart_fg"], fontsize=9.5)
        max_v = max(1, int(cm.max()))
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                pct = (val / max(1, int(cm[i].sum()))) * 100.0
                txt_color = "#ffffff" if val > max_v * 0.55 else "#0f172a"
                ax.text(j, i, f"{val}\n(%{pct:.1f})", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
        cbar = self.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.ax.tick_params(colors=self._palette["chart_fg"], labelsize=8)
        ax.set_xlabel("Tahmin Edilen Sınıf", color=self._palette["chart_fg"], fontsize=9.5)
        ax.set_ylabel("Gerçek Sınıf", color=self._palette["chart_fg"], fontsize=9.5)
        ax.set_title(f"Karışıklık Matrisi — {model_name}", color=self._palette["text"], fontsize=11, fontweight="bold", pad=10)
        self._finalize()

    def plot_roc_curves(self, roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> None:
        self._remember(self.plot_roc_curves, roc_curves)
        self.figure.clear()
        if not roc_curves:
            self.show_message("ROC eğrisi yalnızca ikili (binary) sınıflandırma görevleri için çizilir.")
            return
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        for i, (name, (fpr, tpr, auc_val)) in enumerate(roc_curves.items()):
            ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2.2, label=f"{name} (AUC = {auc_val:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color=self._palette["text_subtle"], linewidth=1.2, label="Rastgele (0.500)")
        ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5, loc="lower right")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        self._style_ax(ax, title="ROC Eğrileri Karşılaştırması", xlabel="Yanlış Pozitif Oranı (FPR)", ylabel="Doğru Pozitif Oranı (TPR)")
        self._finalize()

    def plot_feature_importance(self, importances: list[tuple[str, float]], model_name: str) -> None:
        self._remember(self.plot_feature_importance, importances, model_name)
        self.figure.clear()
        if not importances:
            self.show_message("Bu model için özellik önem derecesi hesaplanamadı.")
            return
        ax = self.figure.add_subplot(111)
        items = list(reversed(importances))
        names = [p[0][:24] for p in items]
        vals = [p[1] for p in items]
        bars = ax.barh(names, vals, color=self._colors()[0], height=0.62)
        max_v = max(vals) if vals else 1.0
        for bar, v in zip(bars, vals):
            ax.text(v + max_v * 0.02, bar.get_y() + bar.get_height() / 2, f"%{v:.1f}", va="center", color=self._palette["text"], fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, max_v * 1.22)
        self._style_ax(ax, title=f"En Önemli Özellikler — {model_name}", xlabel="Görece Önem (%)", grid_axis="x")
        self._finalize()

    def plot_actual_vs_pred(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        self._remember(self.plot_actual_vs_pred, y_true, y_pred, model_name)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        ax.scatter(y_true, y_pred, alpha=0.5, s=18, color=colors[0], edgecolors="none")
        mn = float(min(np.min(y_true), np.min(y_pred)))
        mx = float(max(np.max(y_true), np.max(y_pred)))
        ax.plot([mn, mx], [mn, mx], linestyle="--", color=colors[1], linewidth=2.0, label="İdeal Doğru (y = x)")
        ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5)
        self._style_ax(ax, title=f"Gerçek vs Tahmin — {model_name}", xlabel="Gerçek Değer", ylabel="Tahmin Edilen Değer")
        self._finalize()

    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        self._remember(self.plot_residuals, y_true, y_pred, model_name)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        res = y_true - y_pred
        colors = self._colors()
        ax.scatter(y_pred, res, alpha=0.5, s=18, color=colors[2], edgecolors="none")
        ax.axhline(0.0, linestyle="--", color=colors[1], linewidth=1.8)
        self._style_ax(ax, title=f"Artık (Residual) Grafiği — {model_name}", xlabel="Tahmin Edilen Değer", ylabel="Hata (Gerçek − Tahmin)")
        self._finalize()

    def plot_elbow_silhouette(self, k_values: list[int], inertias: list[float], silhouettes: list[float], chosen_k: int) -> None:
        self._remember(self.plot_elbow_silhouette, k_values, inertias, silhouettes, chosen_k)
        self.figure.clear()
        colors = self._colors()
        ax1 = self.figure.add_subplot(121)
        ax1.plot(k_values, inertias, marker="o", color=colors[0], linewidth=2.2)
        ax1.axvline(chosen_k, linestyle="--", color=colors[1], linewidth=1.5, label=f"Seçilen k={chosen_k}")
        ax1.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8)
        self._style_ax(ax1, title="Dirsek (Elbow) Yöntemi", xlabel="Küme Sayısı (k)", ylabel="Atalet (Inertia)")

        ax2 = self.figure.add_subplot(122)
        ax2.plot(k_values, silhouettes, marker="s", color=colors[2], linewidth=2.2)
        ax2.axvline(chosen_k, linestyle="--", color=colors[1], linewidth=1.5, label=f"Seçilen k={chosen_k}")
        ax2.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8)
        self._style_ax(ax2, title="Silhouette Skoru", xlabel="Küme Sayısı (k)", ylabel="Silhouette")
        self._finalize()

    def plot_pca_clusters(self, coords: np.ndarray, labels: np.ndarray, var_ratio: tuple[float, float]) -> None:
        self._remember(self.plot_pca_clusters, coords, labels, var_ratio)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        colors = self._colors()
        for i, cid in enumerate(sorted(np.unique(labels))):
            mask = labels == cid
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                alpha=0.72,
                s=30,
                color=colors[i % len(colors)],
                label=f"Küme {int(cid)} (n={int(mask.sum())})",
                edgecolors="none",
            )
        ax.legend(frameon=False, labelcolor=self._palette["chart_fg"], fontsize=8.5)
        self._style_ax(
            ax,
            title="PCA 2B Küme Projeksiyonu",
            xlabel=f"PCA 1 (%{var_ratio[0]:.1f} varyans)",
            ylabel=f"PCA 2 (%{var_ratio[1]:.1f} varyans)",
        )
        self._finalize()
