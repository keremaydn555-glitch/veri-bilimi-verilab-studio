"""Self-contained HTML5 CRISP-DM report generator for VeriLab Studio."""

from __future__ import annotations

import base64
from datetime import datetime
import html
from pathlib import Path
import pandas as pd

from src.ml_engine import ClusteringResult, MLResult
from src.preprocessing import DataProfile, PreprocessReport


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "<p class='muted'>Tablo verisi bulunmuyor.</p>"
    head = df.head(max_rows)
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in head.columns)
    rows_html = []
    for row in head.itertuples(index=False, name=None):
        tds = []
        for val in row:
            if val is None or (isinstance(val, float) and pd.isna(val)):
                txt = "—"
            elif isinstance(val, float):
                txt = f"{val:.4g}"
            else:
                txt = str(val)
            tds.append(f"<td>{html.escape(txt)}</td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"


def export_crisp_dm_html(
    path: str | Path,
    dataset_name: str,
    df: pd.DataFrame,
    profile: DataProfile,
    preprocess_report: PreprocessReport | None,
    stat_summary: pd.DataFrame | None,
    ml_result: MLResult | ClusteringResult | None,
    crisp_steps: list[tuple[str, bool]],
    charts_png_bytes: list[tuple[str, bytes]] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")

    # Preprocessing section
    if preprocess_report is not None:
        logs_li = "".join(f"<li>{html.escape(line)}</li>" for line in preprocess_report.logs)
        prep_html = f"""
        <div class="card">
          <h2>Veri Ön İşleme Günlüğü</h2>
          <p class="muted">
            Satır: <b>{preprocess_report.rows_before}</b> → <b>{preprocess_report.rows_after}</b> |
            Efektif Eksik: <b>{preprocess_report.effective_missing_before}</b> → <b>{preprocess_report.missing_after}</b> |
            Doldurulan: <b>{preprocess_report.values_imputed}</b> |
            Aykırı: <b>{preprocess_report.outliers_affected}</b>
          </p>
          <ul>{logs_li}</ul>
        </div>
        """
    else:
        prep_html = """
        <div class="card">
          <h2>Veri Ön İşleme Günlüğü</h2>
          <p class="muted">Bu raporda henüz ön işleme adımı uygulanmamış ham veri kullanıldı.</p>
        </div>
        """

    # Statistics section
    stats_html = f"""
    <div class="card">
      <h2>Betimsel İstatistik Özeti</h2>
      {_df_to_html_table(stat_summary if stat_summary is not None else pd.DataFrame())}
    </div>
    """

    # ML section
    if ml_result is None:
        ml_html = """
        <div class="card">
          <h2>Makine Öğrenmesi Sonuçları</h2>
          <p class="muted">Henüz eğitilmiş model bulunmuyor.</p>
        </div>
        """
    elif isinstance(ml_result, ClusteringResult):
        ml_html = f"""
        <div class="card">
          <h2>Kümeleme Sonuçları (K-Means)</h2>
          <p class="badge">Seçilen k = {ml_result.chosen_k} • Silhouette: {ml_result.silhouette:.3f} • Davies-Bouldin: {ml_result.davies_bouldin:.3f}</p>
          {_df_to_html_table(ml_result.cluster_profile)}
        </div>
        """
    else:
        imp_html = ""
        if ml_result.feature_importances:
            imp_rows = "".join(
                f"<tr><td>{html.escape(name)}</td><td>%{val:.2f}</td></tr>"
                for name, val in ml_result.feature_importances[:10]
            )
            imp_html = f"""
            <h3>En Önemli Özellikler ({html.escape(ml_result.best_model_name)})</h3>
            <table><thead><tr><th>Özellik</th><th>Görece Önem</th></tr></thead><tbody>{imp_rows}</tbody></table>
            """
        ml_html = f"""
        <div class="card">
          <h2>Makine Öğrenmesi Model Karşılaştırması</h2>
          <p class="badge">En İyi Model: {html.escape(ml_result.best_model_name)} • Görev: {html.escape(ml_result.task_type)} • Hedef: {html.escape(ml_result.target_col)}</p>
          {_df_to_html_table(ml_result.metrics_table)}
          {imp_html}
        </div>
        """

    # Charts section
    charts_html = ""
    if charts_png_bytes:
        blocks = []
        for title, png_bytes in charts_png_bytes:
            if not png_bytes:
                continue
            b64 = base64.b64encode(png_bytes).decode("ascii")
            blocks.append(
                f"<div class='chart-box'><h3>{html.escape(title)}</h3>"
                f"<img src='data:image/png;base64,{b64}' alt='{html.escape(title)}'/></div>"
            )
        if blocks:
            charts_html = f"<div class='card'><h2>Grafikler</h2><div class='chart-grid'>{''.join(blocks)}</div></div>"

    # CRISP-DM checklist
    done_count = sum(1 for _, ok in crisp_steps if ok)
    steps_html = "".join(
        f"<li><span class='{'ok' if ok else 'pending'}'>{'[OK]' if ok else '[--]'}</span> {html.escape(title)}</li>"
        for title, ok in crisp_steps
    )

    doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VeriLab Studio — {html.escape(dataset_name)}</title>
<style>
  :root {{
    --bg: #f4f6fb; --card: #ffffff; --border: #dbe3ef; --text: #0f172a;
    --muted: #475569; --accent: #2563eb; --ok: #059669;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: 'Segoe UI', system-ui, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0b1120 0%, #1d4ed8 100%);
    color: #ffffff; padding: 28px 36px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 26px; }}
  header p {{ margin: 0; opacity: 0.88; font-size: 14px; }}
  .container {{ max-width: 1120px; margin: 24px auto; padding: 0 20px 40px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px; margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); font-weight: 700; }}
  .kpi .val {{ font-size: 24px; font-weight: 800; margin-top: 4px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 22px; margin-bottom: 18px; overflow-x: auto;
  }}
  .card h2 {{ margin-top: 0; font-size: 18px; color: var(--text); }}
  .card h3 {{ font-size: 14px; margin: 16px 0 8px; color: var(--muted); }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .badge {{
    display: inline-block; background: #e8f0fe; color: var(--accent);
    border: 1px solid #bfdbfe; border-radius: 8px; padding: 5px 11px;
    font-size: 12.5px; font-weight: 700; margin-bottom: 12px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f1f5f9; color: var(--muted); font-weight: 700; }}
  ul {{ margin: 8px 0 0; padding-left: 20px; }}
  li {{ margin-bottom: 5px; font-size: 13.5px; }}
  .ok {{ color: var(--ok); font-weight: 700; margin-right: 6px; }}
  .pending {{ color: #64748b; font-weight: 700; margin-right: 6px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
  .chart-box img {{ max-width: 100%; border: 1px solid var(--border); border-radius: 8px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<header>
  <h1>VeriLab Studio — CRISP-DM Analiz Raporu</h1>
  <p>Veri Seti: <b>{html.escape(dataset_name)}</b> • Oluşturma Tarihi: {now_str} • Turkcell Geleceği Yazanlar</p>
</header>
<div class="container">
  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Satır Sayısı</div><div class="val">{profile.rows:,}</div></div>
    <div class="kpi"><div class="lbl">Sütun Sayısı</div><div class="val">{profile.cols}</div></div>
    <div class="kpi"><div class="lbl">Eksik / Gizli Boşluk</div><div class="val">{profile.missing_cells + profile.hidden_missing_cells}</div></div>
    <div class="kpi"><div class="lbl">Tekrarlanan Satır</div><div class="val">{profile.duplicate_rows}</div></div>
  </div>
  {prep_html}
  {stats_html}
  {ml_html}
  {charts_html}
  <div class="card">
    <h2>CRISP-DM İlerleme Durumu ({done_count} / {len(crisp_steps)})</h2>
    <ul style="list-style:none; padding-left:0;">{steps_html}</ul>
  </div>
  <footer>Bu rapor VeriLab Studio tarafından otomatik olarak oluşturulmuştur.</footer>
</div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
