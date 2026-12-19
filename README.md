# VeriLab Studio

**Turkcell Geleceği Yazanlar — Veri Bilimi & CRISP-DM Masaüstü Analiz Platformu**

VeriLab Studio, uçtan uca bir veri bilimi projesinin tüm aşamalarını (**CRISP-DM**) tek bir modern Windows masaüstü uygulamasında birleştiren, portfolyo odaklı açık kaynak analiz platformudur. Üç farklı gerçek açık kaynak veri setiyle (sınıflandırma, regresyon ve kümeleme) hazır gelir; ayrıca **kendi CSV dosyanızı** yükleyip aynı profesyonel boru hattını (pipeline) çalıştırabilirsiniz.

---

## Öne Çıkan Özellikler

- **6 Aşamalı CRISP-DM İş Akışı:**
  1. **Veri Keşfi (EDA):** KPI kartları (gizli boşluklu hücre sayısı dahil), sütun tipleri, eksik oranları, özet istatistikler ve ilk 30 kayıt önizlemesi.
  2. **Veri Ön İşleme Laboratuvarı:** Metin görünümlü sayısal sütun dönüştürme (`TotalCharges` gibi), gizli boşluk algılama ve grafikleme (`11 → 0`), tekrarlanan satır temizliği, eksik değer doldurma/silme (`Medyan/Mod`, `Ortalama/Mod`, `Sil`), IQR aykırı değer baskılama/çıkarma, önce/sonra karşılaştırması, işlem günlüğü ve **Temiz CSV Kaydet**.
  3. **İstatistik & Hipotez Testleri:** Betimsel istatistik tablosu (çarpıklık, basıklık, IQR aykırı sayısı) ve etkileşimli **Shapiro-Wilk Normallik**, **Welch t-Testi & Mann-Whitney U**, **One-Way ANOVA**, **Ki-Kare (Cramér's V)** ve **Pearson/Spearman Korelasyon** testleri.
  4. **Veri Görselleştirme Stüdyosu:** Histogram + KDE, Kutu Grafiği (Boxplot), Saçılım (Scatter), Kategori Çubuk Grafiği ve Korelasyon Isı Haritası + **PNG dışa aktarma**.
  5. **Makine Öğrenmesi & Model Karşılaştırma:** Arayüzü dondurmadan arka planda (`QThread` + animasyonlu ilerleme çubuğu) çalışan otomatik `scikit-learn` `Pipeline` + `ColumnTransformer`, **5-Fold Çapraz Doğrulama (CV)** (`ortalama ± std`), ayarlanabilir hiperparametreler (`Ağaç Sayısı`, `Maks. Derinlik`) ve **`.joblib` model dışa aktarma**:
     - **Sınıflandırma:** `Logistic Regression`, `Random Forest`, `Gradient Boosting` (Accuracy, Precision, Recall, F1, ROC-AUC, CV, Karışıklık Matrisi, ROC Eğrileri, Özellik Önemi)
     - **Regresyon:** `Linear Regression`, `Random Forest`, `Gradient Boosting` (MAE, RMSE, R², CV, Gerçek vs Tahmin, Artık Grafiği, Özellik Önemi)
     - **Kümeleme:** `K-Means` + `PCA 2B` (Otomatik en iyi Silhouette seçimi, Dirsek/Elbow grafiği, Davies-Bouldin skoru ve küme profili tablosu)
  6. **Canlı Tahmin, Model Yükleme & HTML Rapor:** Eğitilen veya **`.joblib` olarak yüklenen** modelin özelliklerinden otomatik üretilen form ile tekil kayıt tahmini, 6 aşamalı CRISP-DM ilerleme takibi ve tek tıkla gömülü grafikli **CRISP-DM HTML Raporu** dışa aktarma.
- **Koyu / Açık Tema (Dark Studio & Clean Light):** Tek tıkla tüm arayüz ve Matplotlib grafikleri yeniden temalandırılır.
- **Resilient CSV Yükleyici & Pandas 3.x Uyumluluğu:** `utf-8-sig` / `utf-8` / `latin-1` kodlama desteği ve otomatik ayırıcı algılama.

---

## Ekran Görüntüleri

| 1. Veri Keşfi (EDA) — Koyu Tema | 2. Veri Ön İşleme (`11 → 0`) |
| :---: | :---: |
| ![Veri Keşfi](screenshots/01_eda_dark.png) | ![Veri Ön İşleme](screenshots/02_preprocessing.png) |

| 3. İstatistik & Hipotez Testleri | 4. Veri Görselleştirme Stüdyosu |
| :---: | :---: |
| ![İstatistik](screenshots/03_statistics.png) | ![Görselleştirme](screenshots/04_visualization.png) |

| 5. Sınıflandırma (Telco Churn + 5-Fold CV) | 6. Regresyon (California Housing + 5-Fold CV) |
| :---: | :---: |
| ![ML Sınıflandırma](screenshots/05_ml_classification.png) | ![ML Regresyon](screenshots/06_ml_regression.png) |

| 7. Kümeleme (Mall Customers PCA 2B) | 8. Canlı Tahmin, Rapor & Model — Açık Tema |
| :---: | :---: |
| ![ML Kümeleme](screenshots/07_ml_clustering.png) | ![Canlı Tahmin](screenshots/08_prediction_light.png) |

---

## Entegre Açık Kaynak Veri Setleri

| Veri Seti | Görev | Boyut | Öne Çıkan Özellik | Kaynak |
| --- | --- | --- | --- | --- |
| **Telco Customer Churn** | Sınıflandırma (`Churn`) | 7.043 × 21 | Ham veride metin/boşluk içeren `TotalCharges` sütunu (11 gizli eksik kayıt) | [IBM Sample Data](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) |
| **California Housing** | Regresyon (`median_house_value`) | 20.640 × 10 | `total_bedrooms` sütununda 207 gerçek eksik değer | [Hands-On ML / Pace & Barry](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv) |
| **Mall Customers** | Kümeleme (Denetimsiz) | 200 × 5 | Yaş, yıllık gelir ve harcama skoruna göre müşteri segmentasyonu | [Mall Customers Dataset](https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv) |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    A["CSV / Açık Kaynak Veri"] --> B["src/datasets.py<br/>Yükleyici & ID Algılama"]
    B --> C["src/preprocessing.py<br/>Profil, Gizli Boşluk & Temizleme"]
    C --> D["src/statistics_engine.py<br/>Betimsel & Hipotez Testleri"]
    C --> E["src/ml_engine.py<br/>5-Fold CV, ML & .joblib"]
    D --> F["src/charts.py<br/>Matplotlib QtAgg Grafikleri"]
    E --> F
    E --> G["src/report_exporter.py<br/>HTML CRISP-DM Raporu"]
    F --> H["src/main_window.py<br/>PySide6 Masaüstü Arayüzü"]
    G --> H
```

---

## Kurulum ve Çalıştırma

### Seçenek 1: Tek Tıkla Başlatma (Windows)
Proje klasöründeki **`Baslat.bat`** dosyasına çift tıklayın. İlk çalıştırmada `.venv` sanal ortamını otomatik oluşturur, bağımlılıkları kurar, eksikse veri setlerini indirir ve **VeriLab Studio**'yu açar.

### Seçenek 2: Manuel Kurulum (Python 3.12 – 3.14)
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_datasets.py
.\.venv\Scripts\python.exe run.py
```

### Seçenek 3: Bağımsız Windows `.exe` Paketleme (İsteğe Bağlı)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
```
Oluşturulan çalıştırılabilir dosya `dist\VeriLab-Studio.exe` konumunda yer alır.

---

## Birim Testleri ve Ekran Görüntüsü Üretimi

Tüm veri bilimi motorlarını, 5-Fold çapraz doğrulamayı, `.joblib` kaydetme/yüklemeyi ve HTML rapor üretimini test etmek için:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Uygulamanın 8 ekran görüntüsünü yeniden üretmek için:
```powershell
.\.venv\Scripts\python.exe scripts\capture_screenshots.py
```

---

## Proje Yapısı

```text
Turkcell-Veri-Bilimi-Projesi/
├── data/                        # İndirilen 3 açık kaynak CSV veri seti
├── screenshots/                 # Uygulama ekran görüntüleri (8 adet)
├── scripts/
│   ├── download_datasets.py     # Açık kaynak veri indirme betiği
│   ├── capture_screenshots.py   # Offscreen 8'li ekran görüntüsü üreteci
│   └── build_exe.ps1            # PyInstaller tek dosya EXE derleme betiği
├── src/
│   ├── datasets.py              # Veri seti kataloğu ve CSV yükleyici
│   ├── preprocessing.py         # Profilleme, gizli boşluk, eksik/aykırı temizleme
│   ├── statistics_engine.py     # SciPy betimsel & hipotez test motoru
│   ├── ml_engine.py             # 5-Fold CV, hiperparametre, ML & .joblib paketleme
│   ├── report_exporter.py       # Kendi kendine yeten HTML5 CRISP-DM rapor üreticisi
│   ├── theme.py                 # Dark Studio & Clean Light QSS temaları
│   ├── charts.py                # Matplotlib QtAgg grafik bileşeni (constrained layout)
│   └── main_window.py           # 6 sekmeli PySide6 ana pencere
├── tests/
│   ├── test_preprocessing.py    # Veri yükleme ve ön işleme testleri
│   ├── test_statistics.py       # İstatistik ve hipotez testleri
│   ├── test_ml_engine.py        # Sınıflandırma, regresyon, kümeleme testleri
│   └── test_export_and_cv.py    # Gizli boşluk, 5-Fold CV, .joblib ve HTML rapor testleri
├── Baslat.bat                   # Windows tek tıkla başlatıcı
├── LICENSE                      # MIT Lisansı
├── requirements.txt             # Sabitlenmiş Python bağımlılıkları
└── run.py                       # Uygulama giriş noktası
```

---

## Turkcell Geleceği Yazanlar Müfredatı ile Eşleşme

| Eğitim Modülü | Uygulamadaki Karşılığı |
| --- | --- |
| Veri Okuryazarlığı & Veri Bilimine Giriş | EDA KPI kartları, sütun profili ve iş problemi bağlamı |
| Python Programlama (101–401) | Modüler nesne yönelimli mimari (`src/`), dataclass, `QThread` |
| Veri Manipülasyonu (Pandas / NumPy) | Filtreleme, tip dönüşümü, gruplama, özetleme, temiz CSV aktarımı |
| Veri Ön İşleme | Gizli boşluk/metin sayı dönüşümü, duplike, eksik değer ve IQR |
| Veri Bilimi için İstatistik (101–201) | Normallik, Welch t-testi, Mann-Whitney U, ANOVA, Ki-Kare, Korelasyon |
| Veri Görselleştirme | Histogram/KDE, Boxplot, Scatter, Bar, Heatmap ve PNG dışa aktarma |
| Makine Öğrenmesi (101–501) | 5-Fold CV, hiperparametreler, Sınıflandırma, Regresyon, K-Means, PCA, `.joblib` |
| Veri Bilimi Proje Döngüsü (CRISP-DM) | 6 aşamalı etkileşimli akış, ilerleme paneli ve HTML rapor dışa aktarma |

---

## Teknolojiler

- **Python 3.14**
- **PySide6-Essentials (Qt 6)**
- **Pandas 3.1** & **NumPy 2.5**
- **Scikit-learn 1.10** & **Joblib**
- **SciPy 1.18**
- **Matplotlib 3.11**

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
