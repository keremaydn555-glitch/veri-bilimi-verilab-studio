# VeriLab Studio — Veri Bilimi & CRISP-DM Analiz Platformu

> **Turkcell Geleceği Yazanlar** Veri Bilimi müfredatı kapsamında geliştirilen; veri keşfi, temizleme, istatistiksel hipotez testleri, görselleştirme, 5-Fold çapraz doğrulamalı makine öğrenmesi ve canlı tahmin adımlarını tek çatı altında birleştiren açık kaynak **masaüstü uygulaması + etkileşimli web demosu**.

**Canlı Etkileşimli Web Demosu:** https://keremaydn555-glitch.github.io/veri-bilimi-verilab-studio/

---

## Bu Proje Nedir?

Veri bilimi projeleri genellikle dağınık Jupyter Notebook dosyaları arasında kaybolur. **VeriLab Studio**, bir veri bilimi projesinin tüm yaşam döngüsünü (**CRISP-DM — 6 Aşama**) tek bir modern, anlaşılır ve göz yormayan arayüzde toplamak için geliştirildi.

- **Kimler için?** Veri bilimini uygulamalı görmek isteyen öğrenciler, Turkcell Geleceği Yazanlar portfolyo değerlendiricileri ve kendi CSV verisini hızlıca analiz edip modellemek isteyen herkes.
- **Neden kolay?** Karmaşık kod yazmadan **"Tek Tıkla Hızlı Analiz"** düğmesiyle tüm veri temizleme → istatistik → makine öğrenmesi akışını başlatabilir, her sayfadaki **"Sonraki Adım →"** yönlendirmesiyle 6 aşamayı zahmetsizce takip edebilirsiniz.
- **Göz yormayan çift tema:** Parlamayan **Yumuşak Açık Tema (Soft Paper)** ve dengeli **Gece Koyu Tema (Soft Slate)** tek tıkla tüm arayüzü ve Matplotlib grafiklerini yeniden temalandırır.

---

## Nasıl Yaptık? (Geliştirme Süreci ve Mimari)

Projeyi modüler, okunabilir ve test edilebilir olacak şekilde **6 ana katmanda** tasarladık:

1. **Veri Kataloğu ve Dayanıklı CSV Yükleyici (`src/datasets.py`):**
   - Telekom (Sınıflandırma), Konut Fiyatları (Regresyon) ve AVM Müşteri Segmentasyonu (Kümeleme) olmak üzere 3 gerçek açık kaynak veri setini entegre ettik.
   - Her veri setine CRISP-DM iş hedefi, sektörel içgörüler, önerilen akış ve müfredat etiketleri ekledik.
   - Kullanıcıların kendi CSV dosyalarını sorunsuz yükleyebilmesi için `utf-8-sig` / `utf-8` / `latin-1` kodlama ve otomatik ayırıcı algılama yazdık.

2. **Profilleme ve Veri Ön İşleme Motoru (`src/preprocessing.py`):**
   - Ham veride metin gibi duran sayısal sütunları (ör. Telco Churn'deki `TotalCharges` sütunundaki 11 gizli boşluk) otomatik tespit edip dönüştürdük.
   - Veri Kalitesi Skoru (0–100), tekrarlanan satır temizliği, eksik değer stratejileri (`Medyan/Mod`, `Ortalama/Mod`, `Sil`) ve **IQR aykırı değer baskılama/çıkarma** adımlarını işlem günlüğü ile birlikte kurduk.

3. **İstatistik ve Hipotez Testleri Motoru (`src/statistics_engine.py`):**
   - SciPy tabanlı **Shapiro-Wilk Normallik**, **Welch t-Testi & Mann-Whitney U**, **One-Way ANOVA**, **Ki-Kare (Cramér's V)** ve **Pearson/Spearman Korelasyon** testlerini yazdık.
   - Her test için `H₀ / H₁` rehberi ve `p < 0.05` sonucuna göre otomatik Türkçe yorum ürettik.

4. **Makine Öğrenmesi, 5-Fold CV ve `.joblib` Paketleme (`src/ml_engine.py`):**
   - Veri sızıntısını (data leakage) önlemek için tüm ölçekleme ve One-Hot Encoding işlemlerini `scikit-learn` `Pipeline` + `ColumnTransformer` içine aldık.
   - Sınıflandırma (`Logistic Regression`, `Random Forest`, `Gradient Boosting`), Regresyon (`Linear Regression`, `Random Forest`, `Gradient Boosting`) ve Kümeleme (`K-Means` + `PCA 2B` + otomatik Silhouette seçimi) modellerini **5-Fold Çapraz Doğrulama (CV)** ile karşılaştırdık.
   - Eğitilen modelleri `.joblib` olarak dışa aktarma ve tekrar yükleme desteği ekledik.

5. **Modern Masaüstü Arayüzü, Asenkron Eğitim ve HTML5 Rapor (`src/main_window.py`, `src/theme.py`, `src/charts.py`, `src/report_exporter.py`):**
   - PySide6 (Qt 6) ve Matplotlib `QtAgg` ile 6 sekmeli modern arayüzü geliştirdik.
   - Model eğitimini `QThread` ile arka plana alarak arayüzün donmasını engelledik.
   - Canlı tahmin sekmesine risk seviyesi / piyasa kıyaslaması / segment bazlı **Karar & İş Aksiyonu Önerisi** ve tek tıkla gömülü grafikli **HTML5 CRISP-DM Raporu** dışa aktarımı ekledik.

6. **Etkileşimli Canlı Web Demosu (`docs/index.html`) & Testler (`tests/`):**
   - Uygulamanın tüm temel motorlarını **18 otomatik birim testiyle** doğruladık.
   - Projeyi tarayıcıdan da deneyimleyebilmek için GitHub Pages uyumlu etkileşimli web arayüzünü (`docs/index.html`) hazırladık.

```mermaid
flowchart LR
    A["CSV / Açık Kaynak Veri"] --> B["src/datasets.py<br/>Yükleyici & İş Bağlamı"]
    B --> C["src/preprocessing.py<br/>Kalite Skoru & Temizleme"]
    C --> D["src/statistics_engine.py<br/>SciPy Hipotez Testleri"]
    C --> E["src/ml_engine.py<br/>Pipeline, 5-Fold CV & .joblib"]
    D --> F["src/charts.py<br/>Matplotlib QtAgg Grafikleri"]
    E --> F
    E --> G["src/report_exporter.py<br/>HTML5 CRISP-DM Raporu"]
    F --> H["src/main_window.py<br/>PySide6 Masaüstü Arayüzü"]
    G --> H
```

---

## Ekran Görüntüleri

| 1. Veri Keşfi (EDA) — Gece Koyu Tema | 2. Veri Ön İşleme (`11 → 0`) |
| :---: | :---: |
| ![Veri Keşfi](screenshots/01_eda_dark.png) | ![Veri Ön İşleme](screenshots/02_preprocessing.png) |

| 3. İstatistik & Hipotez Testleri | 4. Veri Görselleştirme Stüdyosu |
| :---: | :---: |
| ![İstatistik](screenshots/03_statistics.png) | ![Görselleştirme](screenshots/04_visualization.png) |

| 5. Sınıflandırma (Telco Churn + 5-Fold CV) | 6. Regresyon (California Housing + 5-Fold CV) |
| :---: | :---: |
| ![ML Sınıflandırma](screenshots/05_ml_classification.png) | ![ML Regresyon](screenshots/06_ml_regression.png) |

| 7. Kümeleme (Mall Customers PCA 2B) | 8. Canlı Tahmin & Aksiyon — Yumuşak Açık Tema |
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

## Kurulum ve Çalıştırma

### Seçenek 1: Tek Tıkla Başlatma (Windows)
Proje klasöründeki **`Baslat.bat`** dosyasına çift tıklayın. Sanal ortamı (`.venv`) otomatik oluşturur (başka bilgisayardan taşınmışsa yeniler), bağımlılıkları kurar, eksikse veri setlerini indirir ve **VeriLab Studio**'yu açar.

### Seçenek 2: Manuel Kurulum (Python 3.12 – 3.14)
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_datasets.py
.\.venv\Scripts\python.exe run.py
```

### Seçenek 3: Bağımsız Windows `.exe` Paketleme
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
```

---

## Testler ve Ekran Görüntüsü Üretimi

```powershell
# 18 otomatik birim testi
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 8 ekran görüntüsünü yeniden üretme
.\.venv\Scripts\python.exe scripts\capture_screenshots.py
```

---

## Turkcell Geleceği Yazanlar Müfredatı ile Eşleşme

| Eğitim Modülü | Uygulamadaki Karşılığı |
| --- | --- |
| Veri Okuryazarlığı & Veri Bilimine Giriş | EDA KPI kartları, Veri Kalitesi Skoru, otomatik içgörüler ve iş hedefi |
| Python Programlama (101–401) | Modüler nesne yönelimli mimari (`src/`), dataclass, `QThread` |
| Veri Manipülasyonu (Pandas / NumPy) | Tip dönüşümü, gruplama, özetleme, temiz CSV aktarımı |
| Veri Ön İşleme | Gizli boşluk/metin sayı dönüşümü, duplike, eksik değer ve IQR |
| Veri Bilimi için İstatistik (101–201) | Normallik, Welch t-testi, Mann-Whitney U, ANOVA, Ki-Kare, Korelasyon |
| Veri Görselleştirme | Histogram/KDE, Boxplot, Scatter, Bar, Heatmap ve PNG dışa aktarma |
| Makine Öğrenmesi (101–501) | 5-Fold CV, Sınıflandırma, Regresyon, K-Means, PCA, `.joblib` |
| Veri Bilimi Proje Döngüsü (CRISP-DM) | 6 aşamalı rehberli akış, Tek Tıkla Hızlı Analiz ve HTML5 rapor dışa aktarma |

---

## Teknolojiler

- **Python 3.14** • **PySide6-Essentials (Qt 6)**
- **Pandas 3.1** • **NumPy 2.5** • **SciPy 1.18**
- **Scikit-learn 1.10** • **Joblib** • **Matplotlib 3.11**
- **HTML5 / CSS3 / Vanilla JS** (GitHub Pages canlı web demosu)

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
