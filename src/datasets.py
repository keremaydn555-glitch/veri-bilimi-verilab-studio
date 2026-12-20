"""Open-source dataset catalog and resilient CSV loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import pandas as pd

ROOT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT_DIR / "data"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    subtitle: str
    filename: str
    task_type: str  # "classification" | "regression" | "clustering"
    default_target: str | None
    default_features: tuple[str, ...]
    description: str
    source_name: str
    source_url: str
    domain: str = "Genel Veri Bilimi"
    business_goal: str = ""
    key_insights: tuple[str, ...] = ()
    recommended_workflow: str = ""
    curriculum_tags: tuple[str, ...] = ()

    @property
    def path(self) -> Path:
        return DATA_DIR / self.filename


BUILTIN_DATASETS: list[DatasetSpec] = [
    DatasetSpec(
        key="telco_churn",
        title="Telco Müşteri Kaybı (Churn)",
        subtitle="Sınıflandırma • 7.043 müşteri • 21 sütun",
        filename="telco_customer_churn.csv",
        task_type="classification",
        default_target="Churn",
        default_features=(
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "tenure",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "MonthlyCharges",
            "TotalCharges",
        ),
        description=(
            "Telekomünikasyon müşterilerinin sözleşme türü, hizmet tercihleri ve fatura "
            "bilgilerinden abonelik iptali (Churn) olasılığını tahmin eder. "
            "TotalCharges sütunu ham veride metin/boşluk içerdiği için ön işleme aşamasını "
            "gerçekçi biçimde gösterir."
        ),
        source_name="IBM Sample Data — Telco Customer Churn",
        source_url="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        domain="Telekomünikasyon • CRM",
        business_goal=(
            "Aboneliğini iptal etme riski yüksek müşterileri önceden tespit ederek proaktif "
            "elde tutma (retention) kampanyalarıyla müşteri kayıp oranını düşürmek."
        ),
        key_insights=(
            "TotalCharges sütununda 11 kayıt boşluk (' ') karakteri nedeniyle metin olarak saklanır; ön işlemede sayısala çevrilip medyanla doldurulmalıdır.",
            "Aylık (Month-to-month) sözleşmeli ve düşük kıdemli (tenure) müşterilerde Churn riski belirgin biçimde yüksektir.",
            "Sınıf dağılımı dengesizdir (~%26.5 Yes / ~%73.5 No); bu yüzden yalnızca Accuracy değil F1 ve ROC-AUC metrikleri birlikte değerlendirilmelidir.",
        ),
        recommended_workflow=(
            "Ön İşleme (TotalCharges dönüştür + Medyan doldur) → İstatistik (MonthlyCharges vs Churn Welch t-testi) → "
            "ML (5-Fold CV Sınıflandırma) → Canlı Tahmin ile risk aksiyonu."
        ),
        curriculum_tags=("Veri Ön İşleme", "İstatistik 201", "Sınıflandırma", "ROC-AUC & CV"),
    ),
    DatasetSpec(
        key="california_housing",
        title="California Konut Fiyatları",
        subtitle="Regresyon • 20.640 bölge • 10 sütun",
        filename="california_housing.csv",
        task_type="regression",
        default_target="median_house_value",
        default_features=(
            "longitude",
            "latitude",
            "housing_median_age",
            "total_rooms",
            "total_bedrooms",
            "population",
            "households",
            "median_income",
            "ocean_proximity",
        ),
        description=(
            "California nüfus sayımı bölgelerindeki gelir, oda sayısı, nüfus ve kıyıya "
            "yakınlık değişkenleriyle medyan konut fiyatını tahmin eder. "
            "total_bedrooms sütununda 207 gerçek eksik kayıt bulunur."
        ),
        source_name="California Housing (Pace & Barry / Géron)",
        source_url="https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
        domain="Gayrimenkul • Değerleme",
        business_goal=(
            "Bölgesel demografik ve coğrafi göstergelerden yola çıkarak konut medyan "
            "değerini yüksek doğrulukla (düşük RMSE, yüksek R²) tahmin etmek."
        ),
        key_insights=(
            "total_bedrooms sütununda 207 gerçek eksik (NaN) değer bulunur; medyan ile doldurma dağılımı bozmadan temizlik sağlar.",
            "median_income (medyan gelir) ile median_house_value arasında güçlü pozitif korelasyon (r ≈ 0.69) vardır.",
            "Ağaç tabanlı topluluk modelleri (Random Forest / Gradient Boosting) doğrusal olmayan coğrafi etkileri doğrusal regresyondan çok daha iyi yakalar.",
        ),
        recommended_workflow=(
            "Ön İşleme (207 eksik değer + IQR kontrolü) → İstatistik (median_income Korelasyon & ANOVA) → "
            "ML (Regresyon + Artık Analizi) → Canlı Değerleme."
        ),
        curriculum_tags=("Pandas & NumPy", "Aykırı Değer (IQR)", "Regresyon", "R² & RMSE"),
    ),
    DatasetSpec(
        key="mall_customers",
        title="AVM Müşteri Segmentasyonu",
        subtitle="Kümeleme • 200 müşteri • 5 sütun",
        filename="mall_customers.csv",
        task_type="clustering",
        default_target=None,
        default_features=(
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
        ),
        description=(
            "Denetimsiz öğrenme (K-Means + PCA) ile müşterileri yaş, yıllık gelir ve "
            "harcama skoruna göre anlamlı segmentlere ayırır. Pazarlama stratejisi ve "
            "hedef kitle analizi için idealdir."
        ),
        source_name="Mall Customers Segmentation Dataset",
        source_url="https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv",
        domain="Perakende • Pazarlama",
        business_goal=(
            "Etiketsiz müşteri verilerinden doğal harcama ve gelir segmentleri keşfederek "
            "kişiselleştirilmiş kampanya ve sadakat programları tasarlamak."
        ),
        key_insights=(
            "Veri setinde eksik değer yoktur; ancak Age, Annual Income ve Spending Score farklı ölçeklerde olduğu için StandardScaler kritiktir.",
            "K-Means + Silhouette optimizasyonu ile yüksek gelirli-yüksek harcamalı VIP müşteriler ve tutumlu segmentler net biçimde ayrışır.",
            "PCA 2B izdüşümü çok boyutlu kümelerin görsel olarak doğrulanmasını ve yönetime sunulmasını kolaylaştırır.",
        ),
        recommended_workflow=(
            "EDA (Ölçek farklarını incele) → Görselleştirme (Scatter: Gelir vs Harcama) → "
            "ML (K-Means Otomatik Silhouette + PCA 2B) → Segment Atama."
        ),
        curriculum_tags=("Denetimsiz Öğrenme", "K-Means", "PCA 2B", "Silhouette Skoru"),
    ),
]


def get_dataset_spec(key: str) -> DatasetSpec:
    for spec in BUILTIN_DATASETS:
        if spec.key == key:
            return spec
    raise KeyError(f"Bilinmeyen veri seti anahtarı: {key}")


def load_csv(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"CSV dosyası bulunamadı: {file_path}")

    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(file_path, encoding=enc)
            if df.shape[1] == 1:
                df_auto = pd.read_csv(file_path, encoding=enc, sep=None, engine="python")
                if df_auto.shape[1] > 1:
                    df = df_auto
            if df.empty or df.shape[1] == 0:
                raise ValueError("CSV dosyası boş veya sütun içermiyor.")
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except pd.errors.ParserError:
            try:
                df = pd.read_csv(file_path, encoding=enc, sep=None, engine="python")
                df.columns = [str(c).strip() for c in df.columns]
                return df
            except Exception as exc:
                last_err = exc
                continue
    raise ValueError(f"CSV dosyası okunamadı: {last_err}")


def detect_id_columns(df: pd.DataFrame) -> list[str]:
    """Identify likely unique identifier columns so ML excludes them by default."""
    id_cols: list[str] = []
    n = len(df)
    if n == 0:
        return id_cols
    for col in df.columns:
        low = str(col).strip().lower()
        name_hit = low in ("id", "customerid", "customer_id", "user_id", "userid", "row_id") or low.endswith("_id")
        uniq_ratio = df[col].nunique(dropna=True) / max(1, n)
        if name_hit and uniq_ratio >= 0.90:
            id_cols.append(str(col))
        elif uniq_ratio == 1.0 and not pd.api.types.is_float_dtype(df[col]) and (
            pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col])
        ):
            if n >= 20:
                id_cols.append(str(col))
    return id_cols
