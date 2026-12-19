"""Download the three open-source CSV datasets used by VeriLab Studio."""

from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DATASETS = [
    (
        "telco_customer_churn.csv",
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    ),
    (
        "california_housing.csv",
        "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
    ),
    (
        "mall_customers.csv",
        "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv",
    ),
]


def download_all(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in DATASETS:
        target = DATA_DIR / filename
        if target.exists() and target.stat().st_size > 0 and not force:
            print(f"[SKIP] {filename} already exists ({target.stat().st_size:,} bytes)")
            continue
        print(f"[GET ] {filename} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "VeriLabStudio/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        target.write_bytes(content)
        print(f"[OK  ] {filename} ({len(content):,} bytes)")


if __name__ == "__main__":
    download_all()
