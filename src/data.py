from pathlib import Path
import os
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "bank_churn_public.csv"
TARGET = "exited"
FEATURES = [
    "credit_score", "geography", "gender", "age", "tenure", "balance",
    "num_of_products", "has_cr_card", "is_active_member", "estimated_salary"
]

# Public mirror of the commonly used 10,000-row Bank Customer Churn Modelling dataset.
# This is NOT live bank data or confidential customer information.
DATASET_URL = (
    "https://raw.githubusercontent.com/zunicd/Bank-Churn-Prediction/"
    "master/Resources/Churn_Modelling.csv"
)
DATASET_SOURCE_PAGE = "https://github.com/zunicd/Bank-Churn-Prediction"


def download_public_dataset(force=False):
    """Download and normalize the public Bank Churn Modelling CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and not force:
        return DATA_PATH
    try:
        df = pd.read_csv(DATASET_URL)
    except Exception as exc:
        raise RuntimeError(
            "Could not download the public churn dataset. Check your internet "
            "connection, or manually download Churn_Modelling.csv from "
            f"{DATASET_SOURCE_PAGE} and save it as {DATA_PATH.name} in the data/ folder. "
            f"Original error: {exc}"
        ) from exc

    rename = {
        "CreditScore": "credit_score", "Geography": "geography",
        "Gender": "gender", "Age": "age", "Tenure": "tenure",
        "Balance": "balance", "NumOfProducts": "num_of_products",
        "HasCrCard": "has_cr_card", "IsActiveMember": "is_active_member",
        "EstimatedSalary": "estimated_salary", "Exited": "exited",
    }
    missing = set(rename) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset schema mismatch. Missing columns: {sorted(missing)}")

    # RowNumber, CustomerId and Surname are identifiers / direct identifiers,
    # so they are deliberately excluded from model features.
    df = df.rename(columns=rename)
    df = df[list(FEATURES) + [TARGET]].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    df.to_csv(DATA_PATH, index=False)
    return DATA_PATH


def load_or_create_data():
    """Load the public dataset. Synthetic data is opt-in only for offline demos."""
    if not DATA_PATH.exists():
        try:
            download_public_dataset()
        except RuntimeError:
            if os.getenv("USE_SYNTHETIC_DATA", "false").lower() != "true":
                raise
            return generate_synthetic_dataset()
    df = pd.read_csv(DATA_PATH)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def generate_synthetic_dataset(n_rows=3000, random_state=42):
    """Optional offline demo data; never used unless explicitly enabled."""
    import numpy as np
    rng = np.random.default_rng(random_state)
    age = rng.integers(18, 81, n_rows)
    tenure = rng.integers(0, 11, n_rows)
    balance = np.round(rng.uniform(0, 250000, n_rows), 2)
    products = rng.choice([1, 2, 3, 4], n_rows, p=[.50, .38, .10, .02])
    credit = rng.integers(350, 851, n_rows)
    geo = rng.choice(["France", "Germany", "Spain"], n_rows, p=[.50, .25, .25])
    gender = rng.choice(["Female", "Male"], n_rows)
    card = rng.integers(0, 2, n_rows)
    active = rng.integers(0, 2, n_rows)
    salary = np.round(rng.uniform(15000, 200000, n_rows), 2)
    logit = (-2.25 + .035*(age-40) - .10*tenure + .85*(products==1)
             + .75*(geo=="Germany") + .95*(active==0)
             + .000004*(balance-100000) - .0005*(credit-600))
    p = 1 / (1 + np.exp(-logit))
    exited = rng.binomial(1, p)
    return pd.DataFrame({
        "credit_score": credit, "geography": geo, "gender": gender,
        "age": age, "tenure": tenure, "balance": balance,
        "num_of_products": products, "has_cr_card": card,
        "is_active_member": active, "estimated_salary": salary, "exited": exited
    })
