"""Load, clean and store the expense data in SQLite."""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "expenses_income_summary.csv"
DB_PATH = ROOT / "data" / "expenses.db"
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

CATEGORIES = ["Bills & Fees", "Food & Drinks", "Transport"]
# Rows that are bookkeeping, not real spending.
NON_SPENDING_TITLES = {"adjust balance", "adjust", "init", "settlement", "settle", "withdraw"}


def load_clean(csv_path=RAW_CSV) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], format="mixed"),
        "title": raw["title"].fillna("").astype(str).str.strip(),
        "category": raw["category"],
        "account": raw["account"],
        "amount": raw["amount"].astype(str).str.replace(",", "").astype(float),
        "type": raw["type"].str.upper().str.strip(),
    })
    df = df[df["type"] == "EXPENSE"]                                  # drop income and transfers
    df = df[~df["title"].str.lower().isin(NON_SPENDING_TITLES)]       # drop balance adjustments
    df = df[df["title"] != ""]
    df.loc[df["title"].str.lower() == "petrol", "category"] = "Transport"  # unify label noise
    return df.sort_values("date").reset_index(drop=True)


def save_transactions(df: pd.DataFrame, db_path=DB_PATH) -> None:
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M")
    with sqlite3.connect(db_path) as con:
        out.to_sql("transactions", con, if_exists="replace", index_label="id")


def write_table(df: pd.DataFrame, name: str, db_path=DB_PATH) -> None:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M")
    with sqlite3.connect(db_path) as con:
        out.to_sql(name, con, if_exists="replace", index=False)
