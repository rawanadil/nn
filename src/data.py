"""Load, clean and store the expense data in SQLite."""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "expense_data_1.csv"
DB_PATH = ROOT / "data" / "expenses.db"
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

# Categories with very few rows are merged into "Other".
MAIN_CATEGORIES = ["Food", "Transportation", "Household", "Apparel", "Social Life", "Other"]


def load_clean(csv_path=RAW_CSV) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, header=0)
    # The file repeats column names (Note, Account); pandas renames them Note.1, Account.1.
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], format="%m/%d/%Y %H:%M"),
        "category": raw["Category"].str.strip(),
        "note": raw["Note"].fillna("").astype(str).str.strip(),
        "amount": raw["INR"].astype(float),          # INR is the unified amount
        "type": raw["Income/Expense"].str.strip(),
    })
    df = df.sort_values("date").reset_index(drop=True)
    df["category_merged"] = df["category"].where(df["category"].isin(MAIN_CATEGORIES), "Other")
    return df


def save_to_db(df: pd.DataFrame, db_path=DB_PATH) -> None:
    with sqlite3.connect(db_path) as con:
        out = df.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M")
        out.to_sql("transactions", con, if_exists="replace", index_label="id")


def write_table(df: pd.DataFrame, name: str, db_path=DB_PATH) -> None:
    with sqlite3.connect(db_path) as con:
        df.to_sql(name, con, if_exists="replace", index=False)


def read_table(name: str, db_path=DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        return pd.read_sql(f"SELECT * FROM {name}", con)


def expenses(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["type"] == "Expense"].reset_index(drop=True)
