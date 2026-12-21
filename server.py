"""Web server: REST API over the three models + the static front end in web/.

Run:  python server.py      then open http://localhost:8000
"""
import base64
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

from data import CATEGORIES
from service import ExpenseService

app = FastAPI(title="Smart Expense Analyzer API")
svc = ExpenseService()


class NewTransaction(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    amount: float = Field(gt=0, le=10_000_000)
    date: datetime
    category: Optional[str] = None
    image_confidence: Optional[float] = Field(default=None, ge=0, le=1)   # set when the category came from a photo


class ImageIn(BaseModel):
    image: str = Field(min_length=20, max_length=12_000_000)   # data URL or base64 of a JPEG/PNG


@app.get("/api/meta")
def meta():
    return svc.meta()


@app.get("/api/classify")
def classify(title: str):
    if not title.strip():
        raise HTTPException(400, "empty title")
    return svc.classify(title.strip())


@app.post("/api/classify-image")
def classify_image(body: ImageIn):
    data = body.image.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise HTTPException(400, "bad image data")
    try:
        return svc.classify_image(raw)
    except UnidentifiedImageError:
        raise HTTPException(400, "الملف مو صورة")
    except OSError as e:   # weights could not be downloaded (no internet on first run)
        raise HTTPException(503, f"مودل الصور مو متوفر: {e}")


@app.post("/api/transactions")
def add(tx: NewTransaction):
    if tx.category and tx.category not in CATEGORIES:
        raise HTTPException(400, "unknown category")
    return svc.add(tx.title.strip(), tx.amount, tx.date, tx.category, tx.image_confidence)


@app.get("/api/transactions")
def user_transactions():
    return svc.user_transactions()


@app.delete("/api/transactions/{row_id}")
def delete(row_id: int):
    if not svc.delete(row_id):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.get("/api/summary")
def summary(months: Optional[int] = None):
    return svc.summary(months)


@app.get("/api/forecast")
def forecast():
    return svc.forecast()


@app.get("/api/anomalies")
def anomalies():
    return svc.anomalies()


@app.get("/api/models")
def models():
    return svc.models()


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"\n  ➜  افتح المتصفح على: http://localhost:{port}\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
