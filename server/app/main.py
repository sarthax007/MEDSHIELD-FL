import sys
import os

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_shared = os.path.join(_root, "shared")
if _root not in sys.path:
    sys.path.insert(0, _root)
if _shared not in sys.path:
    sys.path.insert(0, _shared)

from fastapi import FastAPI, Depends, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import text
import logging

from app.api.routers import (
    explain,
    auth,
    hospitals,
    rounds,
    predictions,
    labelling,
    metrics,
    privacy,
)
import os
from fastapi.staticfiles import StaticFiles

from app.db.session import get_db, SessionLocal
from app.db.seed_dashboard import ensure_clean_dashboard_seed

app = FastAPI(title="MedShield-FL Backend")


@app.on_event("startup")
def seed_dashboard_on_startup():
    db = SessionLocal()
    try:
        ensure_clean_dashboard_seed(db)
    finally:
        db.close()

os.makedirs("data/uploads", exist_ok=True)
app.mount("/static/uploads", StaticFiles(directory="data/uploads"), name="uploads")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logging.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "details": str(exc)},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "details": "HTTPException"},
    )


app.include_router(explain.router)
app.include_router(auth.router)
app.include_router(hospitals.router)
app.include_router(rounds.router)
app.include_router(predictions.router)
app.include_router(labelling.router)
app.include_router(metrics.router)
app.include_router(privacy.router)

from typing import Optional
from fastapi import UploadFile, File, Form
from app.schemas.predictions import PredictionResponse
from app.api.deps import get_current_active_user
from app.db import models


@app.post("/predict", response_model=PredictionResponse, status_code=201)
async def predict_root_alias(
    file: Optional[UploadFile] = File(None),
    file_t1: Optional[UploadFile] = File(None),
    file_t1ce: Optional[UploadFile] = File(None),
    file_t2: Optional[UploadFile] = File(None),
    file_flair: Optional[UploadFile] = File(None),
    mode: Optional[str] = Form("single"),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_active_user),
):
    return await predictions.create_prediction(
        file=file,
        file_t1=file_t1,
        file_t1ce=file_t1ce,
        file_t2=file_t2,
        file_flair=file_flair,
        mode=mode,
        db=db,
        current_user=current_user,
    )


@app.websocket("/ws/fl-stream")
async def websocket_fl_stream(websocket: rounds.WebSocket):
    await rounds.websocket_rounds_log(websocket)


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"error: {str(e)}"

    return {"status": "ok", "service": "backend", "database": db_status}
