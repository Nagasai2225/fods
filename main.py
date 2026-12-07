from __future__ import annotations

import io
import json
import random
import sqlite3
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "sentinelx.db"
@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize()
    yield


APP = FastAPI(title="SENTINELX", version="1.0.0", lifespan=lifespan)
METHODS = {"isolation_forest", "local_outlier_factor", "z_score", "rule_based"}
REQUIRED_COLUMNS = {"user_id", "timestamp", "endpoint"}
LABELS = {
    "0": 0, "0.0": 0, "false": 0, "normal": 0, "benign": 0, "regular": 0,
    "1": 1, "1.0": 1, "true": 1, "anomaly": 1, "outlier": 1, "suspicious": 1, "attack": 1, "malicious": 1,
}


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def synthetic_events() -> list[dict[str, Any]]:
    rng = random.Random(21)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    users = [f"U{n:03}" for n in range(101, 117)]
    endpoints = ["/", "/products", "/search", "/account", "/api/profile", "/api/orders"]
    agents = ["Chrome / Windows", "Firefox / macOS", "Safari / iOS", "Edge / Windows"]
    rows = []
    for i in range(240):
        user = rng.choice(users)
        stamp = now - timedelta(minutes=rng.randint(1, 60 * 72))
        fail = rng.random() < 0.045
        rows.append({
            "user_id": user,
            "timestamp": stamp.isoformat(),
            "ip_address": f"192.0.2.{rng.randint(2, 220)}",
            "login_status": "failed" if fail else "success",
            "method": rng.choices(["GET", "POST", "PUT"], [0.76, 0.2, 0.04])[0],
            "endpoint": rng.choice(endpoints),
            "session_duration": rng.randint(30, 1500),
            "request_count": rng.randint(1, 18),
            "response_status": rng.choices([200, 302, 401, 404], [0.83, 0.09, 0.04, 0.04])[0],
            "data_transfer_bytes": rng.randint(500, 140000),
            "user_agent": rng.choice(agents),
            "geo": rng.choice(["US", "GB", "DE", "CA", "AU"]),
        })
    for offset, user, requests, fails, endpoint, transfer in [
        (0, "U104", 115, 1, "/api/orders", 2_400_000),
        (8, "U109", 4, 9, "/login", 900),
        (22, "U112", 72, 0, "/api/export", 5_200_000),
        (39, "U104", 96, 2, "/api/profile", 1_800_000),
    ]:
        rows[offset].update({
            "user_id": user, "timestamp": (now - timedelta(minutes=offset + 2)).isoformat(),
            "request_count": requests, "login_status": "failed" if fails > 3 else "success",
            "endpoint": endpoint, "data_transfer_bytes": transfer, "session_duration": 7200,
            "response_status": 401 if fails > 3 else 200,
        })
    return rows


def initialize() -> None:
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, timestamp TEXT NOT NULL,
            ip_address TEXT NOT NULL DEFAULT 'unknown', login_status TEXT NOT NULL DEFAULT 'success',
            method TEXT NOT NULL DEFAULT 'GET', endpoint TEXT NOT NULL, session_duration REAL NOT NULL DEFAULT 0,
            request_count REAL NOT NULL DEFAULT 1, response_status INTEGER NOT NULL DEFAULT 200,
            data_transfer_bytes REAL NOT NULL DEFAULT 0, user_agent TEXT NOT NULL DEFAULT 'unknown',
            geo TEXT NOT NULL DEFAULT 'unknown', reviewed INTEGER NOT NULL DEFAULT 0,
            label TEXT NOT NULL DEFAULT ''
        )""")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(activities)")}
        if "label" not in columns:
            db.execute("ALTER TABLE activities ADD COLUMN label TEXT NOT NULL DEFAULT ''")
        db.execute("""CREATE TABLE IF NOT EXISTS investigation_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER NOT NULL, note TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        count = db.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
        if not count:
            db.executemany(
                """INSERT INTO activities
                (user_id,timestamp,ip_address,login_status,method,endpoint,session_duration,
                request_count,response_status,data_transfer_bytes,user_agent,geo)
                VALUES (:user_id,:timestamp,:ip_address,:login_status,:method,:endpoint,
                :session_duration,:request_count,:response_status,:data_transfer_bytes,:user_agent,:geo)""",
                synthetic_events(),
            )


def records() -> pd.DataFrame:
    with connect() as db:
        frame = pd.read_sql_query("SELECT * FROM activities ORDER BY timestamp DESC", db)
    return frame


def numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    values = pd.DataFrame({
        "request_count": pd.to_numeric(frame["request_count"], errors="coerce").fillna(0),
        "session_duration": pd.to_numeric(frame["session_duration"], errors="coerce").fillna(0),
        "data_transfer_bytes": pd.to_numeric(frame["data_transfer_bytes"], errors="coerce").fillna(0),
        "failed_login": (frame["login_status"].astype(str).str.lower() == "failed").astype(int),
        "hour": dt.dt.hour.fillna(12),
    }, index=frame.index)
    return values.astype(float)


def analyze(frame: pd.DataFrame, method: str = "isolation_forest") -> pd.DataFrame:
    if method not in METHODS:
        raise HTTPException(422, f"Unsupported detection method: {method}")
    result = frame.copy()
    if result.empty:
        result["anomaly"] = False
        result["score"] = 0.0
        result["risk_score"] = 0
        result["risk_level"] = "Low"
        result["explanation"] = ""
        result["contributors"] = ""
        result["behavior_deviation"] = 0.0
        result["user_baseline_deviation"] = False
        result["behavior_explanation"] = "Not enough activity to establish a user baseline."
        return result
    features = numeric_frame(result)
    scaled_features = StandardScaler().fit_transform(features)
    n = len(result)
    started = time.perf_counter()
    if method == "isolation_forest":
        model = IsolationForest(n_estimators=120, contamination=min(0.08, max(0.02, 4 / n)), random_state=42)
        model.fit(scaled_features)
        raw = -model.score_samples(scaled_features)
        flagged = model.predict(scaled_features) == -1
    elif method == "local_outlier_factor":
        if n < 3:
            raw = np.zeros(n)
            flagged = np.zeros(n, dtype=bool)
        else:
            model = LocalOutlierFactor(n_neighbors=min(20, n - 1), contamination=min(0.08, max(0.02, 4 / n)))
            flagged = model.fit_predict(scaled_features) == -1
            raw = -model.negative_outlier_factor_
    elif method == "z_score":
        z = (features - features.mean()) / features.std(ddof=0).replace(0, 1)
        raw = z.abs().max(axis=1).to_numpy()
        flagged = raw >= 3
    else:
        raw = np.maximum.reduce([
            (features["request_count"].to_numpy() / 40).clip(0, 1),
            (features["failed_login"].to_numpy() * 0.8),
            (features["data_transfer_bytes"].to_numpy() / 1_000_000).clip(0, 1),
            (features["session_duration"].to_numpy() / 7200).clip(0, 1),
        ])
        flagged = (features["request_count"].to_numpy() >= 40) | (features["failed_login"].to_numpy() >= 5) | (features["data_transfer_bytes"].to_numpy() >= 1_000_000) | (features["session_duration"].to_numpy() >= 7200)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    ranks = pd.Series(raw).rank(pct=True).to_numpy()
    scores = np.clip(ranks * 100, 0, 100)
    # A transparent, separate heuristic risk score—not a model probability.
    risk = (
        np.clip(features["request_count"].to_numpy() / 60, 0, 1) * 28
        + np.clip(features["failed_login"].to_numpy() / 5, 0, 1) * 25
        + np.clip(features["data_transfer_bytes"].to_numpy() / 2_000_000, 0, 1) * 24
        + np.clip(features["session_duration"].to_numpy() / 7200, 0, 1) * 13
        + flagged.astype(int) * 10
    ).round().astype(int)
    result["anomaly"] = flagged.astype(bool)
    result["score"] = np.round(scores, 1)
    result["risk_score"] = risk
    result["risk_level"] = np.select([risk >= 75, risk >= 50, risk >= 25], ["Critical", "High", "Medium"], default="Low")
    result["detection_time_ms"] = elapsed_ms

    behavior_deviation = pd.Series(0.0, index=result.index)
    behavior_explanations: dict[Any, str] = {
        idx: "Not enough activity to establish a user baseline." for idx in result.index
    }
    floors = pd.Series({
        "request_count": 1.0, "session_duration": 60.0, "data_transfer_bytes": 1024.0,
        "failed_login": 0.5, "hour": 1.0,
    })
    feature_labels = {
        "request_count": "request count", "session_duration": "session duration",
        "data_transfer_bytes": "data transfer", "failed_login": "failed login",
        "hour": "activity hour",
    }
    for user_id, indices in result.groupby("user_id").groups.items():
        if len(indices) < 3:
            continue
        user_features = features.loc[indices]
        medians = user_features.median()
        mad = user_features.sub(medians).abs().median()
        scale = np.maximum(mad.to_numpy() * 1.4826, np.maximum(medians.abs().to_numpy() * 0.1, floors.to_numpy()))
        deviations = user_features.sub(medians).abs().div(scale, axis="columns")
        for idx, deviation in deviations.iterrows():
            behavior_explanations[idx] = "No strong deviation from this user's observed median."
            feature = deviation.idxmax()
            magnitude = float(deviation[feature])
            behavior_deviation.loc[idx] = min(100.0, magnitude * 20)
            if magnitude >= 2.5:
                value = features.loc[idx, feature]
                baseline = medians[feature]
                if feature == "data_transfer_bytes":
                    value, baseline = value / 1_000_000, baseline / 1_000_000
                    units = " MB"
                elif feature == "session_duration":
                    value, baseline = value / 60, baseline / 60
                    units = " minutes"
                else:
                    value, baseline = round(value, 1), round(baseline, 1)
                    units = ""
                behavior_explanations[idx] = (
                    f"{feature_labels[feature]} ({value:g}{units}) differs from "
                    f"{user_id}'s observed median ({baseline:g}{units})."
                )
    result["behavior_deviation"] = behavior_deviation.round(1)
    result["user_baseline_deviation"] = result["behavior_deviation"] >= 50
    result["behavior_explanation"] = [
        behavior_explanations.get(idx, "No strong deviation from this user's observed median.")
        for idx in result.index
    ]

    explanations, contributors = [], []
    for idx, row in result.iterrows():
        f = features.loc[idx]
        reasons = []
        if f["request_count"] >= 40:
            reasons.append(f"{int(f['request_count'])} requests (high volume)")
        if f["failed_login"] >= 3:
            reasons.append(f"{int(f['failed_login'])} failed login(s)")
        if f["data_transfer_bytes"] >= 1_000_000:
            reasons.append(f"{f['data_transfer_bytes'] / 1_000_000:.1f} MB transferred")
        if f["session_duration"] >= 3600:
            reasons.append(f"{int(f['session_duration'] / 60)} minute session")
        if not reasons:
            z = (features.loc[idx] - features.mean()) / features.std(ddof=0).replace(0, 1)
            key = z.abs().idxmax()
            if abs(z[key]) >= 2:
                reasons.append(f"{key.replace('_', ' ')} differs from this dataset's typical range")
        explanation = "; ".join(reasons) if reasons else "No strong deviation from observed activity."
        personal = behavior_explanations.get(idx)
        if personal:
            explanation += f" User baseline: {personal}"
        explanations.append(explanation)
        contributors.append(", ".join([*reasons[:2], *([personal] if personal else [])]) or "No standout feature")
    result["explanation"] = explanations
    result["contributors"] = contributors
    result.attrs["method"] = method
    result.attrs["detection_time_ms"] = elapsed_ms
    return result


def json_records(frame: pd.DataFrame, method: str = "isolation_forest") -> list[dict[str, Any]]:
    analyzed = analyze(frame, method)
    analyzed = analyzed.replace({np.nan: None})
    return json.loads(analyzed.to_json(orient="records", date_format="iso"))


def summary_for(frame: pd.DataFrame, method: str) -> dict[str, Any]:
    analyzed = analyze(frame, method)
    count = len(analyzed)
    anomalies = analyzed[analyzed["anomaly"]]
    return {
        "total": count,
        "normal": count - len(anomalies),
        "anomalies": len(anomalies),
        "high_risk": int((analyzed["risk_level"].isin(["High", "Critical"])).sum()),
        "active_users": int(analyzed["user_id"].nunique()),
        "detection_rate": round(len(anomalies) / count * 100, 1) if count else 0,
        "method": method,
        "detection_time_ms": analyzed.attrs.get("detection_time_ms", 0),
        "evaluation": evaluation_summary(frame, analyzed),
        "risk_distribution": {k: int((analyzed["risk_level"] == k).sum()) for k in ["Low", "Medium", "High", "Critical"]},
        "events": json_records(frame, method),
    }


def evaluation_summary(frame: pd.DataFrame, analyzed: pd.DataFrame) -> dict[str, Any] | None:
    if "label" not in frame.columns:
        return None
    labels = frame["label"].fillna("").astype(str).str.strip().str.lower().map(LABELS)
    valid = labels.notna()
    if not valid.any():
        return None
    y_true = labels[valid].astype(int).to_numpy()
    y_pred = analyzed.loc[valid, "anomaly"].astype(int).to_numpy()
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    result: dict[str, Any] = {
        "valid_labels": int(valid.sum()),
        "confusion_matrix": matrix,
        "matrix_labels": ["normal", "anomaly"],
    }
    if len(set(y_true)) == 2:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        result.update({
            "precision": round(float(precision), 3),
            "recall": round(float(recall), 3),
            "f1": round(float(f1), 3),
        })
    else:
        result.update({"precision": None, "recall": None, "f1": None})
    return result


@APP.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": "SENTINELX"}


@APP.get("/api/overview")
def overview(method: str = "isolation_forest") -> dict[str, Any]:
    frame = records()
    result = analyze(frame, method)
    hour = pd.to_datetime(result["timestamp"], utc=True, errors="coerce").dt.floor("h")
    trend = result.assign(hour=hour).groupby("hour").agg(
        activities=("id", "count"), anomalies=("anomaly", "sum")
    ).reset_index()
    profiles = result.groupby("user_id").agg(
        total=("id", "count"), risk=("risk_score", "max"), anomalies=("anomaly", "sum")
    ).sort_values(["risk", "anomalies"], ascending=False).head(5).reset_index()
    recent = result[result["anomaly"]].head(6)
    return {
        **summary_for(frame, method),
        "trend": [{"time": row.hour.isoformat(), "activities": int(row.activities), "anomalies": int(row.anomalies)} for row in trend.itertuples()],
        "top_users": profiles.to_dict(orient="records"),
        "recent_events": json.loads(recent.to_json(orient="records", date_format="iso")),
    }


@APP.get("/api/events")
def get_events(
    method: str = "isolation_forest",
    q: str = "",
    user_id: str = "",
    risk: str = "",
    since_hours: int = Query(0, ge=0, le=8760),
    limit: int = Query(10000, ge=1, le=10000),
) -> list[dict[str, Any]]:
    result = analyze(records(), method)
    if user_id:
        result = result[result["user_id"].astype(str).str.casefold() == user_id.casefold()]
    if q:
        mask = result.astype(str).apply(lambda col: col.str.contains(q, case=False, na=False, regex=False)).any(axis=1)
        result = result[mask]
    if since_hours:
        timestamps = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
        result = result[timestamps >= datetime.now(timezone.utc) - timedelta(hours=since_hours)]
    if risk:
        result = result[result["risk_level"].str.lower() == risk.lower()]
    return json.loads(result.head(limit).replace({np.nan: None}).to_json(orient="records", date_format="iso"))


@APP.get("/api/profiles")
def profiles(method: str = "isolation_forest") -> list[dict[str, Any]]:
    frame = records()
    result = analyze(frame, method)
    profiles = []
    for user, group in result.groupby("user_id"):
        dt = pd.to_datetime(group["timestamp"], utc=True, errors="coerce")
        failures = int((group["login_status"].str.lower() == "failed").sum())
        profiles.append({
            "user_id": user,
            "activities": len(group),
            "average_session": round(float(group["session_duration"].mean())),
            "typical_session": round(float(group["session_duration"].median())),
            "average_requests": round(float(group["request_count"].mean()), 1),
            "typical_requests": round(float(group["request_count"].median()), 1),
            "typical_transfer_bytes": round(float(group["data_transfer_bytes"].median())),
            "failed_logins": failures,
            "common_endpoint": str(group["endpoint"].mode().iloc[0]),
            "mean_activity_hour": round(float(dt.dt.hour.mean())),
            "anomalies": int(group["anomaly"].sum()),
            "max_risk": int(group["risk_score"].max()),
        })
    return sorted(profiles, key=lambda x: (x["max_risk"], x["anomalies"]), reverse=True)


@APP.post("/api/events/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(415, "Upload a .csv file.")
    content = await file.read(5_000_001)
    if len(content) > 5_000_000:
        raise HTTPException(413, "CSV files must be 5 MB or smaller.")
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, f"Could not read CSV: {exc}") from exc
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    if frame.columns.duplicated().any():
        raise HTTPException(422, "CSV contains duplicate column names.")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise HTTPException(422, f"CSV is missing required columns: {', '.join(sorted(missing))}")
    if frame.empty or len(frame) > 10000:
        raise HTTPException(422, "CSV must contain between 1 and 10,000 rows.")
    defaults = {
        "ip_address": "unknown", "login_status": "success", "method": "GET",
        "session_duration": 0, "request_count": 1, "response_status": 200,
        "data_transfer_bytes": 0, "user_agent": "unknown", "geo": "unknown", "label": "",
    }
    for col, value in defaults.items():
        if col not in frame:
            frame[col] = value
        else:
            frame[col] = frame[col].fillna(value)
    if "label" not in frame:
        frame["label"] = ""
    else:
        frame["label"] = frame["label"].fillna("")
    try:
        timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("timestamp values must all be valid.")
        for col in ["session_duration", "request_count", "response_status", "data_transfer_bytes"]:
            source = frame[col].replace(r"^\s*$", np.nan, regex=True)
            numeric = pd.to_numeric(source, errors="coerce")
            if (source.notna() & numeric.isna()).any():
                raise ValueError(f"{col} must contain numeric values.")
            numeric = numeric.fillna(defaults[col])
            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError(f"{col} must contain finite values.")
            frame[col] = numeric
        if (frame[["session_duration", "request_count", "data_transfer_bytes"]] < 0).any().any():
            raise ValueError("session duration, request count, and transfer size cannot be negative.")
        if ((frame["response_status"] < 100) | (frame["response_status"] > 599)).any():
            raise ValueError("response_status must be between 100 and 599.")
        if frame["user_id"].isna().any() or frame["endpoint"].isna().any():
            raise ValueError("user_id and endpoint cannot be empty.")
        frame["user_id"] = frame["user_id"].astype(str).str.strip()
        frame["endpoint"] = frame["endpoint"].astype(str).str.strip()
        if frame["user_id"].eq("").any() or frame["endpoint"].eq("").any():
            raise ValueError("user_id and endpoint cannot be empty.")
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, f"Invalid data in CSV: {exc}") from exc
    frame["timestamp"] = timestamps.astype(str)
    frame = frame.where(pd.notna(frame), None)
    with connect() as db:
        db.execute("DELETE FROM activities")
        db.executemany(
            """INSERT INTO activities
            (user_id,timestamp,ip_address,login_status,method,endpoint,session_duration,
            request_count,response_status,data_transfer_bytes,user_agent,geo,label)
            VALUES (:user_id,:timestamp,:ip_address,:login_status,:method,:endpoint,
            :session_duration,:request_count,:response_status,:data_transfer_bytes,:user_agent,:geo,:label)""",
            frame.to_dict(orient="records"),
        )
    return {"loaded": len(frame), "message": f"Analyzed {len(frame)} records from {file.filename}."}


class Simulation(BaseModel):
    scenario: str = "request_spike"
    requests: int = Field(80, ge=1, le=1000)
    failed_logins: int = Field(0, ge=0, le=100)
    session_duration: int = Field(900, ge=1, le=86400)
    data_transfer_bytes: int = Field(120000, ge=0, le=100000000)
    hour: int = Field(14, ge=0, le=23)
    method: str = "isolation_forest"


@APP.post("/api/simulate")
def simulate(payload: Simulation) -> dict[str, Any]:
    if payload.method not in METHODS:
        raise HTTPException(422, "Unknown detection method.")
    event_time = datetime.now(timezone.utc).replace(hour=payload.hour, minute=0, second=0, microsecond=0)
    row = {
        "id": -1, "user_id": "SIM-001", "timestamp": event_time.isoformat(), "ip_address": "192.0.2.250",
        "login_status": "failed" if payload.failed_logins else "success", "method": "GET",
        "endpoint": "/api/simulated", "session_duration": payload.session_duration,
        "request_count": payload.requests, "response_status": 401 if payload.failed_logins else 200,
        "data_transfer_bytes": payload.data_transfer_bytes, "user_agent": "SENTINELX local simulator",
        "geo": "Local simulation", "reviewed": 0,
    }
    frame = pd.concat([records(), pd.DataFrame([row])], ignore_index=True)
    analyzed = analyze(frame, payload.method)
    event = analyzed.iloc[-1].to_dict()
    return {"event": event, "baseline_count": len(frame) - 1, "method": payload.method}


class ReviewUpdate(BaseModel):
    reviewed: bool


class NoteInput(BaseModel):
    event_id: int
    note: str = Field(min_length=1, max_length=2000)


@APP.patch("/api/events/{event_id}/review")
def set_review(event_id: int, payload: ReviewUpdate) -> dict[str, bool]:
    with connect() as db:
        cur = db.execute("UPDATE activities SET reviewed=? WHERE id=?", (int(payload.reviewed), event_id))
    if not cur.rowcount:
        raise HTTPException(404, "Activity not found.")
    return {"reviewed": payload.reviewed}


@APP.get("/api/notes")
def get_notes() -> list[dict[str, Any]]:
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM investigation_notes ORDER BY id DESC")]


@APP.post("/api/notes")
def add_note(payload: NoteInput) -> dict[str, Any]:
    note = payload.note.strip()
    if not note:
        raise HTTPException(422, "Investigation note cannot be blank.")
    with connect() as db:
        if not db.execute("SELECT 1 FROM activities WHERE id=?", (payload.event_id,)).fetchone():
            raise HTTPException(404, "Activity not found.")
        cur = db.execute("INSERT INTO investigation_notes(event_id,note,created_at) VALUES(?,?,?)",
                         (payload.event_id, note, datetime.now(timezone.utc).isoformat()))
        note_id = cur.lastrowid
    return {"id": note_id, "event_id": payload.event_id, "note": note}


@APP.get("/api/export.csv")
def export_csv(method: str = "isolation_forest") -> Response:
    result = analyze(records(), method)
    for column in result.columns:
        if result[column].dtype == object or pd.api.types.is_string_dtype(result[column].dtype):
            result[column] = result[column].map(
                lambda value: f"'{value}" if isinstance(value, str) and value.lstrip(" \t\r\n")[:1] in {"=", "+", "-", "@"} else value
            )
    return Response(result.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=sentinelx-activity.csv"})


@APP.get("/api/dataset.csv")
def dataset_csv() -> Response:
    columns = [
        "user_id", "timestamp", "ip_address", "login_status", "method", "endpoint",
        "session_duration", "request_count", "response_status", "data_transfer_bytes",
        "user_agent", "geo",
    ]
    frame = records()
    return Response(
        frame[columns].to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sentinelx-dataset.csv"'},
    )


@APP.get("/api/report.pdf")
def report_pdf(method: str = "isolation_forest") -> FileResponse:
    if method not in METHODS:
        raise HTTPException(422, "Unknown detection method.")
    frame = records()
    analyzed = analyze(frame, method)
    summary = summary_for(frame, method)
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=landscape(A4), title="SENTINELX Activity Report")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("SENTINELX | Security Intelligence Report", styles["Title"]),
        Paragraph("Behavioral anomaly analysis · Educational indicator, not attack confirmation", styles["Normal"]),
        Spacer(1, 14),
        Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Method: {method.replace('_', ' ').title()}", styles["Normal"]),
        Spacer(1, 10),
    ]
    story.append(Paragraph("Risk distribution", styles["Heading2"]))
    data = [["Activities", "Normal", "Anomalies", "High / Critical risk", "Active users", "Detection rate"]]
    data.append([summary["total"], summary["normal"], summary["anomalies"], summary["high_risk"],
                 summary["active_users"], f'{summary["detection_rate"]}%'])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#122139")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#ccd5e2")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
    ]))
    story += [table, Spacer(1, 12)]
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing

    chart = Drawing(460, 150)
    bars = VerticalBarChart()
    bars.x, bars.y, bars.width, bars.height = 45, 28, 380, 105
    risk_levels = ["Low", "Medium", "High", "Critical"]
    bars.data = [[summary["risk_distribution"][level] for level in risk_levels]]
    bars.categoryAxis.categoryNames = risk_levels
    bars.categoryAxis.labels.fontSize = 8
    bars.categoryAxis.labels.fillColor = colors.HexColor("#40536a")
    bars.valueAxis.valueMin = 0
    bars.valueAxis.valueMax = max(1, max(summary["risk_distribution"].values()))
    bars.valueAxis.valueStep = max(1, int(bars.valueAxis.valueMax / 4))
    bars.valueAxis.labels.fontSize = 7
    bars.bars[0].fillColor = colors.HexColor("#50cfc2")
    chart.add(bars)
    story += [chart, Spacer(1, 14), Paragraph("Behavioral profile summary", styles["Heading2"])]
    users = analyzed.groupby("user_id").agg(
        events=("id", "count"), anomalies=("anomaly", "sum"),
        average_requests=("request_count", "mean"), failed_logins=("login_status", lambda values: (values.str.lower() == "failed").sum()),
        average_session=("session_duration", "mean"),
        risk=("risk_score", "max"),
    ).sort_values(["risk", "anomalies"], ascending=False).head(8)
    profile_rows = [["User", "Events", "Flagged", "Avg requests", "Failed logins", "Avg session (s)", "Max risk"]]
    profile_rows.extend([
        [str(user), int(row.events), int(row.anomalies), f"{row.average_requests:.1f}",
         int(row.failed_logins), f"{row.average_session:.0f}", int(row.risk)]
        for user, row in users.iterrows()
    ])
    profile_table = Table(profile_rows, repeatRows=1)
    profile_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#122139")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#ccd5e2")),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [profile_table, Spacer(1, 14), Paragraph("Method comparison", styles["Heading2"])]
    comparison_rows = [["Method", "Flagged", "Runtime (ms)", "Precision / Recall / F1"]]
    for candidate in sorted(METHODS):
        candidate_result = analyze(frame, candidate)
        evaluation = evaluation_summary(frame, candidate_result)
        metrics = "Not available"
        if evaluation and evaluation["precision"] is not None:
            metrics = f'{evaluation["precision"]} / {evaluation["recall"]} / {evaluation["f1"]}'
        comparison_rows.append([
            candidate.replace("_", " ").title(), int(candidate_result["anomaly"].sum()),
            f'{candidate_result.attrs.get("detection_time_ms", 0):.2f}', metrics,
        ])
    comparison_table = Table(comparison_rows, colWidths=[150, 65, 85, 170], repeatRows=1)
    comparison_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#122139")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#ccd5e2")),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [comparison_table, Spacer(1, 14), Paragraph("Highest-risk activity indicators", styles["Heading2"])]
    evaluation = summary["evaluation"]
    if evaluation and evaluation["precision"] is not None:
        story += [Paragraph(
            f"Ground-truth evaluation on {evaluation['valid_labels']} labeled records — "
            f"precision {evaluation['precision']}, recall {evaluation['recall']}, "
            f"F1 {evaluation['f1']}; confusion matrix (normal/anomaly): {evaluation['confusion_matrix']}.",
            styles["Normal"],
        ), Spacer(1, 8)]
    top = analyzed.sort_values(["risk_score", "score"], ascending=False).head(12)
    rows = [["ID", "User", "Timestamp", "Endpoint", "Risk", "Behavioral indicator"]]
    for row in top.itertuples():
        rows.append([str(row.id), row.user_id, str(row.timestamp)[:19], row.endpoint,
                     f"{row.risk_level} · {row.risk_score}", Paragraph(str(row.explanation), styles["BodyText"])])
    event_table = Table(rows, colWidths=[35, 55, 110, 110, 90, 300], repeatRows=1)
    event_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#122139")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#ccd5e2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 7),
    ]))
    story += [event_table, Spacer(1, 12), Paragraph("Suggested review steps", styles["Heading2"]),
              Paragraph("1. Validate flagged records against trusted application logs and expected activity. "
                        "2. Check whether request volume, session length, failed logins, and transfer volumes match known workflows. "
                        "3. Document the evidence and mark the event reviewed only after a human assessment.", styles["BodyText"]),
              Spacer(1, 12),
              Paragraph("Interpretation: unsupervised anomaly scores rank unusual observations in this dataset. "
                        "They are not probabilities, validated accuracy metrics, or proof of malicious intent. "
                        "Review context and corroborate indicators before taking action.", styles["Italic"])]
    doc.build(story)
    output.seek(0)
    return Response(
        output.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="sentinelx-security-report.pdf"'},
    )


@APP.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "frontend" / "index.html")


APP.mount("/assets", StaticFiles(directory=ROOT / "frontend"), name="assets")
