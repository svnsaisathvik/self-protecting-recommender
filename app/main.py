"""Movie recommender web service (FastAPI).

Endpoints
    GET  /                      web page (shows the build version)
    GET  /recommend?user_id=&n= top-N movies for a user
    POST /feedback              a movie click (logged only, no database)
    GET  /users                 sample users for the page
    GET  /version               build number, commit, track, pod
    GET  /health                liveness probe
    GET  /ready                 readiness probe (model loaded)

Run locally:  uvicorn main:app --port 8000 --no-access-log
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

import config
import faults as faults_mod
from logging_json import log_event
from model import ItemKNNModel

QUIET_PATHS = {"/health", "/ready", "/favicon.ico"}  # probes: not logged, would skew stats


class State:
    model: ItemKNNModel | None = None
    faults: faults_mod.Faults = faults_mod.Faults()


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.faults = faults_mod.load(config.FAULTS_PATH)
    try:
        state.model = ItemKNNModel.load(config.MODEL_PATH)
        log_event("startup", users=state.model.n_users, movies=state.model.n_items,
                  faults_enabled=state.faults.any_enabled)
    except FileNotFoundError:
        log_event("startup_failed", level=logging.ERROR,
                  error=f"model file not found: {config.MODEL_PATH} (run train.py)")
    yield
    log_event("shutdown")


app = FastAPI(title="Movie Recommender", version=config.APP_VERSION, lifespan=lifespan)


# --------------------------------------------------------------------- middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    req_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    error = None
    try:
        response = await call_next(request)
    except Exception as exc:  # any crash becomes a clean 500 and a log line
        error = f"{type(exc).__name__}: {exc}"
        response = JSONResponse({"detail": "internal server error", "request_id": req_id}, status_code=500)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    response.headers["X-Request-ID"] = req_id
    response.headers["X-App-Version"] = config.APP_VERSION
    response.headers["X-Track"] = config.TRACK

    if request.url.path not in QUIET_PATHS:
        user = getattr(request.state, "user_id", None) or request.query_params.get("user_id")
        fields = dict(req=req_id, method=request.method, ep=request.url.path,
                      user=_to_int(user), status=response.status_code, latency_ms=latency_ms)
        fields.update(getattr(request.state, "log_extra", {}))
        if error:
            fields["error"] = error
        log_event("request", level=logging.ERROR if response.status_code >= 500 else logging.INFO, **fields)
    return response


def _to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------ routes
@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html = (config.BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    return (html.replace("{{VERSION}}", config.APP_VERSION)
                .replace("{{COMMIT}}", config.GIT_COMMIT)
                .replace("{{TRACK}}", config.TRACK)
                .replace("{{POD}}", config.POD_NAME))


@app.get("/recommend")
def recommend(request: Request,
              user_id: int = Query(..., ge=1, description="MovieLens user id"),
              n: int = Query(config.DEFAULT_TOP_N, ge=1, le=config.MAX_TOP_N)) -> dict:
    model = _require_model()
    f = state.faults
    if f.extra_latency_s():
        time.sleep(f.extra_latency_s())
    if f.should_fail():
        raise RuntimeError("recommendation scoring failed")

    movies, cold_start = model.recommend(user_id, n)
    request.state.log_extra = {"cold_start": cold_start, "results": len(movies)}
    return {
        "user_id": user_id,
        "cold_start": cold_start,
        "recommendations": movies,
        "because_you_liked": model.liked_by(user_id, 5),
        "served_by": _served_by(),
    }


class Feedback(BaseModel):
    user_id: int = Field(..., ge=1)
    movie_id: int = Field(..., ge=1)
    action: str = Field("click", max_length=20)


@app.post("/feedback")
def feedback(request: Request, fb: Feedback) -> dict:
    request.state.user_id = fb.user_id
    request.state.log_extra = {"movie": fb.movie_id, "action": fb.action}
    return {"ok": True}


@app.get("/users")
def users(n: int = Query(30, ge=1, le=200)) -> dict:
    return {"users": _require_model().sample_users(n)}


@app.get("/version")
def version() -> dict:
    return _served_by()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> JSONResponse:
    if state.model is None:
        return JSONResponse({"status": "not ready", "reason": "model not loaded"}, status_code=503)
    return JSONResponse({"status": "ready"})


# ----------------------------------------------------------------------- helpers
def _require_model() -> ItemKNNModel:
    if state.model is None:
        raise RuntimeError("model not loaded")
    return state.model


def _served_by() -> dict:
    return {"version": config.APP_VERSION, "commit": config.GIT_COMMIT,
            "track": config.TRACK, "pod": config.POD_NAME}
