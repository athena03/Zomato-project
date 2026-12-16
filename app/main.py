"""FastAPI service. It loads the saved Part B pipelines once at start-up and applies the Part D guards in /support/ask.

Both pipelines start with build_features (a FunctionTransformer that carries the TRAINING restaurant counts),
so serving calls exactly the function used in training and never recomputes anything from request data.
"""
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import CancelResponse, EtaResponse, OrderRequest, SupportRequest, SupportResponse
from guardrails.input_guard import check_injection, harmful_policy
from guardrails.output_guard import mask_output
from mlops.monitoring import Monitor
from src.features import CATEGORICAL, NUMERIC  # noqa: F401  (src.features must be importable to unpickle the pipelines)

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
REFUSAL = "I don't have information about that. Please contact support."
DISTANCE_BANDS = [(0, 3, "short (<=3 km)"), (3, 5, "medium (3-5 km)"), (5, float("inf"), "long (>5 km)")]

monitor = Monitor()


def file_version(path, prefix):
    with open(path, "rb") as fh:
        return f"{prefix}-{hashlib.sha256(fh.read()).hexdigest()[:8]}"


def distance_band(distance):
    if distance is None or pd.isna(distance):
        return "distance missing"
    for low, high, label in DISTANCE_BANDS:
        if low <= distance <= high and not (distance == low and low > 0):
            return label
    return DISTANCE_BANDS[-1][2]


def eta_band_coverage(eta_pipeline):
    """Confidence for an ETA: the share of TEST orders in the same distance band whose estimate was within 10 minutes.
    A regression has no probability, so this band-level reliability is the honest 'confidence' to log."""
    if not os.path.exists("data/test.csv"):
        return {}
    test = pd.read_csv("data/test.csv")
    err = np.abs(test["delivery_time_min"].to_numpy() - eta_pipeline.predict(test))
    bands = test["distance_km"].map(distance_band)
    return {b: float(np.mean(err[(bands == b).to_numpy()] <= 10)) for b in bands.unique()}


def load_support_assistant():
    """Retriever and local model for /support/ask; None when the Chroma store or model is not available."""
    try:
        from app.assistant import get_retriever, load_settings
        from app.llm import get_llm
        retriever = get_retriever()
        method, threshold = load_settings()
        return {"retriever": retriever, "method": method, "threshold": threshold, "llm": get_llm()}
    except Exception as exc:  # no chroma_store, no embedding model: the endpoint then refuses
        print(f"[startup] support assistant unavailable ({type(exc).__name__}: {exc}); /support/ask will refuse")
        return None


@asynccontextmanager
async def lifespan(app):
    """Load every model ONCE, at start-up."""
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    with open(THRESHOLD_PATH, encoding="utf-8") as fh:
        threshold = json.load(fh)["threshold"]
    app.state.store = {
        "eta": eta, "cancel": cancel, "threshold": float(threshold),
        "eta_version": file_version(ETA_PATH, "eta"), "cancel_version": file_version(CANCEL_PATH, "cancel"),
        "eta_coverage": eta_band_coverage(eta), "support": load_support_assistant()}
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_errors(request: Request, exc: RequestValidationError):
    monitor.record_error()
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(Exception)
async def unexpected_errors(request: Request, exc: Exception):
    monitor.record_error()
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    s = request.app.state.store
    final = lambda p: p.steps[-1][1]  # noqa: E731
    support = s["support"]
    return {
        "eta_model": {"name": type(final(s["eta"])).__name__, "params": final(s["eta"]).get_params(),
                      "version": s["eta_version"], "artefact": ETA_PATH},
        "cancel_risk_model": {"name": type(final(s["cancel"])).__name__, "version": s["cancel_version"],
                              "artefact": CANCEL_PATH, "threshold": s["threshold"]},
        "support_assistant": ({"retriever": support["method"], "similarity_threshold": support["threshold"],
                               "generator": support["llm"].name if support["llm"] else "deterministic stub"}
                              if support else "unavailable (Chroma store or models not present)"),
        "request_fields": list(OrderRequest.model_fields),
        "model_features": {"numeric": NUMERIC, "categorical": CATEGORICAL},
        "pipeline_first_step": "build_features (training restaurant counts stored inside)"}


@app.get("/metrics")
def metrics():
    return monitor.snapshot()


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: OrderRequest, request: Request):
    start = time.perf_counter()
    s = request.app.state.store
    eta = float(s["eta"].predict(order.to_frame())[0])
    band = distance_band(order.distance_km)
    monitor.record_prediction("/predict/eta", s["eta_version"], round(eta, 3), None if s["eta_coverage"].get(band) is None else round(s["eta_coverage"][band], 4),
                              (time.perf_counter() - start) * 1000)
    return {"eta_minutes": eta, "model_version": s["eta_version"]}


@app.post("/predict/cancel-risk", response_model=CancelResponse)
def predict_cancel(order: OrderRequest, request: Request):
    start = time.perf_counter()
    s = request.app.state.store
    probability = float(s["cancel"].predict_proba(order.to_frame())[0, 1])
    flag = int(probability >= s["threshold"])
    confidence = max(probability, 1 - probability)
    monitor.record_prediction("/predict/cancel-risk", s["cancel_version"], round(probability, 6), round(confidence, 6),
                              (time.perf_counter() - start) * 1000, flag=flag)
    return {"cancel_probability": probability, "flag": flag, "threshold": s["threshold"],
            "model_version": s["cancel_version"]}


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(body: SupportRequest, request: Request):
    """Order of defences: injection guard, harmful-content policy, similarity threshold, grounded answer, output guard.
    The question text is never logged."""
    from app.assistant import answer as grounded_answer
    start = time.perf_counter()
    support = request.app.state.store["support"]
    llm = support["llm"] if support else None
    decisions = {"injection": None, "harmful_content": None, "similarity": None, "output_guard": []}
    text, refused, sources, similarity = REFUSAL, True, [], None

    injection = check_injection(body.question, llm)
    decisions["injection"] = {"level1_match": injection["level1_match"], "level2": injection["level2"],
                              "blocked": bool(injection["combined"])}
    category, action, canned = harmful_policy(body.question)
    decisions["harmful_content"] = {"category": category, "action": action}

    if injection["combined"]:
        decisions["outcome"] = "refused by the input guard (prompt injection)"
    elif category != "none":
        text, refused = canned, action == "block"
        decisions["outcome"] = f"harmful-content policy: {action}"
    elif support is None:
        decisions["outcome"] = "refused: knowledge base or models unavailable in this deployment"
    else:
        result = grounded_answer(body.question, retriever=support["retriever"], llm=llm,
                                 threshold=support["threshold"], method=support["method"])
        text, refused, sources, similarity = result["answer"], result["refused"], result["sources"], result["top_similarity"]
        decisions["similarity"] = {"top_similarity": round(float(similarity), 4), "threshold": support["threshold"],
                                   "passed": not refused}
        decisions["outcome"] = "refused by the similarity threshold" if refused else f"answered by {result['generated_by']}"

    text, actions = mask_output(text)
    decisions["output_guard"] = actions
    monitor.record_prediction("/support/ask", f"rag-{support['method']}" if support else "rag-unavailable",
                              "refused" if refused else "answered",
                              None if similarity is None else round(float(similarity), 4),
                              (time.perf_counter() - start) * 1000)
    return {"answer": text, "refused": refused, "sources": sources, "guardrails": decisions}
