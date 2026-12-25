"""FastAPI service. Request text is never logged, not even when a request fails."""

import time
import traceback
import uuid
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import DOMAINS, ServeConfig
from ..errors import InputError
from ..logs import EventLogger
from .predictor import FraudPredictor

log = EventLogger("api")
DomainName = Literal[DOMAINS]


class PredictionOut(BaseModel):
    domain: DomainName
    domain_confidence: float | None
    fraud_probability: float
    threshold: float
    is_fraud: bool


class PredictResponse(BaseModel):
    predictions: list[PredictionOut]


def create_app(predictor: FraudPredictor, cfg: ServeConfig) -> FastAPI:
    class PredictRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")

        texts: list[Annotated[str, Field(min_length=1, max_length=cfg.max_chars)]] = Field(
            min_length=1, max_length=cfg.max_texts
        )

    app = FastAPI(title="Fraud Detector")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(InputError)
    async def invalid_input(_: Request, exc: InputError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    def run(texts: list[str], domain: str | None) -> PredictResponse:
        started = time.perf_counter()
        try:
            predictions = predictor.predict(texts, domain)
        except InputError:
            raise
        except Exception as exc:
            # Handled here, not in a catch-all handler: Starlette re-raises after those, and the
            # server would then log the exception message, which could quote the request.
            error_id = uuid.uuid4().hex
            log.warning(
                "request_failed",
                error_id=error_id,
                error=type(exc).__name__,
                trace=traceback.format_tb(exc.__traceback__),
            )
            raise HTTPException(500, f"Internal error {error_id}") from None
        log.info(
            "predicted",
            texts=len(texts),
            domain=domain or "auto",
            ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return PredictResponse(predictions=[PredictionOut(**p.to_dict()) for p in predictions])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "domains": list(DOMAINS)}

    # Plain ``def``: inference blocks, so FastAPI runs it in a worker thread.
    @app.post("/v1/predict")
    def predict(body: PredictRequest) -> PredictResponse:
        """Detect each text's domain, then score it."""
        return run(body.texts, None)

    @app.post("/v1/predict/{domain}")
    def predict_in_domain(domain: DomainName, body: PredictRequest) -> PredictResponse:
        """Score texts known to belong to one domain."""
        return run(body.texts, domain)

    return app
