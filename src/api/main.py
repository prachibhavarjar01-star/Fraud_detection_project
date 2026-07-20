# ============================================================
# FASTAPI APPLICATION FOR IEEE-CIS FRAUD DETECTION
# ============================================================

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict

import pandas as pd
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.dependencies import (
    clear_predictor,
    get_predictor,
    load_predictor,
    predictor_is_loaded,
)
from src.api.models import (
    BatchPredictionResponse,
    BatchTransactionRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    TransactionRequest,
)
from src.features.fraud_predictor import FraudPredictor


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

logger = logging.getLogger(
    "fraud_detection_api"
)


# ============================================================
# PYDANTIC MODEL TO DICTIONARY
# ============================================================

def model_to_dict(
    model: Any
) -> Dict[str, Any]:
    """
    Supports both Pydantic version 1 and version 2.
    """

    if hasattr(
        model,
        "model_dump"
    ):
        return model.model_dump(
            exclude_none=True
        )

    return model.dict(
        exclude_none=True
    )


# ============================================================
# APPLICATION STARTUP AND SHUTDOWN
# ============================================================

@asynccontextmanager
async def lifespan(
    app: FastAPI
):
    """
    Code before yield runs at startup.
    Code after yield runs at shutdown.
    """

    logger.info(
        "Starting Fraud Detection API..."
    )

    predictor = load_predictor()

    app.state.predictor = predictor

    logger.info(
        "Fraud Detection API started successfully."
    )

    yield

    logger.info(
        "Shutting down Fraud Detection API..."
    )

    clear_predictor()


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="IEEE-CIS Fraud Detection API",
    description=(
        "REST API for single and batch fraud prediction "
        "using an XGBoost model."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ============================================================
# CORS MIDDLEWARE
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST LOGGING MIDDLEWARE
# ============================================================

@app.middleware("http")
async def request_logging_middleware(
    request: Request,
    call_next
):
    """
    Log request method, path, status and processing time.
    """

    request_id = str(
        uuid.uuid4()
    )

    start_time = time.perf_counter()

    logger.info(
        "Request started | id=%s | method=%s | path=%s",
        request_id,
        request.method,
        request.url.path,
    )

    response = await call_next(
        request
    )

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response.headers[
        "X-Request-ID"
    ] = request_id

    response.headers[
        "X-Process-Time-MS"
    ] = f"{elapsed_ms:.2f}"

    logger.info(
        (
            "Request completed | id=%s | "
            "status=%s | latency_ms=%.2f"
        ),
        request_id,
        response.status_code,
        elapsed_ms,
    )

    return response


# ============================================================
# EXCEPTION HANDLERS
# ============================================================

@app.exception_handler(
    RequestValidationError
)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    """
    Pydantic request validation errors.
    """

    return JSONResponse(
        status_code=422,
        content={
            "error": "Request validation failed",
            "details": exc.errors(),
            "path": request.url.path,
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):
    """
    Handle uncaught exceptions without exposing a traceback.
    """

    logger.exception(
        "Unhandled error on path: %s",
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": (
                "An unexpected error occurred while "
                "processing the request."
            ),
        },
    )


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get(
    "/",
    tags=["System"],
)
async def root():
    """
    API landing page.
    """

    return {
        "service": "IEEE-CIS Fraud Detection API",
        "version": "1.0.0",
        "status": "running",
        "swagger_docs": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "single_prediction": "/predict",
        "batch_prediction": "/predict-batch",
    }


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
async def health():
    """
    Verify that the API and predictor are ready.
    """

    loaded = predictor_is_loaded()

    if not loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FraudPredictor is not loaded.",
        )

    predictor = get_predictor()

    metadata = getattr(
        predictor,
        "metadata",
        {}
    )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": metadata.get(
            "model_version"
        ),
    }


# ============================================================
# MODEL INFO ENDPOINT
# ============================================================

@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["System"],
)
async def model_info(
    predictor: FraudPredictor = Depends(
        get_predictor
    ),
):
    """
    Return model metadata.
    """

    try:
        if hasattr(
            predictor,
            "get_model_info"
        ):
            return predictor.get_model_info()

        metadata = getattr(
            predictor,
            "metadata",
            None
        )

        if metadata is None:
            raise ValueError(
                "Model metadata is unavailable."
            )

        return metadata

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unable to return model information."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not retrieve model information."
            ),
        ) from exc


# ============================================================
# SINGLE PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
)
async def predict_transaction(
    transaction: TransactionRequest,
    explain: bool = Query(
        default=True,
        description=(
            "Include SHAP explanation and "
            "business narrative."
        ),
    ),
    predictor: FraudPredictor = Depends(
        get_predictor
    ),
):
    """
    Predict fraud risk for one transaction.
    """

    transaction_data = model_to_dict(
        transaction
    )

    transaction_id = transaction_data.get(
        "TransactionID"
    )

    start_time = time.perf_counter()

    try:
        transaction_df = pd.DataFrame(
            [transaction_data]
        )

        result = predictor.predict(
            transaction_df,
            explain=explain,
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            (
                "Prediction successful | "
                "TransactionID=%s | latency_ms=%.2f"
            ),
            transaction_id,
            elapsed_ms,
        )

        return result

    except ValueError as exc:
        logger.warning(
            "Invalid transaction %s: %s",
            transaction_id,
            exc,
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Prediction failed for TransactionID=%s",
            transaction_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc


# ============================================================
# BATCH PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    tags=["Predictions"],
)
async def predict_batch(
    batch: BatchTransactionRequest,
    explain: bool = Query(
        default=False,
        description=(
            "Include SHAP explanations. "
            "This may be slower."
        ),
    ),
    predictor: FraudPredictor = Depends(
        get_predictor
    ),
):
    """
    Predict fraud risk for up to 1000 transactions.
    """

    batch_size = len(
        batch.transactions
    )

    if batch_size > 1000:
        raise HTTPException(
            status_code=400,
            detail=(
                "Maximum batch size is "
                "1000 transactions."
            ),
        )

    start_time = time.perf_counter()

    try:
        transaction_records = [
            model_to_dict(transaction)
            for transaction in batch.transactions
        ]

        transactions_df = pd.DataFrame(
            transaction_records
        )

        results_df = predictor.predict_batch(
            transactions_df,
            explain=explain,
        )

        if not isinstance(
            results_df,
            pd.DataFrame
        ):
            results_df = pd.DataFrame(
                results_df
            )

        # Replace NaN values with None for JSON conversion.
        results_df = results_df.astype(
            object
        ).where(
            pd.notnull(results_df),
            None,
        )

        predictions = results_df.to_dict(
            orient="records"
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            (
                "Batch prediction successful | "
                "count=%s | latency_ms=%.2f"
            ),
            batch_size,
            elapsed_ms,
        )

        return {
            "count": len(predictions),
            "predictions": predictions,
        }

    except ValueError as exc:
        logger.warning(
            "Invalid batch: %s",
            exc,
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Batch prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed.",
        ) from exc