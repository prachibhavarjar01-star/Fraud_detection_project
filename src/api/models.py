"""
Pydantic request and response models for the Fraud Detection API.

These schemas validate incoming API requests and ensure that responses
match the output returned by FraudPredictor.
"""

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# Request Models
# ============================================================

class TransactionRequest(BaseModel):
    """
    Input schema for a single transaction.

    The fraud model uses many features, so only the important fields
    are defined explicitly. Any additional transaction features are
    accepted and passed to the predictor.
    """

    TransactionID: Optional[int] = Field(
        default=None,
        description="Unique transaction identifier"
    )

    TransactionAmt: float = Field(
        ...,
        gt=0,
        description="Transaction amount; must be greater than zero"
    )

    ProductCD: Optional[str] = Field(
        default=None,
        description="Product code such as W, H, C, S, or R"
    )

    card1: Optional[float] = Field(
        default=None,
        description="Primary card identifier"
    )

    card2: Optional[float] = Field(
        default=None,
        description="Secondary card identifier"
    )

    card3: Optional[float] = Field(
        default=None,
        description="Additional card-related feature"
    )

    card4: Optional[str] = Field(
        default=None,
        description="Card network such as visa or mastercard"
    )

    card6: Optional[str] = Field(
        default=None,
        description="Card type such as credit or debit"
    )

    P_emaildomain: Optional[str] = Field(
        default=None,
        description="Purchaser email domain"
    )

    R_emaildomain: Optional[str] = Field(
        default=None,
        description="Recipient email domain"
    )

    DeviceType: Optional[str] = Field(
        default=None,
        description="Device type used for the transaction"
    )

    DeviceInfo: Optional[str] = Field(
        default=None,
        description="Device information"
    )

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "TransactionID": 100001,
                "TransactionAmt": 125.50,
                "ProductCD": "W",
                "card1": 12695,
                "card4": "visa",
                "card6": "debit",
                "P_emaildomain": "gmail.com"
            }
        }
    )


class BatchTransactionRequest(BaseModel):
    """
    Request schema for batch transaction scoring.
    """

    transactions: list[TransactionRequest] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of transactions; maximum batch size is 1000"
    )


# ============================================================
# SHAP Explanation Model
# ============================================================

class FeatureContribution(BaseModel):
    """
    One SHAP feature contribution returned by FraudPredictor.
    """

    feature: str = Field(
        ...,
        description="Feature name"
    )

    shap_value: float = Field(
        ...,
        description="SHAP contribution of the feature"
    )

    direction: str = Field(
        ...,
        description=(
            "Whether the feature increases or decreases fraud risk"
        )
    )

    feature_value: Optional[Any] = Field(
        default=None,
        description="Actual feature value used for prediction"
    )

    model_config = ConfigDict(extra="allow")


# ============================================================
# Prediction Response Models
# ============================================================

class PredictionResponse(BaseModel):
    """
    Response schema matching FraudPredictor.predict().
    """

    transaction_id: Optional[int] = Field(
        default=None,
        description="Transaction identifier"
    )

    fraud_probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Predicted probability of fraud"
    )

    is_fraud_prediction: bool = Field(
        ...,
        description="True when probability exceeds the model threshold"
    )

    threshold_used: float = Field(
        ...,
        ge=0,
        le=1,
        description="Threshold used for fraud classification"
    )

    confidence_level: str = Field(
        ...,
        description="Prediction confidence level"
    )

    model_version: Optional[str] = Field(
        default=None,
        description="Version of the production model"
    )

    latency_ms: Optional[float] = Field(
        default=None,
        ge=0,
        description="Prediction latency in milliseconds"
    )

    shap_top_features: Optional[list[FeatureContribution]] = Field(
        default=None,
        description="Top SHAP feature contributions"
    )

    business_narrative: Optional[str] = Field(
        default=None,
        description="Human-readable explanation of the prediction"
    )

    model_config = ConfigDict(extra="allow")


class BatchPredictionResponse(BaseModel):
    """
    Response schema for the batch prediction endpoint.
    """

    count: int = Field(
        ...,
        ge=0,
        description="Number of predictions returned"
    )

    predictions: list[dict[str, Any]] = Field(
        ...,
        description="Batch prediction results"
    )

    model_config = ConfigDict(extra="allow")


# ============================================================
# System Response Models
# ============================================================

class HealthResponse(BaseModel):
    """
    Response schema for the health endpoint.
    """

    status: str

    model_loaded: bool

    model_version: Optional[str] = None

    model_config = ConfigDict(extra="allow")


class ModelInfoResponse(BaseModel):
    """
    Response schema for model metadata.

    Extra fields are allowed because model_metadata.json may contain
    additional metrics or project-specific information.
    """

    model_name: Optional[str] = None

    model_version: Optional[str] = None

    training_date: Optional[str] = None

    framework: Optional[str] = None

    n_features: Optional[int] = None

    threshold: Optional[float] = None

    test_metrics: Optional[dict[str, Any]] = None

    model_config = ConfigDict(extra="allow")