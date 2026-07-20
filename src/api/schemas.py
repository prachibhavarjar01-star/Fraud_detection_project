from pydantic import BaseModel
from typing import List, Optional


# Single transaction input
class TransactionRequest(BaseModel):

    # Put your actual 431 feature names here
    # Example features
    TransactionDT: float
    TransactionAmt: float
    ProductCD: str
    card1: float
    card2: Optional[float] = None
    card3: Optional[float] = None
    card4: Optional[str] = None
    card5: Optional[float] = None
    card6: Optional[str] = None


# Prediction response
class PredictionResponse(BaseModel):

    prediction: int
    fraud_probability: float
    risk_level: str
    explanation: Optional[dict] = None



# Batch request
class BatchTransactionRequest(BaseModel):

    transactions: List[TransactionRequest]



# Health response

class HealthResponse(BaseModel):

    status: str



# Model info response

class ModelInfoResponse(BaseModel):

    model_name: str
    model_version: str
    training_date: str
    framework: str
    n_features: int
    threshold: float