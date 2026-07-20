# ============================================================
# FRAUD PREDICTOR
# ============================================================

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd


class FraudPredictor:
    """
    Loads production artifacts and provides single and batch
    fraud predictions.
    """

    def __init__(self, artifacts_dir):
        """
        Parameters
        ----------
        artifacts_dir:
            Directory containing:
            - model.pkl
            - frequency_maps.pkl
            - feature_cols.json
            - model_metadata.json
        """

        self.artifacts_dir = Path(
            artifacts_dir
        ).resolve()

        if not self.artifacts_dir.exists():
            raise FileNotFoundError(
                "Artifacts directory does not exist: "
                f"{self.artifacts_dir}"
            )

        # ----------------------------------------------------
        # Artifact paths
        # ----------------------------------------------------

        self.model_path = (
            self.artifacts_dir / "model.pkl"
        )

        self.frequency_maps_path = (
            self.artifacts_dir / "frequency_maps.pkl"
        )

        self.feature_cols_path = (
            self.artifacts_dir / "feature_cols.json"
        )

        self.metadata_path = (
            self.artifacts_dir / "model_metadata.json"
        )

        # ----------------------------------------------------
        # Validate required files
        # ----------------------------------------------------

        required_files = [
            self.model_path,
            self.frequency_maps_path,
            self.feature_cols_path,
            self.metadata_path,
        ]

        missing_files = [
            str(path)
            for path in required_files
            if not path.exists()
        ]

        if missing_files:
            raise FileNotFoundError(
                "Missing model artifacts:\n"
                + "\n".join(missing_files)
            )

        # ----------------------------------------------------
        # Load artifacts
        # ----------------------------------------------------

        self.model = joblib.load(
            self.model_path
        )

        self.frequency_maps = joblib.load(
            self.frequency_maps_path
        )

        with open(
            self.feature_cols_path,
            "r",
            encoding="utf-8",
        ) as file:
            self.feature_cols = json.load(
                file
            )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8",
        ) as file:
            self.metadata = json.load(
                file
            )

        # ----------------------------------------------------
        # Model configuration
        # ----------------------------------------------------

        self.threshold = float(
            self.metadata.get(
                "threshold",
                0.5,
            )
        )

        self.model_version = self.metadata.get(
            "model_version",
            "unknown",
        )

        self.confidence_thresholds = {
            "VERY_HIGH": 0.95,
            "HIGH": 0.85,
            "MEDIUM": 0.70,
            "LOW": 0.50,
        }

        # SHAP is optional. API still works if it cannot load.
        self.explainer = None

        try:
            import shap

            self.explainer = shap.TreeExplainer(
                self.model
            )

        except Exception:
            self.explainer = None

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def _validate_input(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Validate prediction input.
        """

        if not isinstance(
            df,
            pd.DataFrame,
        ):
            raise ValueError(
                "Input must be a pandas DataFrame."
            )

        if df.empty:
            raise ValueError(
                "Input DataFrame cannot be empty."
            )

        if "TransactionAmt" in df.columns:
            amount = pd.to_numeric(
                df["TransactionAmt"],
                errors="coerce",
            )

            if amount.isna().any():
                raise ValueError(
                    "TransactionAmt must be numeric."
                )

            if (amount < 0).any():
                raise ValueError(
                    "TransactionAmt cannot be negative."
                )

    # ========================================================
    # FEATURE PREPARATION
    # ========================================================

    def _encode_categoricals(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply saved frequency encoding maps.
        """

        encoded_df = df.copy()

        for column, frequency_map in (
            self.frequency_maps.items()
        ):
            if column in encoded_df.columns:
                encoded_column = (
                    f"{column}_freq"
                )

                encoded_df[
                    encoded_column
                ] = (
                    encoded_df[column]
                    .map(frequency_map)
                    .fillna(0)
                    .astype(float)
                )

        return encoded_df

    def _select_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add missing model features and preserve the exact
        training feature order.
        """

        selected_df = df.copy()

        for column in self.feature_cols:
            if column not in selected_df.columns:
                selected_df[column] = np.nan

        selected_df = selected_df[
            self.feature_cols
        ]

        # XGBoost requires numeric input.
        for column in selected_df.columns:
            if not pd.api.types.is_numeric_dtype(
                selected_df[column]
            ):
                selected_df[column] = pd.to_numeric(
                    selected_df[column],
                    errors="coerce",
                )

        selected_df = selected_df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        return selected_df

    # ========================================================
    # CONFIDENCE LEVEL
    # ========================================================

    def _get_confidence_level(
        self,
        probability: float,
    ) -> str:
        """
        Convert probability to a readable confidence level.
        """

        fraud_confidence = max(
            probability,
            1.0 - probability,
        )

        if fraud_confidence >= 0.95:
            return "VERY_HIGH"

        if fraud_confidence >= 0.85:
            return "HIGH"

        if fraud_confidence >= 0.70:
            return "MEDIUM"

        return "LOW"

    # ========================================================
    # SHAP EXPLANATION
    # ========================================================

    def _get_shap_explanation(
        self,
        features_df: pd.DataFrame,
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Return top SHAP features for one transaction.
        """

        if self.explainer is None:
            return []

        try:
            shap_values = self.explainer.shap_values(
                features_df
            )

            if isinstance(
                shap_values,
                list,
            ):
                shap_values = shap_values[-1]

            shap_array = np.asarray(
                shap_values
            )

            if shap_array.ndim == 1:
                row_values = shap_array
            else:
                row_values = shap_array[0]

            feature_values = (
                features_df.iloc[0]
            )

            top_indices = np.argsort(
                np.abs(row_values)
            )[::-1][:top_n]

            explanation = []

            for index in top_indices:
                feature_name = self.feature_cols[
                    int(index)
                ]

                raw_feature_value = (
                    feature_values.iloc[
                        int(index)
                    ]
                )

                if pd.isna(raw_feature_value):
                    feature_value = None
                else:
                    feature_value = float(
                        raw_feature_value
                    )

                shap_value = float(
                    row_values[int(index)]
                )

                explanation.append(
                    {
                        "feature": feature_name,
                        "feature_value": feature_value,
                        "shap_value": shap_value,
                        "direction": (
                            "increases_fraud_risk"
                            if shap_value > 0
                            else "decreases_fraud_risk"
                        ),
                    }
                )

            return explanation

        except Exception:
            return []

    # ========================================================
    # SINGLE PREDICTION
    # ========================================================

    def predict(
        self,
        transaction_df: pd.DataFrame,
        explain: bool = True,
    ) -> Dict[str, Any]:
        """
        Predict fraud risk for one transaction.
        """

        start_time = time.perf_counter()

        self._validate_input(
            transaction_df
        )

        if len(transaction_df) != 1:
            raise ValueError(
                "predict() accepts exactly one transaction."
            )

        transaction_id = (
            transaction_df.iloc[0].get(
                "TransactionID",
                transaction_df.index[0],
            )
        )

        encoded_df = self._encode_categoricals(
            transaction_df
        )

        features_df = self._select_features(
            encoded_df
        )

        probabilities = (
            self.model.predict_proba(
                features_df
            )[:, 1]
        )

        fraud_probability = float(
            probabilities[0]
        )

        is_fraud_prediction = bool(
            fraud_probability > self.threshold
        )

        confidence_level = (
            self._get_confidence_level(
                fraud_probability
            )
        )

        shap_top_features = []

        if explain:
            shap_top_features = (
                self._get_shap_explanation(
                    features_df,
                    top_n=5,
                )
            )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        if isinstance(
            transaction_id,
            np.generic,
        ):
            transaction_id = (
                transaction_id.item()
            )

        return {
            "transaction_id": transaction_id,
            "fraud_probability": fraud_probability,
            "is_fraud_prediction": (
                is_fraud_prediction
            ),
            "confidence_level": confidence_level,
            "threshold_used": self.threshold,
            "model_version": self.model_version,
            "shap_top_features": (
                shap_top_features
            ),
            "latency_ms": float(
                latency_ms
            ),
        }

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    def predict_batch(
        self,
        transactions_df: pd.DataFrame,
        explain: bool = False,
    ) -> pd.DataFrame:
        """
        Predict fraud risk for multiple transactions.
        """

        self._validate_input(
            transactions_df
        )

        if "TransactionID" in (
            transactions_df.columns
        ):
            transaction_ids = (
                transactions_df[
                    "TransactionID"
                ]
                .copy()
                .tolist()
            )
        else:
            transaction_ids = (
                transactions_df.index.tolist()
            )

        encoded_df = self._encode_categoricals(
            transactions_df
        )

        features_df = self._select_features(
            encoded_df
        )

        probabilities = (
            self.model.predict_proba(
                features_df
            )[:, 1]
        )

        predictions = (
            probabilities > self.threshold
        )

        confidence_levels = [
            self._get_confidence_level(
                float(probability)
            )
            for probability in probabilities
        ]

        results = pd.DataFrame(
            {
                "transaction_id": (
                    transaction_ids
                ),
                "fraud_probability": (
                    probabilities.astype(float)
                ),
                "is_fraud_prediction": (
                    predictions.astype(bool)
                ),
                "confidence_level": (
                    confidence_levels
                ),
                "threshold_used": (
                    float(self.threshold)
                ),
                "model_version": (
                    self.model_version
                ),
            }
        )

        if explain:
            explanations = []

            for row_index in range(
                len(features_df)
            ):
                row_df = features_df.iloc[
                    [row_index]
                ]

                explanations.append(
                    self._get_shap_explanation(
                        row_df,
                        top_n=5,
                    )
                )

            results[
                "shap_top_features"
            ] = explanations

        return results

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    def get_model_info(
        self,
    ) -> Dict[str, Any]:
        """
        Return production model metadata.
        """

        return self.metadata.copy()