"""
predict.py
----------
Loads the trained model + preprocessing artifacts and exposes a single
`predict_charges()` function used by both the Streamlit app and any
other script/CLI that needs a prediction.
"""

import os

import joblib
import pandas as pd

from utils import classify_risk, confidence_from_r2

MODELS_DIR = "models"


class InsurancePredictor:
    """Wraps the trained model + encoders/scaler behind one clean API."""

    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self._load_artifacts()

    def _load_artifacts(self):
        try:
            self.model = joblib.load(os.path.join(self.models_dir, "insurance_model.pkl"))
            self.scaler = joblib.load(os.path.join(self.models_dir, "scaler.pkl"))
            self.label_encoders = joblib.load(os.path.join(self.models_dir, "label_encoders.pkl"))
            self.feature_columns = joblib.load(os.path.join(self.models_dir, "feature_columns.pkl"))
            metrics_blob = joblib.load(os.path.join(self.models_dir, "metrics.pkl"))
            self.best_model_name = metrics_blob["best_model_name"]
            self.r2 = metrics_blob["metrics"][self.best_model_name]["r2"]
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Model artifacts not found. Run `python train_model.py` first."
            ) from exc

    def predict(self, age: int, sex: str, bmi: float, children: int, smoker: str, region: str) -> dict:
        """
        Runs a single prediction.

        Returns a dict with predicted_cost, risk_category, and confidence,
        ready to display in the UI or store in the database.
        """
        row = {
            "age": age,
            "sex": self.label_encoders["sex"].transform([sex])[0],
            "bmi": bmi,
            "children": children,
            "smoker": self.label_encoders["smoker"].transform([smoker])[0],
        }
        # One-hot region columns, matching training-time drop_first=True
        for col in self.feature_columns:
            if col.startswith("region_"):
                row[col] = 1 if col == f"region_{region}" else 0

        df = pd.DataFrame([row])
        # Ensure column order matches training
        df = df.reindex(columns=self.feature_columns, fill_value=0)

        numeric_cols = ["age", "bmi", "children"]
        df[numeric_cols] = self.scaler.transform(df[numeric_cols])

        predicted_cost = float(self.model.predict(df)[0])
        predicted_cost = max(0.0, predicted_cost)

        return {
            "predicted_cost": round(predicted_cost, 2),
            "risk_category": classify_risk(predicted_cost),
            "confidence": confidence_from_r2(self.r2),
            "model_used": self.best_model_name,
        }


if __name__ == "__main__":
    # Simple manual smoke test
    predictor = InsurancePredictor()
    result = predictor.predict(age=35, sex="male", bmi=28.4, children=2, smoker="no", region="southeast")
    print(result)
