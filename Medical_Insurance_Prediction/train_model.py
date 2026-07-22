"""
train_model.py
---------------
End-to-end training pipeline for the Medical Insurance Cost Prediction
System.

Steps
1. Load & clean the dataset (missing values, duplicates, outliers)
2. Exploratory Data Analysis -> saves charts to images/
3. Feature engineering (encoding + scaling + train/test split)
4. Train several regression models and compare them
5. Save the best model + scaler + encoders with joblib

Run with:  python train_model.py
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore")

DATASET_PATH = os.path.join("dataset", "insurance.csv")
MODELS_DIR = "models"
IMAGES_DIR = "images"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)


class InsuranceModelTrainer:
    """Encapsulates the whole training pipeline as a reusable object."""

    def __init__(self, dataset_path: str = DATASET_PATH):
        self.dataset_path = dataset_path
        self.df = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.results = {}

    # ---------------------------------------------------------- 1. LOAD/CLEAN
    def load_and_clean(self) -> pd.DataFrame:
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(
                f"Dataset not found at {self.dataset_path}. "
                f"Run dataset/generate_dataset.py or place insurance.csv there."
            )
        df = pd.read_csv(self.dataset_path)
        print("Initial shape:", df.shape)
        print("Missing values before cleaning:\n", df.isnull().sum())

        # Handle missing values: numeric -> median, categorical -> mode
        for col in df.columns:
            if df[col].dtype in ("float64", "int64"):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

        # Remove duplicates
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Removed {before - len(df)} duplicate rows")

        # Handle outliers in bmi/charges using the IQR method (capping, not
        # dropping, so we don't lose too much data from a small dataset)
        for col in ["bmi", "charges"]:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            df[col] = df[col].clip(lower=lower, upper=upper)

        df["age"] = df["age"].round().astype(int)
        df["children"] = df["children"].round().astype(int)

        print("Missing values after cleaning:\n", df.isnull().sum())
        print("Shape after cleaning:", df.shape)
        self.df = df
        return df

    # -------------------------------------------------------------- 2. EDA
    def run_eda(self):
        df = self.df
        sns.set_theme(style="darkgrid")

        # Correlation heatmap (numeric + encoded smoker for signal)
        plt.figure(figsize=(7, 5))
        corr_df = df.copy()
        corr_df["smoker_num"] = corr_df["smoker"].map({"yes": 1, "no": 0})
        sns.heatmap(corr_df[["age", "bmi", "children", "smoker_num", "charges"]].corr(),
                    annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "correlation_heatmap.png"))
        plt.close()

        # BMI distribution
        plt.figure(figsize=(6, 4))
        sns.histplot(df["bmi"], kde=True, color="teal")
        plt.title("BMI Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "bmi_distribution.png"))
        plt.close()

        # Age distribution
        plt.figure(figsize=(6, 4))
        sns.histplot(df["age"], kde=True, color="steelblue")
        plt.title("Age Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "age_distribution.png"))
        plt.close()

        # Charges distribution
        plt.figure(figsize=(6, 4))
        sns.histplot(df["charges"], kde=True, color="darkorange")
        plt.title("Charges Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "charges_distribution.png"))
        plt.close()

        # Smoker vs Charges
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=df, x="smoker", y="charges", palette="Set2")
        plt.title("Smoker vs Charges")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "smoker_vs_charges.png"))
        plt.close()

        # Region analysis
        plt.figure(figsize=(6, 4))
        sns.barplot(data=df, x="region", y="charges", estimator=np.mean, palette="viridis")
        plt.title("Average Charges by Region")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "region_analysis.png"))
        plt.close()

        print(f"EDA charts saved to {IMAGES_DIR}/")

    # ------------------------------------------------ 3. FEATURE ENGINEERING
    def feature_engineering(self):
        df = self.df.copy()

        # Label encode binary columns
        for col in ["sex", "smoker"]:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.label_encoders[col] = le

        # One-hot encode region (drop_first avoids the dummy-variable trap)
        df = pd.get_dummies(df, columns=["region"], drop_first=True)

        X = df.drop(columns=["charges"])
        y = df["charges"]
        self.feature_columns = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale numeric features
        numeric_cols = ["age", "bmi", "children"]
        X_train[numeric_cols] = self.scaler.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = self.scaler.transform(X_test[numeric_cols])

        return X_train, X_test, y_train, y_test

    # ------------------------------------------------------- 4. MODEL TRAINING
    def train_and_compare(self, X_train, X_test, y_train, y_test):
        candidates = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=6),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        }
        if XGBOOST_AVAILABLE:
            candidates["XGBoost"] = XGBRegressor(
                n_estimators=200, random_state=42, verbosity=0
            )

        results = {}
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            r2 = r2_score(y_test, preds)
            mae = mean_absolute_error(y_test, preds)
            mse = mean_squared_error(y_test, preds)
            rmse = np.sqrt(mse)

            results[name] = {"model": model, "r2": r2, "mae": mae, "mse": mse, "rmse": rmse}
            print(f"{name:20s} | R2={r2:.4f}  MAE={mae:.2f}  MSE={mse:.2f}  RMSE={rmse:.2f}")

        self.results = results
        best_name = max(results, key=lambda k: results[k]["r2"])
        self.best_model_name = best_name
        self.best_model = results[best_name]["model"]
        print(f"\nBest model: {best_name} (R2={results[best_name]['r2']:.4f})")

        # Feature importance chart (only for tree-based models)
        if hasattr(self.best_model, "feature_importances_"):
            importances = pd.Series(self.best_model.feature_importances_, index=self.feature_columns)
            importances = importances.sort_values(ascending=True)
            plt.figure(figsize=(7, 5))
            importances.plot(kind="barh", color="mediumseagreen")
            plt.title(f"Feature Importance ({best_name})")
            plt.tight_layout()
            plt.savefig(os.path.join(IMAGES_DIR, "feature_importance.png"))
            plt.close()

        return results

    # ----------------------------------------------------------- 5. SAVE
    def save_artifacts(self):
        joblib.dump(self.best_model, os.path.join(MODELS_DIR, "insurance_model.pkl"))
        joblib.dump(self.scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
        joblib.dump(self.label_encoders, os.path.join(MODELS_DIR, "label_encoders.pkl"))
        joblib.dump(self.feature_columns, os.path.join(MODELS_DIR, "feature_columns.pkl"))

        metrics_summary = {
            name: {k: v for k, v in res.items() if k != "model"}
            for name, res in self.results.items()
        }
        joblib.dump(
            {"best_model_name": self.best_model_name, "metrics": metrics_summary},
            os.path.join(MODELS_DIR, "metrics.pkl"),
        )
        print(f"Artifacts saved to {MODELS_DIR}/")


def main():
    trainer = InsuranceModelTrainer()
    trainer.load_and_clean()
    trainer.run_eda()
    X_train, X_test, y_train, y_test = trainer.feature_engineering()
    trainer.train_and_compare(X_train, X_test, y_train, y_test)
    trainer.save_artifacts()


if __name__ == "__main__":
    main()
