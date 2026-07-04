"""
train.py — ChurnGuard ML Training Pipeline
Modular OOP-based preprocessing, SMOTE balancing, multi-model benchmarking,
GridSearchCV tuning, and artifact serialisation.
"""

import os
import sys
import json
import warnings
import logging

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

# Suppress non-critical third-party warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────
#  LOGGING SETUP  (fixed: use os.path.abspath to avoid empty-string path)
# ─────────────────────────────────────────────
_WORKSPACE = os.path.dirname(os.path.abspath(__file__))
_LOG_FILE = os.path.join(_WORKSPACE, "preprocessing.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(_LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("ChurnTrainingPipeline")

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


class ChurnModelTrainer:
    """End-to-end ML pipeline for customer churn prediction."""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.numerical_cols = []
        self.categorical_cols = []
        self.feature_names = []
        self.preprocessing_logs = {}
        self.best_model = None
        self.best_model_name = ""
        self.models_comparison = {}

    # ── 1. Load Data ─────────────────────────
    def load_data(self, filepath):
        """Load customer dataset from CSV."""
        try:
            logger.info(f"Loading dataset from: {filepath}")
            df = pd.read_csv(filepath)
            logger.info(f"Successfully loaded dataset with shape: {df.shape}")
            self.preprocessing_logs["raw_shape"] = list(df.shape)
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    # ── 2. Clean Data ────────────────────────
    def clean_data(self, df):
        """Perform data cleaning: duplicates, missing values, and outlier detection/handling."""
        try:
            logger.info("Starting data cleaning process...")
            cleaned_df = df.copy()

            # 2a. Remove duplicates
            duplicate_count = int(cleaned_df.duplicated().sum())
            if duplicate_count > 0:
                cleaned_df = cleaned_df.drop_duplicates()
                logger.info(f"Removed {duplicate_count} duplicate rows.")
            self.preprocessing_logs["duplicates_removed"] = duplicate_count

            # 2b. Handle missing values — TotalCharges (numeric)
            if "TotalCharges" in cleaned_df.columns:
                missing_total_charges = int(cleaned_df["TotalCharges"].isnull().sum())
                if missing_total_charges > 0:
                    # Smart imputation: if Tenure is 0, set TotalCharges to 0
                    zero_tenure_mask = (cleaned_df["TotalCharges"].isnull()) & (cleaned_df["Tenure"] == 0)
                    cleaned_df.loc[zero_tenure_mask, "TotalCharges"] = 0.0

                    remaining_missing_mask = cleaned_df["TotalCharges"].isnull()
                    cleaned_df.loc[remaining_missing_mask, "TotalCharges"] = (
                        cleaned_df.loc[remaining_missing_mask, "Tenure"]
                        * cleaned_df.loc[remaining_missing_mask, "MonthlyCharges"]
                    )
                    logger.info(
                        f"Imputed {missing_total_charges} missing values in TotalCharges "
                        f"using tenure and monthly charges."
                    )
                self.preprocessing_logs["missing_total_charges_imputed"] = missing_total_charges

            # 2c. Handle missing values — TechSupport (categorical)
            if "TechSupport" in cleaned_df.columns:
                missing_tech_support = int(cleaned_df["TechSupport"].isnull().sum())
                if missing_tech_support > 0:
                    mode_value = cleaned_df["TechSupport"].mode()[0]
                    cleaned_df["TechSupport"] = cleaned_df["TechSupport"].fillna(mode_value)
                    logger.info(
                        f"Imputed {missing_tech_support} missing values in TechSupport "
                        f"using mode: '{mode_value}'."
                    )
                self.preprocessing_logs["missing_tech_support_imputed"] = missing_tech_support

            # 2d. Detect and handle outliers using IQR (Winsorisation)
            outliers_detected = {}
            for col in ["MonthlyCharges", "TotalCharges", "Tenure"]:
                if col in cleaned_df.columns:
                    q1 = cleaned_df[col].quantile(0.25)
                    q3 = cleaned_df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr

                    outlier_mask = (cleaned_df[col] < lower_bound) | (cleaned_df[col] > upper_bound)
                    outlier_count = int(outlier_mask.sum())
                    outliers_detected[col] = outlier_count

                    if outlier_count > 0:
                        cleaned_df[col] = np.clip(cleaned_df[col], lower_bound, upper_bound)
                        logger.info(
                            f"Capped {outlier_count} outliers in {col} "
                            f"to [{lower_bound:.2f}, {upper_bound:.2f}]."
                        )
            self.preprocessing_logs["outliers_capped"] = outliers_detected

            logger.info(f"Data cleaning completed. Shape after cleaning: {cleaned_df.shape}")
            self.preprocessing_logs["cleaned_shape"] = list(cleaned_df.shape)
            return cleaned_df
        except Exception as e:
            logger.error(f"Error in cleaning data: {e}")
            raise

    # ── 3. Feature Engineering ───────────────
    def feature_engineering(self, df):
        """Engineer domain-specific features to help models predict churn."""
        try:
            logger.info("Starting feature engineering...")
            feat_df = df.copy()

            # Avoid division by zero by using tenure + 1
            feat_df["ChargesPerMonthOfTenure"] = np.round(
                feat_df["TotalCharges"] / (feat_df["Tenure"] + 1), 2
            )

            # Expected Total Charges vs Real Total Charges ratio
            expected_total = feat_df["MonthlyCharges"] * feat_df["Tenure"]
            feat_df["TotalChargesTenureRatio"] = np.round(
                feat_df["TotalCharges"] / (expected_total + 1e-5), 3
            )

            # Support calls per month of service
            feat_df["SupportCallsPerMonth"] = np.round(
                feat_df["SupportCalls"] / (feat_df["Tenure"] + 1), 3
            )

            # Service Count: sum of Yes values in key services
            present = [c for c in SERVICE_COLS if c in feat_df.columns]
            feat_df["ServiceCount"] = (feat_df[present] == "Yes").sum(axis=1)

            # High-value customer flag: long tenure and high monthly charges
            feat_df["HighValueCustomer"] = (
                (feat_df["Tenure"] >= 24) & (feat_df["MonthlyCharges"] >= 80.0)
            ).astype(int)

            logger.info("Feature engineering completed. Added 5 new features.")
            return feat_df
        except Exception as e:
            logger.error(f"Error in feature engineering: {e}")
            raise

    # ── 4. Preprocess & Split ────────────────
    def preprocess_and_split(self, df):
        """Prepare features, perform encoding, scaling, splitting, and apply SMOTE class balancing."""
        try:
            logger.info("Starting preprocessing and data splitting...")

            # Separate features and target
            X = df.drop(columns=["CustomerID", "Churn"], errors="ignore")
            y = df["Churn"].reset_index(drop=True)

            # Define numerical and categorical columns
            self.numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            self.categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

            self.preprocessing_logs["numerical_features"] = self.numerical_cols
            self.preprocessing_logs["categorical_features"] = self.categorical_cols

            logger.info(f"Numerical columns ({len(self.numerical_cols)}): {self.numerical_cols}")
            logger.info(f"Categorical columns ({len(self.categorical_cols)}): {self.categorical_cols}")

            # 1. Fit & transform categorical features (One-Hot Encoding)
            X_encoded_cat = self.one_hot_encoder.fit_transform(X[self.categorical_cols])
            cat_feature_names = self.one_hot_encoder.get_feature_names_out(self.categorical_cols).tolist()

            # 2. Scale numerical features
            X_scaled_num = self.scaler.fit_transform(X[self.numerical_cols])

            # Combine back into a single matrix
            X_processed = np.hstack([X_scaled_num, X_encoded_cat])
            self.feature_names = self.numerical_cols + cat_feature_names

            # Convert back to DataFrame for easier handling
            X_processed_df = pd.DataFrame(X_processed, columns=self.feature_names)

            # Split data (80% train, 20% test)
            X_train, X_test, y_train, y_test = train_test_split(
                X_processed_df, y, test_size=0.2, random_state=self.random_state, stratify=y
            )

            logger.info(f"Train split shape: {X_train.shape}, Test split shape: {X_test.shape}")
            self.preprocessing_logs["pre_smote_churn_dist"] = {
                "train_0": int((y_train == 0).sum()),
                "train_1": int((y_train == 1).sum()),
            }

            # Apply SMOTE to training set ONLY
            logger.info("Applying SMOTE to training split...")
            smote = SMOTE(random_state=self.random_state)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

            logger.info(f"Resampled Train split shape: {X_train_resampled.shape}")
            self.preprocessing_logs["post_smote_churn_dist"] = {
                "train_0": int((y_train_resampled == 0).sum()),
                "train_1": int((y_train_resampled == 1).sum()),
            }

            return X_train_resampled, X_test, y_train_resampled, y_test
        except Exception as e:
            logger.error(f"Error in preprocessing and splitting: {e}")
            raise

    # ── 5. Train & Compare ───────────────────
    def train_and_compare_models(self, X_train, X_test, y_train, y_test):
        """Train multiple models and compare performance metrics."""
        try:
            logger.info("Training and comparing models...")

            models = {
                "Logistic Regression": LogisticRegression(
                    random_state=self.random_state, max_iter=1000, solver="lbfgs"
                ),
                "Random Forest": RandomForestClassifier(
                    random_state=self.random_state, n_estimators=100, n_jobs=-1
                ),
                # FIXED: Removed deprecated use_label_encoder parameter
                "XGBoost": XGBClassifier(
                    random_state=self.random_state,
                    eval_metric="logloss",
                    n_jobs=-1,
                    verbosity=0,
                ),
                "Gradient Boosting": GradientBoostingClassifier(
                    random_state=self.random_state
                ),
                "CatBoost": CatBoostClassifier(
                    random_state=self.random_state, verbose=0
                ),
            }

            comparison = {}
            for name, model in models.items():
                logger.info(f"  Training {name}...")
                model.fit(X_train, y_train)

                # Predictions
                y_pred = model.predict(X_test)
                y_prob = (
                    model.predict_proba(X_test)[:, 1]
                    if hasattr(model, "predict_proba")
                    else y_pred.astype(float)
                )

                # Metrics (zero_division=0 prevents warnings on edge cases)
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, zero_division=0)
                rec = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                auc = roc_auc_score(y_test, y_prob)
                cm = confusion_matrix(y_test, y_pred).tolist()

                comparison[name] = {
                    "Accuracy": float(acc),
                    "Precision": float(prec),
                    "Recall": float(rec),
                    "F1-Score": float(f1),
                    "ROC-AUC": float(auc),
                    "ConfusionMatrix": cm,
                }

                logger.info(
                    f"  {name} -> Accuracy: {acc:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}"
                )

            self.models_comparison = comparison
            return comparison
        except Exception as e:
            logger.error(f"Error in model training and comparison: {e}")
            raise

    # ── 6. Tune Best Model ───────────────────
    def tune_best_model(self, X_train, y_train, comparison_metrics):
        """Identify the best baseline model and perform GridSearchCV hyperparameter tuning."""
        try:
            # Select best model based on F1-Score
            best_baseline_name = max(
                comparison_metrics, key=lambda k: comparison_metrics[k]["F1-Score"]
            )
            logger.info(f"Best baseline model based on F1-Score: {best_baseline_name}")
            self.best_model_name = best_baseline_name

            # Set up per-model estimator and compact grid
            if "CatBoost" in best_baseline_name:
                estimator = CatBoostClassifier(random_state=self.random_state, verbose=0)
                param_grid = {
                    "depth": [4, 6],
                    "iterations": [100, 200],
                    "learning_rate": [0.05, 0.1],
                }
            elif "XGBoost" in best_baseline_name:
                # FIXED: Removed deprecated use_label_encoder parameter
                estimator = XGBClassifier(
                    random_state=self.random_state,
                    eval_metric="logloss",
                    n_jobs=-1,
                    verbosity=0,
                )
                param_grid = {
                    "max_depth": [4, 6],
                    "n_estimators": [100, 200],
                    "learning_rate": [0.05, 0.1],
                }
            elif "Logistic Regression" in best_baseline_name:
                estimator = LogisticRegression(random_state=self.random_state, max_iter=1000)
                param_grid = {
                    "C": [0.1, 1.0, 10.0],
                    "penalty": ["l2"],
                }
            elif "Gradient Boosting" in best_baseline_name:
                estimator = GradientBoostingClassifier(random_state=self.random_state)
                param_grid = {
                    "max_depth": [3, 5],
                    "n_estimators": [100, 200],
                    "learning_rate": [0.05, 0.1],
                }
            else:
                estimator = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
                param_grid = {
                    "max_depth": [6, 10, None],
                    "n_estimators": [100, 200],
                    "min_samples_split": [2, 5],
                }

            logger.info(f"Running GridSearchCV for {best_baseline_name}...")
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            grid_search = GridSearchCV(
                estimator, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)

            logger.info(f"Best parameters found: {grid_search.best_params_}")
            logger.info(f"Best cross-validation F1-Score: {grid_search.best_score_:.4f}")

            self.best_model = grid_search.best_estimator_
            self.preprocessing_logs["best_params"] = grid_search.best_params_
            self.preprocessing_logs["best_cv_f1"] = float(grid_search.best_score_)

            return self.best_model
        except Exception as e:
            logger.error(f"Error in tuning best model: {e}")
            raise

    # ── 7. Evaluate Final Model ──────────────
    def evaluate_final_model(self, X_test, y_test):
        """Evaluate the final tuned model on the test split."""
        try:
            logger.info("Evaluating final tuned model on test split...")
            y_pred = self.best_model.predict(X_test)
            y_prob = self.best_model.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred).tolist()

            logger.info(f"──── Final Metrics ({self.best_model_name}) ────")
            logger.info(f"Accuracy:  {acc:.4f}")
            logger.info(f"Precision: {prec:.4f}")
            logger.info(f"Recall:    {rec:.4f}")
            logger.info(f"F1-Score:  {f1:.4f}")
            logger.info(f"ROC-AUC:   {auc:.4f}")

            self.preprocessing_logs["final_metrics"] = {
                "Accuracy": float(acc),
                "Precision": float(prec),
                "Recall": float(rec),
                "F1-Score": float(f1),
                "ROC-AUC": float(auc),
                "ConfusionMatrix": cm,
            }
            return acc, prec, rec, f1, auc
        except Exception as e:
            logger.error(f"Error in final evaluation: {e}")
            raise

    # ── 8. Feature Importances ───────────────
    def get_feature_importances(self):
        """Retrieve feature importances from the best model."""
        try:
            if hasattr(self.best_model, "feature_importances_"):
                importances = self.best_model.feature_importances_
            elif hasattr(self.best_model, "coef_"):
                importances = np.abs(self.best_model.coef_[0])
            else:
                return {}

            feature_imp = dict(zip(self.feature_names, [float(v) for v in importances]))
            # Sort by importance descending
            sorted_feat_imp = dict(sorted(feature_imp.items(), key=lambda x: x[1], reverse=True))
            return sorted_feat_imp
        except Exception as e:
            logger.error(f"Error extracting feature importances: {e}")
            return {}

    # ── 9. Save Artifacts ────────────────────
    def save_artifacts(self, model_dir):
        """Save the scaler, encoder, final tuned model, and preprocessing logs."""
        try:
            os.makedirs(model_dir, exist_ok=True)

            model_path = os.path.join(model_dir, "model.pkl")
            scaler_path = os.path.join(model_dir, "scaler.pkl")
            encoder_path = os.path.join(model_dir, "encoder.pkl")
            logs_path = os.path.join(model_dir, "preprocessing_logs.json")

            logger.info("Saving preprocessing models and logs to files...")
            joblib.dump(self.best_model, model_path)
            joblib.dump(self.scaler, scaler_path)

            # Save the fitted one-hot encoder and columns info together
            encoder_metadata = {
                "encoder": self.one_hot_encoder,
                "numerical_cols": self.numerical_cols,
                "categorical_cols": self.categorical_cols,
                "feature_names": self.feature_names,
            }
            joblib.dump(encoder_metadata, encoder_path)

            # Save importances and comparison
            self.preprocessing_logs["feature_importances"] = self.get_feature_importances()
            self.preprocessing_logs["comparison"] = self.models_comparison

            with open(logs_path, "w", encoding="utf-8") as f:
                json.dump(self.preprocessing_logs, f, indent=4)

            logger.info("Artifacts saved successfully:")
            logger.info(f"  Model:    {model_path}")
            logger.info(f"  Scaler:   {scaler_path}")
            logger.info(f"  Encoder:  {encoder_path}")
            logger.info(f"  Logs:     {logs_path}")

        except Exception as e:
            logger.error(f"Error saving training artifacts: {e}")
            raise


# ─────────────────────────────────────────────
#  ENTRYPOINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # FIXED: Use os.path.abspath to avoid empty-string path bug
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(workspace_dir, "data", "customer_churn.csv")
    models_dir = os.path.join(workspace_dir, "models")

    print("\n" + "=" * 60)
    print("  ChurnGuard — ML Training Pipeline")
    print("=" * 60 + "\n")

    trainer = ChurnModelTrainer()

    # 1. Load Data
    raw_df = trainer.load_data(data_file)

    # 2. Clean Data
    cleaned_df = trainer.clean_data(raw_df)

    # 3. Feature Engineering
    engineered_df = trainer.feature_engineering(cleaned_df)

    # 4. Preprocess and Split
    X_train, X_test, y_train, y_test = trainer.preprocess_and_split(engineered_df)

    # 5. Train and Compare Models
    comparison = trainer.train_and_compare_models(X_train, X_test, y_train, y_test)

    # 6. Hyperparameter Tuning on Best Model
    best_estimator = trainer.tune_best_model(X_train, y_train, comparison)

    # 7. Evaluate Tuned Model
    accuracy, precision, recall, f1, auc = trainer.evaluate_final_model(X_test, y_test)

    # 8. Save Artifacts
    trainer.save_artifacts(models_dir)

    print("\n" + "=" * 60)
    print(f"  Best Model  : {trainer.best_model_name}")
    print(f"  Accuracy    : {accuracy * 100:.2f}%")
    print(f"  F1-Score    : {f1 * 100:.2f}%")
    print(f"  ROC-AUC     : {auc * 100:.2f}%")
    print("=" * 60)
    print("  Pipeline finished. Artifacts saved to models/")
    print("=" * 60 + "\n")
