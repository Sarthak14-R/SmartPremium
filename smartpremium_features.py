"""SmartPremium feature engineering + preprocessing (shared by notebook and Streamlit app)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

FLAG_COLS = ["Previous Claims", "Occupation", "Credit Score", "Number of Dependents",
             "Customer Feedback", "Health Score", "Annual Income", "Age", "Marital Status"]
FEEDBACK_MAP = {"Poor": 0, "Average": 1, "Good": 2}

NUM_COLS = ["Age", "Number of Dependents", "Health Score", "Previous Claims",
            "Vehicle Age", "Credit Score", "Insurance Duration",
            "Log Income", "Feedback Score", "Policy Year", "Policy Month",
            "Policy DayOfWeek", "Policy Age Days", "Missing Count"] \
           + [c + " Missing" for c in FLAG_COLS]
ORD_COLS = ["Education Level", "Policy Type", "Exercise Frequency"]
ORD_CATEGORIES = [["High School", "Bachelor's", "Master's", "PhD"],
                  ["Basic", "Comprehensive", "Premium"],
                  ["Rarely", "Monthly", "Weekly", "Daily"]]
NOM_COLS = ["Gender", "Marital Status", "Occupation", "Location",
            "Smoking Status", "Property Type"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds engineered features. Learns the claims outlier cap from training data."""

    def fit(self, X, y=None):
        self.claims_cap_ = X["Previous Claims"].quantile(0.99)
        return self

    def transform(self, X):
        df = X.copy()
        for col in FLAG_COLS:
            df[col + " Missing"] = df[col].isna().astype(int)
        df["Missing Count"] = X.isna().sum(axis=1)
        df["Previous Claims"] = df["Previous Claims"].clip(upper=self.claims_cap_)
        df["Log Income"] = np.log1p(df["Annual Income"])
        df["Feedback Score"] = df["Customer Feedback"].map(FEEDBACK_MAP)
        dates = pd.to_datetime(df["Policy Start Date"], errors="coerce")
        df["Policy Year"] = dates.dt.year
        df["Policy Month"] = dates.dt.month
        df["Policy DayOfWeek"] = dates.dt.dayofweek
        df["Policy Age Days"] = (pd.Timestamp("2025-01-01") - dates).dt.days
        return df.drop(columns=["Annual Income", "Customer Feedback", "Policy Start Date"])


def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    ordinal = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OrdinalEncoder(categories=ORD_CATEGORIES,
                                                  handle_unknown="use_encoded_value",
                                                  unknown_value=-1))])
    nominal = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", numeric, NUM_COLS),
                             ("ord", ordinal, ORD_COLS),
                             ("nom", nominal, NOM_COLS)])
    return pre.set_output(transform="pandas")
