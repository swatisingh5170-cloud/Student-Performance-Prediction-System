
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
TARGET_COLUMN = "G3"
# Previous exam grades are excluded to avoid relying on them.
EXCLUDED_COLUMNS = ["G1", "G2", TARGET_COLUMN]
def load_dataset(file_path):
    """Load the student performance dataset."""
    return pd.read_csv(file_path, sep=";")
def prepare_data(df):
    """Separate features and target and identify column types."""
    X = df.drop(columns=EXCLUDED_COLUMNS)
    y = df[TARGET_COLUMN]
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])
    return X, y, preprocessor
def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )
