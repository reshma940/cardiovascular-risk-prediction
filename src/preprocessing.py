import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import config as C

def download():
    """Fetch UCI Cleveland data once and cache it as data/heart.csv."""
    if not C.DATA.exists():
        df = pd.read_csv(C.URL, header=None, names=C.FEATURES+["num"], na_values="?")
        C.DATA.parent.mkdir(exist_ok=True)
        df.to_csv(C.DATA, index=False)
    return C.DATA

def _load_dataset(path=None):
    df = pd.read_csv(path or download(), na_values="?").drop_duplicates()
    df = df.dropna(subset=["num"]).reset_index(drop=True)
    return df


def load(path=None):
    df = _load_dataset(path)
    return df[C.FEATURES], (df["num"] > 0).astype(int)


def load_severity(path=None):
    df = _load_dataset(path)
    target = pd.to_numeric(df["num"], errors="raise")
    if not target.isin(range(5)).all():
        raise ValueError("Cleveland severity labels must be integers from 0 to 4.")
    return df[C.FEATURES], target.astype(int)

def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)

def preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, C.NUMERIC), ("cat", cat, C.CATEGORICAL)])
