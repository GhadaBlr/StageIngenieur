# src/app/preprocess.py
import pandas as pd
from typing import Dict, Any

def _safe_label_transform(encoder, series):
    """
    Apply a LabelEncoder-like object safely:
    - If an input value was unseen during training, fallback to the encoder's first class.
    (This is a simple fallback; ideally use encoders that support handle_unknown.)
    """
    classes = set(encoder.classes_)
    def map_val(x):
        s = str(x)
        if s in classes:
            return int(encoder.transform([s])[0])
        # fallback to first training class (safer than throwing)
        return int(encoder.transform([encoder.classes_[0]])[0])
    return series.apply(map_val)

def preprocess_data(df: pd.DataFrame, encoders: Dict[str, Any], feature_names):
    """
    df: single-row or few-rows DataFrame constructed from incoming JSON.
    encoders: dict of {col_name: LabelEncoder()} for binary columns (optional).
    feature_names: list of final columns used during training (after get_dummies).
    Returns: DataFrame with exactly feature_names columns (same order) filled with 0 for missing.
    """
    df = df.copy()

    # 1) apply saved label encoders (if any)
    if encoders:
        for col, encoder in encoders.items():
            if col in df.columns:
                df[col] = _safe_label_transform(encoder, df[col].astype(str))

    # 2) one-hot encode remaining categorical columns (creates dummy columns)
    #    Use pd.get_dummies (training used get_dummies too). The final reindex below will align.
    df = pd.get_dummies(df)

    # 3) Align columns with the training feature names (feature_names must be the final columns)
    df = df.reindex(columns=feature_names, fill_value=0)

    return df
