from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

try:
    from astropy.cosmology import Planck18 as cosmo
except Exception:
    cosmo = None


MODEL_DIR = Path(__file__).resolve().parent / "models"


def load_artifacts():
    model = joblib.load(MODEL_DIR / "best_model.pkl")
    imputer = joblib.load(MODEL_DIR / "best_imputer.pkl")

    with open(MODEL_DIR / "feature_columns.json", "r") as f:
        columns = json.load(f)

    return model, imputer, columns["imputer_columns"], columns["model_columns"]


def _to_nan(value):
    if value is None:
        return np.nan
    if isinstance(value, str):
        if value.strip() == "" or value.strip().lower() in {"none", "nan"}:
            return np.nan
    try:
        value = float(value)
    except Exception:
        return value
    if value == -9999:
        return np.nan
    return value


def _safe_divide(a, b):
    a = _to_nan(a)
    b = _to_nan(b)
    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def _safe_log10(x):
    x = _to_nan(x)
    if pd.isna(x) or x <= 0:
        return np.nan
    return np.log10(x)


def _distance_modulus_from_redshift(z):
    z = _to_nan(z)
    if pd.isna(z) or z <= 0:
        return np.nan
    if cosmo is None:
        return np.nan
    return float(cosmo.distmod(z).value)


def add_derived_features(feature_row):
    """
    Convert raw GP-output features into the classifier-ready features
    used by the notebook/model.
    """
    row = {k: _to_nan(v) for k, v in dict(feature_row).items()}

    # ------------------------------------------------------------
    # 1. Redshift and distance modulus
    # ------------------------------------------------------------
    z = row.get("redshift", np.nan)

    if "mu" in row and not pd.isna(row.get("mu")):
        mu = row["mu"]
    else:
        mu = _distance_modulus_from_redshift(z)
        row["mu"] = mu

    # ------------------------------------------------------------
    # 2. Convert peak magnitudes to absolute magnitudes if needed.
    # If peak_mag is positive/apparent, subtract distance modulus.
    # If already negative/absolute, leave it alone.
    # ------------------------------------------------------------
    for band in ["g", "r"]:
        col = f"peak_mag_{band}"
        val = row.get(col, np.nan)

        if not pd.isna(val):
            if val > 0 and not pd.isna(mu):
                row[col] = val - mu

    # ------------------------------------------------------------
    # 3. Convert peak epochs from absolute MJD to days after first detection.
    # Notebook used peak_epoch - first_det.
    # If already small, leave as-is.
    # ------------------------------------------------------------
    for band in ["g", "r"]:
        peak_col = f"peak_epoch_{band}"
        first_col = f"first_det_{band}"

        peak = row.get(peak_col, np.nan)
        first = row.get(first_col, np.nan)

        if not pd.isna(peak) and not pd.isna(first):
            if peak > 1000:
                row[peak_col] = peak - first

    # ------------------------------------------------------------
    # 4. Color: g - r using absolute peak mags.
    # ------------------------------------------------------------
    if pd.isna(row.get("color", np.nan)):
        pg = row.get("peak_mag_g", np.nan)
        pr = row.get("peak_mag_r", np.nan)
        if not pd.isna(pg) and not pd.isna(pr):
            row["color"] = pg - pr

    # ------------------------------------------------------------
    # 5. Log s0 features.
    # ------------------------------------------------------------
    if pd.isna(row.get("s0_r_log", np.nan)):
        row["s0_r_log"] = _safe_log10(row.get("s0_r", np.nan))

    if pd.isna(row.get("s0_g_log", np.nan)):
        row["s0_g_log"] = _safe_log10(row.get("s0_g", np.nan))

    # ------------------------------------------------------------
    # 6. Ratios.
    # Your notebook row has:
    # decline_slope_ratio = decline_slope_g / decline_slope_r
    # for ZTF22aaaftmf: 0.130375 / 0.116086 = 1.123094
    # ------------------------------------------------------------
    if pd.isna(row.get("decline_slope_ratio", np.nan)):
        row["decline_slope_ratio"] = _safe_divide(
            row.get("decline_slope_g", np.nan),
            row.get("decline_slope_r", np.nan),
        )

    if pd.isna(row.get("rise_slope_ratio", np.nan)):
        row["rise_slope_ratio"] = _safe_divide(
            row.get("rise_slope_g", np.nan),
            row.get("rise_slope_r", np.nan),
        )

    # ------------------------------------------------------------
    # 7. Required pass-through model columns.
    # ------------------------------------------------------------
    if "redshift" not in row:
        row["redshift"] = np.nan

    if "ndetection_g" not in row:
        row["ndetection_g"] = np.nan

    if "ndetection_r" not in row:
        row["ndetection_r"] = np.nan

    return row


def classify_feature_row(feature_row, threshold=0.5):
    """
    Classify a single already-extracted feature row.
    """
    model, imputer, imputer_columns, model_columns = load_artifacts()

    row = add_derived_features(feature_row)

    X_full = pd.DataFrame([row])
    X_full = X_full.replace(-9999, np.nan)

    # Impute only the columns the imputer was trained on.
    X_imp_input = X_full.reindex(columns=imputer_columns)
    X_imp_array = imputer.transform(X_imp_input)
    X_imp = pd.DataFrame(X_imp_array, columns=imputer_columns)

    # Add non-imputed model columns.
    for col in model_columns:
        if col not in X_imp.columns:
            X_imp[col] = X_full[col].values if col in X_full.columns else np.nan

    X_model = X_imp.reindex(columns=model_columns)

    if hasattr(model, "predict_proba"):
        p_ibn = float(model.predict_proba(X_model)[:, 1][0])
    else:
        pred = model.predict(X_model)
        p_ibn = float(pred[0])

    return {
        "p_Ibn": p_ibn,
        "predicted_class": "Ibn_candidate" if p_ibn >= threshold else "not_Ibn_candidate",
    }


def classify_features_csv(path, threshold=0.5):
    """
    Classify feature rows from a CSV file.
    """
    df = pd.read_csv(path)
    results = []

    for _, row in df.iterrows():
        feature_row = row.to_dict()
        result = classify_feature_row(feature_row, threshold=threshold)

        if "oid" in row:
            result["oid"] = row["oid"]

        results.append(result)

    return pd.DataFrame(results)

def debug_model_input(feature_row):
    """
    Return the exact classifier-ready row before and after imputation.
    Useful for checking against the original notebook.
    """
    model, imputer, imputer_columns, model_columns = load_artifacts()

    row = add_derived_features(feature_row)

    X_full = pd.DataFrame([row])
    X_full = X_full.replace(-9999, np.nan)

    X_imp_input = X_full.reindex(columns=imputer_columns)
    X_imp_array = imputer.transform(X_imp_input)
    X_imp = pd.DataFrame(X_imp_array, columns=imputer_columns)

    for col in model_columns:
        if col not in X_imp.columns:
            X_imp[col] = X_full[col].values if col in X_full.columns else np.nan

    X_model = X_imp.reindex(columns=model_columns)

    return X_full, X_imp_input, X_model