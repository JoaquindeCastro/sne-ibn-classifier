import numpy as np
import pandas as pd

from .gp_features import check_candidates
from .classify import classify_feature_row


def _standardize_lightcurve_columns(df):
    """
    Standardize common light-curve column names.

    Required final columns:
    mjd, mag, dmag, filter, magtype

    magtype = 1 for detection, -1 for nondetection.
    """
    df = df.copy()

    rename_map = {
        "ant_mjd": "mjd",
        "ant_mag": "mag",
        "ant_magerr": "dmag",
        "ant_passband": "filter",
        "magerr": "dmag",
        "passband": "filter",
        "band": "filter",
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "filter" not in df.columns:
        raise ValueError("Input light curve must contain a filter/passband column.")

    df["filter"] = df["filter"].replace({"R": "r", "ZTF_g": "g", "ZTF_r": "r"})

    if "magtype" not in df.columns:
        df["magtype"] = 1

    required = ["mjd", "mag", "dmag", "filter", "magtype"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["mjd"] = pd.to_numeric(df["mjd"], errors="coerce")
    df["mag"] = pd.to_numeric(df["mag"], errors="coerce")
    df["dmag"] = pd.to_numeric(df["dmag"], errors="coerce")
    df["magtype"] = pd.to_numeric(df["magtype"], errors="coerce")

    return df


def _success(result):
    if result is None:
        return False

    if result.get("ndetection", -9999) < 3:
        return False

    if result.get("peak_mag", -9999) == -9999:
        return False

    if result.get("peak_epoch", -9999) == -9999:
        return False

    return True


def _extract_band_features(df, band, object_id):
    detections = df[(df["magtype"] == 1) & (df["filter"] == band)].copy()
    nondetections = df[(df["magtype"] != 1) & (df["filter"] == band)].copy()

    detections = detections.dropna(subset=["mjd", "mag", "dmag"])
    detections = detections[detections["dmag"] > 0]

    if len(detections) < 3:
        return None

    detections = detections.sort_values("mjd")
    nondetections = nondetections.sort_values("mjd")

    first_det = detections["mjd"].min()
    nondetections = nondetections[nondetections["mjd"] < first_det]

    if "maglim" in nondetections.columns:
        non_mag = nondetections["maglim"].values
    elif "ant_maglim" in nondetections.columns:
        non_mag = nondetections["ant_maglim"].values
    else:
        non_mag = []

    last_nondet = []
    if len(nondetections) > 0:
        last_nondet = [float(nondetections["mjd"].max())]

    result = check_candidates(
        oid=f"{object_id} ({band})",
        filt=band,
        ifplot=False,
        ifselfdata=True,
        epoch=detections["mjd"].values,
        mag=detections["mag"].values,
        mag_err=detections["dmag"].values,
        non_epoch=nondetections["mjd"].values,
        non_mag=non_mag,
        last_nondet=last_nondet,
        epoch_cut=200,
    )

    return result


def _merge_g_r_features(g_result, r_result, object_id, redshift=None):
    row = {"oid": object_id}

    if g_result is not None:
        for k, v in g_result.items():
            if k == "oid":
                continue
            row[f"{k}_g"] = v

    if r_result is not None:
        for k, v in r_result.items():
            if k == "oid":
                continue
            row[f"{k}_r"] = v

    if redshift is not None:
        row["redshift"] = redshift

    return row


def classify_lightcurve_csv(path, object_id=None, redshift=None, threshold=0.5):
    """
    Classify one raw light curve CSV.

    The input CSV should contain at least:
    mjd, mag, dmag, filter

    Optional:
    magtype, maglim, ant_maglim

    Parameters
    ----------
    path : str
        Path to raw light curve CSV.
    object_id : str, optional
        Object name.
    redshift : float, optional
        Redshift used for absolute-magnitude features.
    threshold : float
        Probability threshold for candidate label.

    Returns
    -------
    dict
        Classification result plus extracted features.
    """
    df = pd.read_csv(path)
    df = _standardize_lightcurve_columns(df)

    if object_id is None:
        if "oid" in df.columns:
            object_id = str(df["oid"].iloc[0])
        elif "object_id" in df.columns:
            object_id = str(df["object_id"].iloc[0])
        else:
            object_id = "unknown_object"

    g_result = _extract_band_features(df, "g", object_id)
    r_result = _extract_band_features(df, "r", object_id)

    if not _success(g_result):
        raise ValueError("Could not extract valid g-band GP features.")

    if not _success(r_result):
        raise ValueError("Could not extract valid r-band GP features.")

    feature_row = _merge_g_r_features(g_result, r_result, object_id, redshift=redshift)

    result = classify_feature_row(feature_row, threshold=threshold)
    result["oid"] = object_id
    result["features"] = feature_row

    return result