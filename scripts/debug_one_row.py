import pandas as pd
from sne_ibn_classifier import debug_model_input, classify_feature_row

path = "examples/example_features.csv"

df = pd.read_csv(path)
row = df.iloc[0].to_dict()

X_full, X_imp_input, X_model = debug_model_input(row)
result = classify_feature_row(row)

print("\n================ RAW INPUT ROW ================")
print(df.iloc[0].to_string())

print("\n================ AFTER DERIVED FEATURES ================")
cols_to_check = [
    "oid",
    "redshift",
    "mu",
    "peak_epoch_g",
    "peak_epoch_r",
    "first_det_g",
    "first_det_r",
    "peak_mag_g",
    "peak_mag_r",
    "color",
    "decline_slope_g",
    "decline_slope_r",
    "decline_slope_ratio",
    "rise_slope_g",
    "rise_slope_r",
    "rise_slope_ratio",
    "duration_g",
    "duration_r",
    "ndetection_g",
    "ndetection_r",
    "s0_g",
    "s0_r",
    "s0_g_log",
    "s0_r_log",
]
print(X_full.reindex(columns=cols_to_check).T)

print("\n================ IMPUTER INPUT ================")
print(X_imp_input.T)

print("\n================ FINAL MODEL INPUT ================")
print(X_model.T)

print("\n================ RESULT ================")
print(result)