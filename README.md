# SNe Ibn Classifier

Bare-minimum Python package for Type Ibn supernova candidate classification using Gaussian-process light-curve features and a saved LightGBM classifier.

This repository currently supports two inference modes:

1. **Feature mode**: classify an already-extracted GP feature CSV.
2. **Light-curve mode**: experimental support for classifying a raw photometry CSV by extracting GP features first.

This package is intended for **photometric candidate prioritization**, not spectroscopic confirmation.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/sne-ibn-classifier.git
cd sne-ibn-classifier
```

Create and activate a conda environment:

```bash
conda env create -f environment.yml
conda activate ibn_gp
```

Install the package in editable mode:

```bash
python -m pip install -e .
```

Test that the package imports:

```bash
python -c "import sne_ibn_classifier; print('import works')"
```

---

## Repository Structure

```text
sne-ibn-classifier/
│
├── README.md
├── pyproject.toml
├── environment.yml
├── .gitignore
│
├── src/
│   └── sne_ibn_classifier/
│       ├── __init__.py
│       ├── classify.py
│       ├── cli.py
│       ├── gp_features.py
│       ├── lightcurve.py
│       └── models/
│           ├── best_model.pkl
│           ├── best_imputer.pkl
│           ├── feature_columns.json
│           └── ibn_mean_r.npz
│
├── examples/
│   ├── example_features.csv
│   └── example_lightcurve.csv
│
├── scripts/
├── notebooks/
└── tests/
```

---

## Usage

### 1. Classify an extracted feature CSV

This is the recommended MVP mode.

```bash
sne-ibn-classify examples/example_features.csv --mode features
```

Example output:

```text
   p_Ibn predicted_class          oid
0.999961   Ibn_candidate ZTF22aaaftmf
```

The input CSV should contain extracted GP features such as:

```text
oid
decline_slope_fixed_g
decline_slope_fixed_r
decline_slope_g
decline_slope_r
duration_g
duration_r
first_det_g
first_det_r
ndetection_g
ndetection_r
peak_epoch_g
peak_epoch_r
peak_mag_g
peak_mag_r
rise_slope_g
rise_slope_r
rise_time_g
rise_time_r
s0_g
s0_r
redshift
```

The package converts raw GP-output features into classifier-ready features by:

* converting peak epochs from MJD to days after first detection,
* converting apparent peak magnitudes to absolute magnitudes when redshift is provided,
* computing color as `peak_mag_g - peak_mag_r`,
* computing slope ratios,
* applying the saved imputer,
* applying the saved LightGBM model.

---

### 2. Classify a raw light curve CSV

Raw light-curve mode is experimental.

```bash
sne-ibn-classify examples/example_lightcurve.csv --mode lightcurve --redshift 0.125213 --object-id ZTF22aaaftmf
```

The raw light curve CSV should contain at least:

```text
mjd
mag
dmag
filter
```

Optional columns:

```text
magtype
maglim
ant_maglim
oid
object_id
```

`magtype = 1` is treated as a detection. Non-detections can be marked with `magtype != 1`.

Example raw light-curve format:

```csv
mjd,mag,dmag,filter,magtype
59621.5084,17.8,0.08,g,1
59623.5084,17.1,0.06,g,1
59624.8190,16.99,0.05,g,1
59627.5084,17.3,0.08,g,1
59630.5084,17.8,0.10,g,1
59621.5301,18.1,0.08,r,1
59623.5301,17.5,0.06,r,1
59625.0559,17.37,0.05,r,1
59627.5301,17.7,0.08,r,1
59630.5301,18.2,0.10,r,1
```

---

## Python API

Feature-row classification:

```python
from sne_ibn_classifier import classify_feature_row

features = {
    "decline_slope_fixed_g": 0.122,
    "decline_slope_fixed_r": 0.113,
    "decline_slope_g": 0.130,
    "decline_slope_r": 0.116,
    "duration_g": 18.99,
    "duration_r": 19.00,
    "peak_epoch_g": 59624.819,
    "peak_epoch_r": 59625.056,
    "first_det_g": 59621.508,
    "first_det_r": 59621.530,
    "peak_mag_g": 16.997,
    "peak_mag_r": 17.374,
    "rise_slope_g": 1.392,
    "rise_slope_r": 1.169,
    "ndetection_g": 8,
    "ndetection_r": 8,
    "redshift": 0.125213,
}

result = classify_feature_row(features)
print(result)
```

Raw light-curve classification:

```python
from sne_ibn_classifier import classify_lightcurve_csv

result = classify_lightcurve_csv(
    "examples/example_lightcurve.csv",
    object_id="ZTF22aaaftmf",
    redshift=0.125213,
)
print(result)
```

---

## Debugging Model Input

To inspect the exact feature row passed into the saved model:

```python
import pandas as pd
from sne_ibn_classifier import debug_model_input

df = pd.read_csv("examples/example_features.csv")
row = df.iloc[0].to_dict()

X_full, X_imp_input, X_model = debug_model_input(row)

print(X_full.T)
print(X_imp_input.T)
print(X_model.T)
```

This is useful for checking whether package inference matches the original notebook.

---

## Model Artifacts

The MVP package expects the following files in:

```text
src/sne_ibn_classifier/models/
```

Required:

```text
best_model.pkl
best_imputer.pkl
feature_columns.json
```

Required for GP feature extraction:

```text
ibn_mean_r.npz
```

If a calibrated classifier is added later, the package may also include:

```text
calibrator_isotonic.joblib
```

---

## Notes on Probability

The current package outputs the saved-model LightGBM probability. Depending on the original notebook path used, this may differ slightly from notebook-reported candidate probabilities if the notebook refit a pipeline or applied a calibrator.

For now, the package should be interpreted as:

```text
saved GP-feature preprocessing + saved imputer + saved LightGBM model
```

rather than full notebook reproduction.

---

## Limitations

This model is intended for photometric prioritization of Type Ibn candidates. It should not be used as spectroscopic confirmation.

Known limitations:

* The positive Type Ibn training sample is small.
* The classifier may confuse Type Ibn SNe with other fast blue or interacting transients.
* Performance depends on cadence, filter coverage, and quality of the GP feature extraction.
* Raw light-curve mode is experimental and should be validated against the original research pipeline.
* Exact reproducibility requires matching the package versions used when the model artifacts were created.

---

## Development Roadmap

Current MVP:

```text
extracted GP feature CSV → trained classifier → Ibn candidate probability
```

Next steps:

```text
raw light curve CSV → GP feature extraction → trained classifier
```

Future improvements:

* Add calibrated probabilities.
* Add automated validation tests against notebook outputs.
* Add plotting diagnostics for GP fits.
* Add batch classification.
* Add clearer documentation for required input formats.
* Add model cards and versioned model artifacts.

---

## Citation

If this package is used in research, please cite the associated Type Ibn supernova classifier work once the paper or release citation is available.
