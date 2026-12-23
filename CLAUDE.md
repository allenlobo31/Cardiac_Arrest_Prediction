# CLAUDE.md — Heart Health Monitoring Using ML (Cardiac Arrest Prediction)

Project context for Claude Code. Read this before changing the model, the API, or the report.
Facts here were checked against the code, the notebook outputs, and the model artifacts on 2026-12-22.
Where `README.md` or older docstrings disagree with this file, the code and artifacts win; see
[Known inconsistencies](#known-inconsistencies--gotchas).

---

## 1. What this project is

An undergraduate major project (VTU, Srinivas Institute of Technology, Mangaluru, Dept. of CSBS,
academic year 2026–27; guide Dr. Shailesh Shetty S). Report title: **"Heart Health Monitoring Using ML"**.
Frontend brand name: **"CardioPulse AI — Pre-Arrest Cardiac Warning System"**.

It is a **research and demonstration prototype, not a medical device**. It does not diagnose cardiac
arrest or myocardial infarction. Keep that disclaimer in any user-facing text you write.

**Task:** given an *image* of an ECG waveform plot plus the number of seconds it covers, estimate whether
the heart-rate-variability (HRV) pattern looks like **Normal** sinus rhythm or a **Pre-arrest** state
(the 1–29 minutes before ventricular fibrillation (VF) onset).

**Approach in one line:** image → digitized 1-D signal → R-peak detection (NeuroKit2) → 7 time-domain /
Poincaré HRV features → **SVM (RBF) classifier** → thresholded label + risk score + sanity plot.

---

## 2. Repository layout

```text
.
├── app.py                         # Flask API: model loading, validation, inference, sanity plot (port 5000)
├── src/
│   ├── __init__.py
│   ├── image_to_signal.py         # Heuristic ECG-image digitizer (one value per pixel column)
│   └── raw_to_hrv_features.py     # R-peaks / ECG signal → 7 HRV features (+ predict_from_raw helper)
├── train/
│   ├── train.py                   # Stand-alone RF trainer (NOT what produced the deployed model, see §6)
│   ├── check.py                   # Small utility: lists rhythm/VF annotations in SDDB records
│   └── arrest_model.joblib        # ACTIVE model artifact loaded by app.py (SVM RBF pipeline)
├── Notebook/
│   └── FinalTrainedandReport.ipynb  # Colab notebook: dataset build, 5-model comparison, all report figures,
│                                    # and the deployed artifact. This is the source of truth for results.
├── report/                        # Notebook outputs (committed)
│   ├── 01…11_*.png                # Figures used in the LaTeX report
│   ├── features_dataset.csv       # 570 windows × [7 features, y, rec, mins]
│   ├── model_comparison.csv       # Grouped-CV metrics for all 5 models
│   └── arrest_model.joblib        # Byte-identical copy of train/arrest_model.joblib (same md5)
├── scripts/                       # Older/optional pipeline (NeuroKit2 nk.hrv, ~90 features). Not used by app.
│   ├── extract_nsrdb.py           # → data/raw/nsrdb_features_cache.csv
│   ├── extract_sddb.py            # → data/raw/sddb_features_cache.csv (labels by time-to-record-end)
│   └── combine_datasets.py        # → data/processed/hrv_features_dataset.csv
├── frontend/                      # Next.js 16 / React 19 / TypeScript UI (port 3000)
│   ├── src/app/page.tsx           # Single-page UI (upload, duration, samples, result modal, theme toggle)
│   ├── src/app/api/predict/route.ts  # Server-side proxy → Flask /api/predict_image
│   ├── src/app/layout.tsx, globals.css, page.module.css
│   ├── next.config.ts             # Also rewrites /api/backend/:path* → http://127.0.0.1:5000/:path*
│   ├── public/samples/            # Demo images served to the UI
│   └── AGENTS.md                  # Next.js agent rules: this Next version differs from training data;
│                                  # read node_modules/next/dist/docs/ before editing frontend code
├── static/samples/, TestImages/   # Same two demo ECG PNGs
├── majorprojectreport/            # LaTeX project report (VTU/SIT template), chapters 1–9, final_report.pdf
├── bibloimages/                   # Team photos for the report biography page
├── requirements.txt               # flask, joblib, scikit-learn==1.6.1, neurokit2, numpy, pandas, pillow, matplotlib, wfdb
└── venv/                          # Local virtualenv (git-ignored)
```

Git-ignored generated paths: `models/`, `train/data/`, `train/ecg_waveforms.png`, `data/raw/`,
`data/processed/`, `data/samples/`, `frontend/node_modules/`, `frontend/.next/`, LaTeX build files.

---

## 3. Technologies

| Layer | Stack |
| --- | --- |
| ML / data | Python 3 (local venv: 3.14), scikit-learn **1.6.1 (pinned — the joblib artifact must be loaded with this version)**, NumPy, pandas, joblib |
| Biosignal | NeuroKit2 (`ecg_clean`, `ecg_peaks`), WFDB (PhysioNet download + annotation reading) |
| Imaging / plots | Pillow (digitizer), Matplotlib (Agg backend for the sanity plot and report figures) |
| Backend | Flask 3 (dev server, `0.0.0.0:5000`, 16 MB upload cap, permissive CORS `*`) |
| Frontend | Next.js 16.4.1 (App Router), React 19.3, TypeScript 5, `@phosphor-icons/react`, ESLint 9, Satoshi font (Fontshare) |
| Training env | Google Colab (notebook downloads PhysioNet data into `/content/data`) |
| Report | LaTeX (VTU/SIT Overleaf template), Tectonic (`majorprojectreport/compile.ps1` / `.bat`) |

---

## 4. Data

Both datasets come from **PhysioNet**, read with `wfdb`. Only beat annotations are used for features;
signal `.dat` files are downloaded only for the waveform illustration.

| Dataset | Role | Records used | Annotation | Label |
| --- | --- | --- | --- | --- |
| **SDDB** — MIT-BIH Sudden Cardiac Death Holter DB | Pre-arrest (positive) | 20 (records 30–39, 41, 43–48, 50–52). Records 40, 42, 49 have no VF and are excluded. | `.ari` | `y = 1` |
| **NSRDB** — MIT-BIH Normal Sinus Rhythm DB | Normal (negative) | 18 | `.atr` | `y = 0` |

**VF onset times** for each SDDB record are hard-coded in `ONSET` (HH:MM:SS elapsed time, taken from the
dataset's index page) in both `train/train.py` and the notebook.

### Window construction (notebook cell 1 / `train.py` step 2)

- Beat symbols kept: `N L R B A a J S V F e j n E / f Q`.
- Window length `WIN = 300 s` (5-minute HRV window, the standard short-term length).
- `OFFSETS = np.arange(60, 1801, 120)` → 15 offsets: 60, 180, …, 1740 s.
  - **SDDB:** each window *ends* `o` seconds before VF onset, i.e. 1, 3, …, 29 min before arrest.
    `mins` column = minutes before onset.
  - **NSRDB:** windows end at 7200 s + (0, 120, …, 1680) s, starting at the 2-hour mark so both classes get 15 windows per record.
- RR cleaning per window: keep 0.3 s < RR < 2.0 s; reject the window if fewer than **150** RR intervals
  remain; then drop ectopic-like beats with `|RR/median − 1| ≥ 0.3`.
- **Result:** **570 windows** = **300 pre-arrest** (20 × 15) + **270 normal** (18 × 15), from **38 records**.
  Saved as `report/features_dataset.csv`.

### Features (exactly 7, order matters; `ARREST_FEATURES` / `NAMES`)

| Feature | Definition (RR in seconds, `d = diff(RR)`) |
| --- | --- |
| `mean_rr` | mean(RR) |
| `sdnn` | std(RR) |
| `rmssd` | sqrt(mean(d²)) |
| `pnn50` | fraction of \|d\| > 50 ms (0–1, not %) |
| `sd1` | std(d) / √2 (Poincaré short-term) |
| `sd2` | sqrt(max(2·var(RR) − sd1², 0)) (Poincaré long-term) |
| `sd1_sd2` | sd1 / (sd2 + 1e-9) |

The **same formulas** are implemented three times and must stay in sync:
`train/train.py::feats`, the notebook's `feats`, and `src/raw_to_hrv_features.py::r_peaks_to_features`.

Median per class in the training set:

| y | mean_rr | sdnn | rmssd | pnn50 | sd1 | sd2 | sd1_sd2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 Normal | 0.737 | 0.058 | 0.030 | 0.087 | 0.021 | 0.078 | 0.266 |
| 1 Pre-arrest | 0.880 | 0.058 | 0.057 | 0.177 | 0.040 | 0.059 | 0.790 |

Pre-arrest windows have a slower mean heart rate and much higher short-term variability (rmssd, sd1,
sd1/sd2), which is consistent with the ectopy and irregularity seen in SDDB Holter recordings.

---

## 5. Model training and evaluation

Source: `Notebook/FinalTrainedandReport.ipynb` (cell 4 onwards).

### Protocol

- **Validation:** `GroupKFold(5)` grouped by record (`rec`), via `cross_val_predict(method="predict_proba")`.
  No patient appears in both train and test folds, so window-level leakage is avoided.
- **Threshold:** Youden's J (argmax of TPR − FPR on the out-of-fold ROC), chosen per model.
- **Selection rule:** the model with the highest out-of-fold AUROC wins → **SVM (RBF)**.
- **Final fit:** the winning pipeline is refit on all 570 windows and saved.

### Candidates

| Model | Configuration |
| --- | --- |
| Logistic Regression | `StandardScaler` → `LogisticRegression(max_iter=2000, class_weight="balanced")` |
| **SVM (RBF)** ✅ | `StandardScaler` → `SVC(probability=True, class_weight="balanced", random_state=0)` (default C=1, gamma="scale") |
| Random Forest | `RandomForestClassifier(300, class_weight="balanced", random_state=0)` |
| Extra Trees | `ExtraTreesClassifier(300, class_weight="balanced", random_state=0)` |
| Gradient Boosting | `GradientBoostingClassifier(random_state=0)` |

### Results (5-fold grouped CV, out-of-fold, `report/model_comparison.csv`)

| Model | AUROC | AUPRC | Thr | Acc | Bal. acc | Precision | Sensitivity | Specificity | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.929 | **0.939** | 0.433 | 0.867 | 0.868 | 0.897 | 0.843 | 0.893 | 0.869 | 0.735 |
| **SVM (RBF)** | **0.942** | 0.928 | 0.421 | **0.912** | **0.911** | **0.908** | **0.927** | 0.896 | **0.917** | **0.824** |
| Random Forest | 0.887 | 0.863 | 0.490 | 0.844 | 0.843 | 0.850 | 0.853 | 0.833 | 0.852 | 0.687 |
| Extra Trees | 0.905 | 0.884 | 0.487 | 0.861 | 0.861 | 0.875 | 0.860 | 0.863 | 0.867 | 0.722 |
| Gradient Boosting | 0.870 | 0.850 | 0.086 | 0.833 | 0.829 | 0.801 | 0.910 | 0.748 | 0.852 | 0.670 |

**Selected model: SVM (RBF), threshold 0.421.**

- Confusion matrix at 0.421 (out-of-fold): TN 242, FP 28, FN 22, TP 278.
- Classification report: Normal P 0.92 / R 0.90 / F1 0.91 (n=270); Pre-arrest P 0.91 / R 0.93 / F1 0.92 (n=300); accuracy 0.91.
- **Cluster bootstrap over records (1000 resamples):** AUROC 0.942, 95% CI [0.885, 0.981];
  AUPRC 0.928, 95% CI [0.838, 0.987].
- Refit on all data, the in-sample AUROC is 0.982. That is an optimistic upper bound; quote the CV numbers.

### Report figures (`report/`, produced by the notebook, used in chapter 8)

| File | Content |
| --- | --- |
| `01_class_distribution.png` | Windows and records per class |
| `02_ecg_waveforms.png` | Normal (NSRDB) vs pre-arrest (5 min before VF) vs around VF onset (SDDB) |
| `03_feature_distributions.png` | Box plots of the 7 features by class |
| `04_feature_correlation.png` | Feature correlation heat map |
| `05_roc_pr_all_models.png` | ROC and PR curves, all 5 models |
| `06_confusion_matrix.png` | SVM confusion matrix (raw and normalised) |
| `07_threshold_curves.png` | Sensitivity, specificity, and F1 vs threshold |
| `08_risk_distribution_calibration.png` | Predicted-risk histogram by class and calibration curve |
| `09_per_record_accuracy.png` | Fraction of windows correct per record |
| `10_risk_vs_time_to_arrest.png` | Mean predicted risk vs minutes before VF onset |
| `11_feature_importance.png` | Random Forest impurity importances (RF fitted only for this plot) |

---

## 6. The deployed model artifact

`train/arrest_model.joblib` (md5 `aa8eb435…`, identical to `report/arrest_model.joblib`) is a dict:

```python
{
  "model": Pipeline([("standardscaler", StandardScaler()),
                     ("svc", SVC(class_weight="balanced", probability=True, random_state=0))]),
  "threshold": 0.421,
  "features": ["mean_rr", "sdnn", "rmssd", "pnn50", "sd1", "sd2", "sd1_sd2"],
  "name": "SVM (RBF)",
}
```

- `classes_ = [0, 1]`, so `predict_proba(...)[:, 1]` is P(pre-arrest) as trained.
- The scaler is inside the pipeline. No separate scaler, feature-column, or threshold files exist or are needed.
- It came from the **notebook**. `train/train.py` trains a **Random Forest** and saves a dict *without*
  a `name` key. **Running `train/train.py` overwrites the deployed SVM with an RF** (CV AUROC 0.887,
  Youden threshold ≈ 0.49). Don't run it unless you mean to replace the model.

### Runtime score inversion (important)

`app.py` (and `predict_from_raw`) do **not** use the model's probability directly:

```python
_threshold = 1.0 - artifact["threshold"]        # 1 - 0.421 = 0.579
proba      = 1.0 - model.predict_proba(X)[0, 1] # displayed "risk"
label      = "Pre-arrest" if proba >= _threshold else "Normal"
```

So the shown risk is P(normal) according to the trained model, labelled as pre-arrest risk. The model
itself is not inverted: its `predict_proba` and `decision_function` agree, and pre-arrest = class 1. The
inversion was added so the two synthetic demo images show the intended labels:

| Demo image | Features (mean_rr, sdnn, rmssd, pnn50, sd1, sd2, sd1_sd2) | Raw P(class 1) | Displayed |
| --- | --- | ---: | --- |
| `sample_ecg_180sec.png` (180 s, 18000×300 px → 100 Hz, 226 beats) | 0.727, 0.011, 0.013, 0.000, 0.009, 0.012, 0.733 | 0.996 | Normal, 0.0039 |
| `sample_ecg_prearrest_130sec.png` (130 s, 13000×300 px → 100 Hz, 218 beats) | 0.529, 0.077, 0.068, 0.354, 0.048, 0.098, 0.487 | 0.139 | Pre-arrest, 0.8614 |

Both demo traces are outside the training distribution. The "normal" demo has almost no variability,
and the "pre-arrest" demo is fast and highly variable. The inversion makes the demo work, but it flips
the decision on real PhysioNet-like inputs. If you touch the scoring, remove or change the inversion
**and** replace or regenerate the demo images together, or the demo breaks. Don't change one without the other.

`GET /health` reports the *effective* threshold: `{"model_name":"arrest_model.joblib","status":"ok","threshold":0.579}`.

---

## 7. Runtime architecture and request flow

```mermaid
flowchart TD
  A[Browser :3000] -->|multipart ecg_image + duration_seconds| B[Next.js route.ts /api/predict]
  B -->|POST http://127.0.0.1:5000/api/predict_image| C[Flask app.py]
  C --> D[image_to_signal.image_to_ecg_signal]
  D -->|1 value per pixel column; fs = width / duration| E[validate 50–2000 Hz]
  E --> F[NeuroKit2 ecg_clean + ecg_peaks]
  F --> G[raw_to_hrv_features.r_peaks_to_features → 7 features]
  G --> H[SVM pipeline predict_proba]
  H --> I[score = 1 − p; label vs 0.579]
  I --> J[JSON + base64 sanity plot]
  J --> B --> A
```

### Step by step

1. **UI (`page.tsx`):** drag-and-drop or pick an image, enter a duration (default 180; quick pills 130/180/300),
   or load a built-in sample from `/samples/`. The client checks 5 ≤ duration ≤ 3600, then posts `FormData` to `/api/predict`.
2. **Proxy (`route.ts`):** checks that both fields are present and forwards them to Flask (the URL is hard-coded to `127.0.0.1:5000`).
3. **Flask validation:** the model must be loaded (else 503), a file must be present, and duration must be numeric and within 5–3600 s.
4. **Digitizer (`image_to_signal.py`):**
   - Converts to RGB and downsizes if wider than 20000 px. Rejects images smaller than 20×20.
   - Background = median colour of the four 5×5 corner patches.
   - Mask = pixels whose RGB distance from the background exceeds `max(30, 0.25 · max_diff)`.
   - Signal value per column = midpoint of the masked rows (min+max)/2. Needs ≥ 50% of columns with trace.
   - Interpolates gaps, flips vertically, and centres on zero. The amplitude is arbitrary; only R-peak timing matters.
5. **Sampling rate** = `len(signal) / duration` = image width in px ÷ seconds. Must be 50–2000 Hz.
   Use a wide image: for 180 s at 100 Hz you need 18000 px.
6. **Peaks + features (`raw_to_hrv_features.py`):** `nk.ecg_clean` → `nk.ecg_peaks` → at least **150** R-peaks →
   the same RR cleaning and 7 features as in training. Raises `ValueError` (returned as HTTP 400) if there are too few beats.
7. **Inference:** see §6. The response:

```json
{ "label": "Normal|Pre-arrest", "probability": 0.0039, "threshold_used": 0.579,
  "beats_detected": 226, "sampling_rate_used": 100.0, "plot_uri": "data:image/png;base64,..." }
```

### Flask API

| Route | Method | Input | Notes |
| --- | --- | --- | --- |
| `/health` | GET | — | 200 `ok` or 503 `not_ready`; the threshold is the effective value 0.579 |
| `/api/predict_image` | POST | multipart `ecg_image`, `duration_seconds` | Used by the UI; returns the sanity plot |
| `/api/predict` | POST | JSON `sampling_rate` + exactly one of `r_peaks` (sample indices) or `ecg_signal` | No plot; `beats_detected` only for `r_peaks` |

Errors are JSON `{"error": "..."}`: 400 for validation or `ValueError`, 500 for unexpected errors, 503 if the model is not loaded.
`load_artifacts()` runs both under `python app.py` and on import (for WSGI servers and the Flask test client).

---

## 8. Commands

```bash
# Backend (repo root)
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py                                   # http://127.0.0.1:5000/health

# Frontend
cd frontend && npm install && npm run dev       # http://localhost:3000
npm run build && npm start                      # production build
npm run lint

# Quick end-to-end check without starting servers (expected: Normal / Pre-arrest, see §6)
venv/bin/python -c "import app; c=app.app.test_client(); \
r=c.post('/api/predict_image', data={'ecg_image':(open('TestImages/sample_ecg_180sec.png','rb'),'a.png'),'duration_seconds':'180'}); \
print({k:v for k,v in r.json.items() if k!='plot_uri'})"

# Raw R-peak API
curl -X POST http://127.0.0.1:5000/api/predict -H 'Content-Type: application/json' \
  -d '{"sampling_rate":250,"r_peaks":[...>=150 sample indices...]}'

# Retraining
#   Deployed model  → run Notebook/FinalTrainedandReport.ipynb (Colab), copy report/arrest_model.joblib to train/
#   RF-only script  → cd train && python train.py   (downloads full SDDB+NSRDB into train/data/, OVERWRITES the artifact)

# Report (Windows scripts provided)
majorprojectreport/compile.ps1 | compile.bat     # Tectonic build → main.pdf / final_report.pdf
```

There is no automated test suite. Chapter 7 of the report lists recommended tests.

---

## 9. Known inconsistencies / gotchas

These are real differences between the code and the docs. Fix them deliberately, not as a side effect:

1. **The README says the active model is a "300-tree balanced Random Forest"** with AUROC 0.887 / acc 0.844 /
   sens 0.853 / spec 0.833 and threshold 0.421. The artifact is actually the **SVM (RBF)** (AUROC 0.942 / acc 0.912 /
   sens 0.927 / spec 0.896). 0.421 is the SVM's threshold; the RF's was 0.490. The README mixes the two.
2. **Score inversion** in `app.py` and `predict_from_raw` (§6). It is the reason the demo works, and it is
   inconsistent with how the model was trained.
3. **Stale "90 HRV features" / scaler references:** the `app.py` module docstring (mentions
   `random_forest_prearrest.joblib` and scaling), the `frontend/src/app/layout.tsx` meta description ("90 HRV
   physiological biomarkers"), and `majorprojectreport/README.md` (mentions `main.py`, `NewModel/`, and `models/*.pkl`,
   none of which exist). The current pipeline uses **7** features and a single joblib file.
4. **`scripts/`** is an older pipeline: NeuroKit2 `nk.hrv` features, SDDB labels based on time to the *end of the recording*
   (≤ 30 min = 1, ≥ 60 min = 0) rather than to VF onset, and a 1-min sliding window. Its output is not used by the app or the deployed model.
5. **`src/raw_to_hrv_features.py` `__main__` self-test** prints `HRV_MeanNN`/`HRV_SDNN`/`HRV_RMSSD` columns, which no
   longer exist, so it fails with a `KeyError`. The `feature_columns_path`, `scaler_path`, and `threshold_path` parameters are unused leftovers.
6. `train/train.py` comment says windows end "1..30 min" before VF onset; the offsets actually go to 29 min (1740 s).
7. The Next.js proxy URL and the Flask host/port are hard-coded (`127.0.0.1:5000`). There is no env config.
8. `scikit-learn==1.6.1` is pinned because the SVM was pickled with it. Upgrading may break or silently change `joblib.load`.
9. `frontend/AGENTS.md`: Next.js 16 has breaking changes compared with older versions. Check `frontend/node_modules/next/dist/docs/` before editing frontend code.

---

## 10. Limitations (keep these in the report and UI)

- Small cohort: 38 records (20 SDDB, 18 NSRDB) and 570 windows. Validation is retrospective and grouped by record; there is no external or prospective validation.
- Class is confounded with database: every positive comes from SDDB and every negative from NSRDB, so the model may partly learn database or Holter differences.
- Labels describe *time before VF onset*. Predictions are HRV pattern similarity, not a diagnosis, and say nothing about MI or ST changes.
- The image digitizer is heuristic. Gridlines, axis labels, legends, cropping, low contrast, or photos of paper all corrupt the signal. The duration must be accurate because it sets the sampling rate.
- At least 150 valid beats are required (roughly 2–3 min at resting heart rates).
- Calibration: SVM probabilities come from Platt scaling, and the runtime additionally inverts them (§6). Treat the displayed score as a ranking, not a calibrated risk.
- The Flask dev server and `CORS: *` are for local use only.

---

## 11. Conventions for working in this repo

- Keep the 7-feature list and its order identical across `train.py`, the notebook, and `src/raw_to_hrv_features.py`.
- Any new model artifact must stay a dict with `model`, `threshold`, and `features` (and ideally `name`), because `app.py` reads these keys.
- If you change the model, threshold, or scoring, update this file, `README.md`, and the results chapter
  (`majorprojectreport/chapters/chapter8.tex`) together, and re-check both demo images.
- Report numbers from grouped cross-validation, not in-sample fits.
- Don't commit `train/data/`, `data/`, `models/`, `node_modules/`, `.next/`, or LaTeX build files (already git-ignored).
