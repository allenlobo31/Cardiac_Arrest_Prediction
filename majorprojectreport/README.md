# Detection of Heart Attack in Pre-Cardiac Arrest Cases
### ECG-Based Pre-Arrest Risk Prediction Using Machine Learning
**Undergraduate Engineering Major Project Report**  
*Department of Computer Science and Business Systems, Srinivas Institute of Technology (SIT), Mangaluru*  
*Affiliated to Visvesvaraya Technological University (VTU), Belagavi (Academic Year 2026–27)*

---

## 👥 Student Project Team
*(Preserved in strict official submission order)*

1. **Allen Lobo** (USN: `4SN23CB002`)
2. **Dhanush A** (USN: `4SN23CB011`)
3. **Manish R Shetty** (USN: `4SN23CB017`)
4. **Vaishak R Shetty** (USN: `4SN23CB051`)

**Project Guide & HOD:** Shailesh Shetty S., Professor  
**Principal:** Dr. Shrinivasa Mayya. D.  

---

## 📖 Project Overview

This project documents an end-to-end prototype machine-learning pipeline for electrocardiogram (ECG) waveform plot digitization, heart rate variability (HRV) feature extraction, and pre-cardiac arrest risk prediction. Developed as an undergraduate engineering major project, the prototype explores how computational tools can extract discrete biosignals from uncalibrated 2D waveform plot images and evaluate autonomic decompensation.

### ⚠️ Medical Scope and Clinical Disclaimer
* **Medical Distinction:** While the official project title references *"Detection of Heart Attack in Pre-Cardiac Arrest Cases"*, the underlying system evaluates whether an ECG recording exhibits autonomic characteristics of a **pre-cardiac arrest risk state**. It does **not** evaluate morphological ST-segment elevations or detect acute coronary thrombi (Myocardial Infarction). Equating an HRV-based pre-arrest classification with an acute myocardial infarction diagnosis is medically invalid.
* **Prototype Status:** The software is strictly an **educational and research engineering prototype**. It has **not** been clinically validated on prospective patient cohorts and is **not** a certified medical device.

---

## 🏗️ Documented Architecture & Component Breakdown
*(Based strictly on the detailed technical project review)*

The repository encompasses several decoupled layers:

### 1. `app.py` (Legacy Flask Serving Layer)
* Serves the legacy model and pre-computed artifacts.
* Ingests uploaded ECG plot images and manual duration parameters.
* Validates sampling rate and input duration.
* Calls the digitization heuristic and HRV extraction module.
* Applies `models/feature_scaler.pkl` and `models/trained_model.pkl`.
* Uses `models/chosen_threshold.json` to categorize inputs into **Normal** vs. **Pre-Arrest**.
* Generates an inline **beat-detection sanity plot** displaying detected R-peaks over the reconstructed waveform.
* Exposes JSON API endpoints and error-handling routines.

### 2. `main.py` (NewModel Runtime Entry Point)
* Runtime execution script for the newer `NewModel/` pipeline.
* Integrates `NewModel/pre_arrest_features.py` for patient-relative feature engineering.
* Loads `NewModel/pre_arrest_predictor.joblib`.
* Ingests R-peak information, tracks historical patient buffers, computes personalized z-score transformations, and applies rolling risk smoothing.

### 3. `src/image_to_signal.py` (Heuristic Digitizer)
* Ingests an uploaded ECG waveform image matrix.
* Estimates background chromaticity by sampling $10 \times 10$ pixel patches at the four canvas corners.
* Segments non-background pixels based on color distance thresholding.
* Averages foreground vertical pixel coordinates across each image column to extract the waveform trace.
* Inverts vertical coordinates and subtracts the global mean to center the signal at zero baseline.
* **Limitations:** It is an uncalibrated heuristic, not a lab-grade or medical scanner. It lacks physical voltage ($10\,\text{mm/mV}$) and paper speed ($25\,\text{mm/s}$) calibration and is sensitive to grid lines, axis markings, and non-uniform backgrounds.

### 4. `src/raw_to_hrv_features.py` (Biosignal & HRV Engine)
* Receives raw synthesized signals and sampling rate $f_s = \text{width} / \text{duration}$.
* Applies NeuroKit2 zero-phase Butterworth bandpass filtering ($0.5\text{--}40\,\text{Hz}$) and QRS peak detection.
* **Mandatory 150-Beat Gate:** Strictly enforces a minimum count of at least 150 detected beats before computing HRV metrics. Recordings below 150 beats are rejected to guarantee statistical validity.
* Extracts time-domain ($\overline{RR}$, SDNN, RMSSD, pNN50), frequency-domain (VLF, LF, HF, LF/HF), and Poincaré nonlinear metrics ($SD_1, SD_2$).
* Aligns output columns with `models/feature_columns.json`.

### 5. `models/` (Legacy Artifacts)
* `trained_model.pkl`: Serialized baseline classifier.
* `feature_scaler.pkl`: StandardScaler fitted to training feature distributions.
* `feature_columns.json`: Strict schema ordering for input feature DataFrames.
* `chosen_threshold.json`: Calibrated decision threshold.

### 6. `NewModel/` (Patient-Relative Pipeline)
* `pre_arrest_predictor.joblib`: Serialized patient-relative classifier.
* `pre_arrest_features.py`: Computes expanding baseline statistics ($\mu_t, \sigma_t$), z-score deviations ($z_t = (x_t - \mu_t)/\sigma_t$), and rolling risk smoothing.
* Contains evaluation CSV archives and performance plots.

### 7. `templates/index.html` (Web Interface)
* User interface accepting image upload and duration input.
* Displays prediction badge, heart rate statistics, and the sanity check verification plot.

---

## 🔍 Critical Finding: Dual Model Pipelines & Canonical Ambiguity

An important architectural finding documented in the review is the coexistence of two independent pipelines:
1. **The Legacy Pipeline (`app.py` + `models/`)**: Cross-sectional population-level classification with static decision thresholds.
2. **The NewModel Pipeline (`main.py` + `NewModel/`)**: Longitudinal patient-relative z-score modeling against personal resting baselines.

The repository does not designate a single canonical production model. While the patient-relative approach is scientifically more nuanced, the presence of competing entry points without unified versioning represents an architectural governance risk.

---

## 📊 Datasets & Reproducibility Boundaries

The project documentation references two public PhysioNet archives:
* **MIT-BIH Normal Sinus Rhythm Database (NSRDB):** 18 long-term Holter recordings from healthy subjects ($f_s = 128\,\text{Hz}$).
* **Sudden Cardiac Death Holter Database (SDDB):** 23 long-term Holter recordings from patients experiencing sudden cardiac arrest and ventricular tachyarrhythmias ($f_s = 250\,\text{Hz}$).

**Reproducibility Note:** The full raw PhysioNet records and pre-extracted feature caches are not hosted directly within the active codebase repository snapshot. Independent reproduction of the training pipeline depends on re-executing data preparation notebooks against external PhysioNet data sources.

---

## 🛠️ LaTeX Major Project Report & Compilation Instructions

The major project report strictly preserves the institutional **Srinivas Institute of Technology / VTU Overleaf LaTeX Template** (`report` class, 12pt, Times New Roman, double-bordered front matter, VTU chapter numbering).

### One-Click Compilation & Preview
Automated compilation scripts have been provided in the workspace:

* **Windows Command Prompt / Double-Click:**
  ```cmd
  compile.bat
  ```
* **PowerShell:**
  ```powershell
  .\compile.ps1
  ```
* **Direct Compiler Execution (using bundled Tectonic engine):**
  ```cmd
  .\.bin\tectonic.exe main.tex
  copy /y main.pdf final_report.pdf
  ```

### Document Deliverables:
* `final_report.pdf`: Complete, compiled major project report with figures, tables, pseudocode, algorithms, and references.
* `main.tex`: Root LaTeX project file.
* `chapters/`: Modular chapter source files (`chapter1.tex` through `chapter9.tex`).
* `references.bib`: Verified peer-reviewed bibliography (IEEEtran format).
