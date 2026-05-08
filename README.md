# Detection and Classification of GNSS Interference Using Transformed-Domain Signal Analysis and Machine Learning

This repository contains the implementation notebook and supporting project materials for a simulation-based study on **Global Navigation Satellite System (GNSS) interference detection and classification** using **transformed-domain signal analysis** and **machine learning**.

The project was developed for the module **Applied AI in Space Data and Systems** as part of the **MSc Satellite Systems Engineering** programme at the **University of Bradford**.

---

## Project Overview

GNSS receivers are vulnerable to radio-frequency interference because satellite navigation signals are received at very low power. Interference can degrade acquisition, distort tracking loops, reduce carrier-to-noise density ratio, and cause unreliable positioning, navigation and timing outputs.

This project investigates a defensive signal-processing and machine-learning pipeline for identifying GNSS interference from simulated GPS L1 C/A-like complex baseband signals. The workflow performs both:

- **Binary detection:** clean signal vs interference present
- **Multi-class classification:** identification of the specific interference type

The project uses **Short-Time Fourier Transform (STFT) spectrograms** as the main transformed-domain representation and compares two machine-learning approaches:

1. **Support Vector Machine (SVM)** using statistical and spectral features
2. **Convolutional Neural Network (CNN)** using spectrogram images

---

## Interference Classes

The simulated dataset contains seven classes:

| Class ID | Class Name | Description |
|---:|---|---|
| 0 | `clean` | Simulated clean GPS L1 C/A-like GNSS signal with noise |
| 1 | `cw_jamming` | Continuous-wave narrowband jamming |
| 2 | `multitone_jamming` | Multiple narrowband jamming tones |
| 3 | `chirp_jamming` | Linear frequency-modulated sweep/chirp jamming |
| 4 | `broadband_jamming` | Wideband noise-like jamming |
| 5 | `pulsed_interference` | Time-localised burst interference |
| 6 | `spoofing_like` | Delayed and Doppler-shifted GNSS-like replica |

---

## Methodology

The project follows the pipeline below:

```text
Simulated GPS L1 C/A-like I/Q Signal
        ↓
Interference Injection
(clean, CW, multitone, chirp, broadband, pulsed, spoofing-like)
        ↓
Preprocessing
(DC removal, normalisation, noise-controlled simulation)
        ↓
Transformed-Domain Analysis
(STFT spectrogram generation)
        ↓
Feature Extraction
(statistical features + spectrogram images)
        ↓
Machine Learning
(SVM baseline + CNN spectrogram classifier)
        ↓
Evaluation
(accuracy, precision, recall, F1-score, confusion matrix, ROC/AUC)
        ↓
Receiver-Level Interpretation
(detection probability, false alarm probability, acquisition robustness)
```

---

## Technical Workflow

### 1. Signal Simulation

A simplified GPS L1 C/A-like baseband signal is generated using:

- GPS C/A-style PRN spreading code
- Oversampling at approximately four samples per chip
- Random Doppler-like frequency offset
- Complex baseband representation
- Additive white Gaussian noise

The received signal model is:

```math
y[n] = s[n] + i[n] + w[n]
```

where:

- `s[n]` is the simulated authentic GNSS-like signal
- `i[n]` is the interference component
- `w[n]` is additive white Gaussian noise

### 2. Interference Injection

Different interference classes are synthetically injected into the simulated clean signal. Each class is designed to produce a distinct time-frequency signature.

### 3. Preprocessing

The preprocessing stage includes:

- DC offset removal
- Signal power normalisation
- Noise-controlled simulation
- Fixed-length signal windows

### 4. Transformed-Domain Analysis

The project uses STFT spectrograms to represent how spectral content evolves over time. Spectrograms are used because jamming and spoofing-like behaviours can become more separable in the time-frequency domain than in raw I/Q samples.

Examples:

| Interference Type | Expected Spectrogram Signature |
|---|---|
| CW jamming | Horizontal ridge |
| Multitone jamming | Multiple horizontal ridges |
| Chirp jamming | Diagonal/sweep ridge |
| Broadband jamming | Raised noise floor |
| Pulsed interference | Time-localised bursts |
| Spoofing-like anomaly | Similar to GNSS-like structure, harder to distinguish |

### 5. Machine Learning

Two models are evaluated:

#### SVM Baseline

The SVM uses statistical and spectral features such as:

- Mean power
- Peak power
- Peak-to-average power ratio
- Kurtosis
- Skewness
- Spectral entropy
- Spectral flatness
- Bandwidth occupancy
- Burstiness
- Peak frequency

#### CNN Spectrogram Classifier

The CNN uses STFT spectrogram images as input and performs multi-class classification across the seven classes.

---

## Dataset Configuration

| Parameter | Value |
|---|---:|
| Sampling frequency | 4.092 MHz |
| Samples per signal window | 4092 |
| Signal duration | 1 ms |
| Classes | 7 |
| Samples per class | 400 |
| Total samples | 2800 |
| Spectrogram image size | 160 × 160 |
| Models | SVM and CNN |

---

## Results Summary

### Multi-Class Classification

| Model | Accuracy | Precision | Recall | F1-score | Micro-AUC |
|---|---:|---:|---:|---:|---:|
| SVM | 0.8286 | 0.8527 | 0.8286 | 0.8327 | 0.9815 |
| CNN | 0.2964 | 0.2408 | 0.2964 | 0.1864 | 0.6122 |

### Binary Detection: Clean vs Interference

| Model | Accuracy | Precision | Probability of Detection / Recall | F1-score | AUC |
|---|---:|---:|---:|---:|---:|
| SVM | 0.9429 | 0.9480 | 0.9875 | 0.9673 | 0.9637 |
| CNN | 0.8571 | 0.8571 | 1.0000 | 0.9231 | 0.5355 |

The SVM achieved stronger performance in this implementation because the statistical and spectral features provided compact and discriminative representations for the simulated dataset. The CNN requires further optimisation, stronger regularisation, improved train/validation splitting, and potentially more representative spectrogram training samples to generalise effectively.

---

## Key Outputs

The notebook generates:

- Representative STFT spectrograms
- Dataset class distribution chart
- Statistical feature distribution plots
- SVM confusion matrix
- SVM ROC curves
- CNN architecture diagram
- CNN training curves
- CNN confusion matrix
- CNN ROC curves
- Binary detection threshold analysis
- CAF-like correlation demonstration
- CSV result tables
- JSON results summary

---

## Repository Structure

A recommended repository structure is:

```text
GNSS-Interference-Detection-and-Classification-/
│
├── GNSS_Interference_Detection and Classification__Final.ipynb
├── README.md
│
├── figures/
│   ├── figure_representative_spectrogram_panel.png
│   ├── figure_svm_classification_confusion_matrix.png
│   ├── figure_svm_detection_roc.png
│   ├── figure_cnn_classification_confusion_matrix.png
│   └── figure_cnn_multiclass_roc.png
│
├── results/
│   ├── table_model_performance_comparison.csv
│   ├── table_dataset_summary.csv
│   └── results_summary.json
│
└── report/
    └── Individual_Report_GNSS_Interference_Detection.pdf
```

---

## How to Run the Notebook

### Option 1: Google Colab

1. Open the notebook in Google Colab.
2. Mount Google Drive when prompted.
3. Run the cells sequentially from top to bottom.
4. Generated figures and result tables will be saved to the configured project directory.

### Option 2: Local Python Environment

Create a virtual environment and install the required packages:

```bash
pip install numpy scipy pandas scikit-learn tensorflow opencv-python tqdm matplotlib
```

Then open the notebook using Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

---

## Dependencies

The project uses:

- Python 3.x
- NumPy
- SciPy
- Pandas
- Matplotlib
- OpenCV
- Scikit-learn
- TensorFlow / Keras
- tqdm

---

## Safety and Responsible Use

This project is strictly for **academic, defensive and simulation-based research**.

No real GNSS jamming or spoofing was transmitted, radiated or tested over the air. All interference scenarios were generated synthetically in software to study detection and classification methods.

This repository must not be used to interfere with operational GNSS systems or to support unauthorised RF transmission.

---

## Limitations

- The dataset is simulation-based and does not fully represent real RF front-end effects.
- The spoofing-like class is a simplified delayed GNSS-like replica, not a complete operational spoofing model.
- The CNN result in this implementation requires further optimisation.
- Real-world validation using SDR recordings or public datasets such as TEXBAT is required before deployment.
- Real-time receiver deployment would require computational optimisation, potentially using FPGA, DSP or embedded GPU acceleration.

---

## Future Work

Recommended future improvements include:

- Validation using real passive SDR GNSS recordings
- Integration with public spoofing datasets such as TEXBAT
- Comparison with advanced transforms such as WVD, CWT, SPWVD, Hough Transform and FrFT
- Improved CNN architecture and train/test splitting
- Real-time implementation on FPGA or embedded GPU
- Multi-antenna spoofing detection using angle-of-arrival consistency
- Receiver-domain validation using acquisition and tracking metrics

---

## Academic Context

This project supports the assessment requirements for the module **Applied AI in Space Data and Systems**, focusing on:

- GNSS interference modelling
- Transformed-domain signal analysis
- Machine learning for interference detection and classification
- SVM and CNN-based evaluation
- ROC/AUC and receiver-level interpretation
- Discussion of strengths, limitations and future work

---

## Author

**Zahid Hasan Shovon**  
MSc Satellite Systems Engineering  
University of Bradford  

---

## Suggested Citation

If referencing this project, use:

```text
Z. H. Shovon, "Detection and Classification of GNSS Interference Using Transformed-Domain Signal Analysis and Machine Learning," MSc Satellite Systems Engineering, University of Bradford, 2026.
```

---

## License

This repository is intended for academic coursework and educational use. Please contact the author before reusing or redistributing substantial parts of the work.
