# EEG Alpha Decoding
### An end-to-end DSP and machine-learning experiment with real resting EEG

**Goal:** distinguish eyes-open and eyes-closed baseline EEG from occipital spectral features. This is a personal, AI-assisted engineering research prototype, motivated by brain–computer interface applications. It is not a medical diagnostic device and does not infer a person's intentions or thoughts.

![Real EEG evaluation: normalized spectra and grouped held-out confusion matrix](results/report.svg)

## Results — reproducible pilot on EEGMMIDB

The first 20 participants (IDs 001–020, not selected by model accuracy) were requested from the open EEG Motor Movement/Imagery Database. Both resting runs were read for each. The same prespecified signal-quality rule excluded six participants with fewer than three usable windows in either condition. The remaining 14 participants contributed 28 recordings and 334 accepted windows (171 eyes open, 163 eyes closed).

| Model | Window balanced accuracy | Window ROC AUC | Recording balanced accuracy | Recording ROC AUC |
|---|---:|---:|---:|---:|
| Alpha-only logistic regression | 76.2% | 0.805 | 78.6% | 0.883 |
| Multiband logistic regression | 77.0% | 0.809 | 78.6% | 0.867 |

These are five-fold **participant-disjoint out-of-fold predictions**, not training scores. The multiband model correctly classified 22 of 28 held-out recordings; the other 6 were misclassified. Its recording confusion matrix (rows true, columns predicted; open then closed) is [[12, 2], [4, 10]]. The simpler alpha-only baseline achieved the same recording accuracy and slightly higher recording AUC; there is no evidence here that the extra features meaningfully improve generalization.

See [metrics](results/metrics.json) for each fold and all exclusion counts; [manifest](results/data_manifest.json) records SHA-256 digests of the included EDF files. There is substantial fold-to-fold variation, and the sample is small.

## Design

```mermaid
flowchart LR
    A[Public EDF recording] --> B[O1 / Oz / O2 at 160 Hz]
    B --> C[4-second windows + quality gate]
    C --> D[Welch PSD]
    D --> E[Relative bandpower + spectral entropy]
    E --> F[StandardScaler + logistic regression]
    F --> G[GroupKFold by participant]
    G --> H[Held-out metrics + visual report]
```

- **Input:** PhysioNet EEGMMIDB 1.0.0, run 01 (eyes open) and run 02 (eyes closed). Read using MNE. Only O1, Oz and O2 are analyzed; volts are converted to microvolts. Check the expected sampling frequency (160 Hz).
- **Windowing:** exclude the initial/final four seconds, then use non-overlapping four-second windows.
- **Quality control:** reject any window with non-finite data, a channel peak-to-peak value above 300 µV or channel standard deviation under 0.1 µV. Exclude a participant if either class has fewer than three valid windows. The rules are simple engineering choices, not clinical artifact labels.
- **Features:** Hann-window Welch PSD with two-second segments and 50% overlap (0.5 Hz grid). Relative power is normalized per channel over 4–30 Hz before averaging channels. Theta: 4–<8 Hz; alpha: 8–<13 Hz; beta: 13–30 Hz; log alpha/beta ratio; normalized spectral entropy.
- **Validation:** GroupKFold assigns every window from a participant to the same fold. The scaler and model are fitted only on the training participants. Pool only held-out probabilities for metrics; average per recording for recording-level scores. Compare multiband features with an alpha-only baseline and report both.
- **Visual report:** group-average normalized spectra are averaged within each recording first, then across recordings; confusion counts show held-out recording errors.

## Reproduce

Python 3.12 was used with the exact dependency versions in requirements.txt.

```sh
python -m venv .venv
# Activate environment; Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_pipeline
python pipeline.py --download --subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
```

By default downloads are saved locally in data/ (approximately 50 MB for 20 paired runs), ignored by Git. Subsequent executions can omit --download. Results are saved under results/. The provided experiment uses the first 20 participants and a fixed grouped validation scheme. To investigate all available participants, use the same code and generate a separate experiment result; do not overwrite this pilot when comparing settings.

### Verification

Six automated tests passed: alpha and beta spectral peaks, invalid/flat/large-amplitude signal rejection, window count, subject leakage prevention and evaluation behavior with a synthetic separable dataset. Synthetic tests validate mechanics only; the reported metrics above come from actual public EEG, not simulation.

## Limitations and future work

- Pilot cohort (14 included); fixed quality thresholds and subject selection can bias results. Validate on a larger cohort, quantify uncertainty at the participant level, and use an independent dataset before making broad claims.
- Baseline recordings are sequential; classification may capture protocol effects or artifacts, not exclusively alpha physiology. No ICA or expert artifact annotation is performed.
- Offline analysis is not real-time EEG acquisition. For a live BCI demonstration, begin with replay and latency measurements, then use an appropriate isolated/safe EEG acquisition system and compare against held-out data.
- No claims of mental-state diagnosis, deception detection, or neural intent decoding.

## Dataset and attribution

Data source: Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset*, version 1.0.0. PhysioNet. DOI [10.13026/C28G6P](https://doi.org/10.13026/C28G6P). [Dataset and license (Open Data Commons Attribution License v1.0)](https://physionet.org/content/eegmmidb/1.0.0/). The recordings were contributed by the BCI2000 developers. Raw recordings are not included in this repository; all plots are aggregated, and only public dataset identifiers and file digests are retained.

Goldberger, A. L. et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals*. Circulation.

Software reference: [MNE EEGBCI dataset documentation](https://mne.tools/stable/documentation/datasets.html#eegbci-motor-imagery).
