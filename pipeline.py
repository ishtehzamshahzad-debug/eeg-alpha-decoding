"""Reproducible resting EEG classification with subject-disjoint validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://physionet.org/files/eegmmidb/1.0.0"
CHANNELS = ("O1", "Oz", "O2")
WINDOW_SECONDS = 4
TRIM_SECONDS = 4
PEAK_TO_PEAK_LIMIT_UV = 300.0
MIN_STD_UV = 0.1
FEATURE_NAMES = ("theta_relative", "alpha_relative", "beta_relative",
                 "log_alpha_beta", "spectral_entropy")
LABELS = {1: 0, 2: 1}  # EO=0, EC=1 according to dataset baseline protocol.
EPS = 1e-12


def load_recording(path: Path) -> tuple[np.ndarray, float]:
    """Use MNE's EDF reader, returning only occipital EEG, in microvolts."""
    import mne
    from mne.datasets import eegbci
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    eegbci.standardize(raw)
    missing = set(CHANNELS) - set(raw.ch_names)
    if missing:
        raise ValueError(f"{path.name}: missing channels {sorted(missing)}")
    if float(raw.info["sfreq"]) != 160.0:
        raise ValueError(f"{path.name}: expected 160 Hz, got {raw.info['sfreq']}")
    return raw.get_data(picks=list(CHANNELS)) * 1e6, float(raw.info["sfreq"])


def extract_window(data: np.ndarray, sfreq: float):
    """Fixed, label-independent quality gate and Welch power features."""
    n = round(WINDOW_SECONDS * sfreq)
    if (data.ndim != 2 or data.shape != (len(CHANNELS), n)
            or not np.isfinite(data).all()):
        return None
    if (np.max(np.ptp(data, axis=1)) > PEAK_TO_PEAK_LIMIT_UV
            or np.min(np.std(data, axis=1)) < MIN_STD_UV):
        return None
    freq, psd = welch(data, fs=sfreq, window="hann",
                      nperseg=round(2 * sfreq), noverlap=round(sfreq),
                      detrend="constant", scaling="density", axis=-1)
    # Normalize each channel over the prespecified 4–30 Hz band, then average.
    # This avoids absolute-amplitude dominance by a single electrode.
    mask = (freq >= 4) & (freq <= 30)
    total = psd[:, mask].sum(axis=1)
    if not np.isfinite(total).all() or np.any(total <= 0):
        return None
    norm = (psd / total[:, None]).mean(axis=0)
    theta = norm[(freq >= 4) & (freq < 8)].sum()
    alpha = norm[(freq >= 8) & (freq < 13)].sum()
    beta = norm[(freq >= 13) & (freq <= 30)].sum()
    distribution = norm[mask]
    entropy = -np.sum(distribution * np.log(distribution + EPS)) / np.log(mask.sum())
    features = np.array([theta, alpha, beta, np.log((alpha + EPS)/(beta + EPS)), entropy])
    return features, freq, norm


def windows(data: np.ndarray, sfreq: float):
    trim = round(TRIM_SECONDS * sfreq)
    length = round(WINDOW_SECONDS * sfreq)
    for start in range(trim, data.shape[-1] - trim - length + 1, length):
        yield data[:, start:start + length]


def get_edf(root: Path, subject: int, run: int) -> Path:
    name = f"S{subject:03d}R{run:02d}.edf"
    path = root / name
    if path.exists():
        return path
    root.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{SOURCE}/S{subject:03d}/{name}", timeout=60) as response:
        payload = response.read()
    temp = path.with_suffix(".part")
    temp.write_bytes(payload)
    temp.replace(path)
    return path


def grouped_splits(features, labels, groups):
    """Every window of a participant is assigned to one fold only."""
    cv = GroupKFold(n_splits=5)
    for train, test in cv.split(features, labels, groups):
        if set(groups[train]).intersection(groups[test]):
            raise AssertionError("participant leakage")
        yield train, test


def evaluate(features, labels, groups, runs, feature_indices):
    """Scaling and fitting happen inside each training fold only."""
    predictions = np.empty(len(labels), dtype=float)
    folds = []
    for train, test in grouped_splits(features, labels, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
        model.fit(features[train][:, feature_indices], labels[train])
        probabilities = model.predict_proba(features[test][:, feature_indices])[:, 1]
        predictions[test] = probabilities
        folds.append({
            "n_test_subjects": int(len(np.unique(groups[test]))),
            "n_test_windows": int(len(test)),
            "balanced_accuracy": float(balanced_accuracy_score(labels[test], probabilities >= .5))
        })
    # Recording-level results aggregate OOF probabilities from each recording.
    # No test labels feed feature scaling or model fitting.
    run_labels, run_prob = [], []
    for run in np.unique(runs):
        selected = runs == run
        assert np.unique(labels[selected]).size == 1
        run_labels.append(int(labels[selected][0]))
        run_prob.append(float(predictions[selected].mean()))
    run_prob = np.array(run_prob)
    return {
        "window_balanced_accuracy": float(balanced_accuracy_score(labels, predictions >= .5)),
        "window_auc": float(roc_auc_score(labels, predictions)),
        "window_confusion": confusion_matrix(labels, predictions >= .5, labels=[0, 1]).tolist(),
        "recording_balanced_accuracy": float(balanced_accuracy_score(run_labels, run_prob >= .5)),
        "recording_auc": float(roc_auc_score(run_labels, run_prob)),
        "recording_confusion": confusion_matrix(run_labels, run_prob >= .5, labels=[0, 1]).tolist(),
        "folds": folds
    }


def run_experiment(root, output, subjects, download=False):
    output.mkdir(parents=True, exist_ok=True)
    features, labels, groups, runs = [], [], [], []
    # Average PSD within each recording first, so recordings have equal plot weight.
    spectra = {0: [], 1: []}
    skipped, exclusions, manifest = [], [], []
    accepted = {0: 0, 1: 0}
    rejected = {0: 0, 1: 0}
    completed_subjects = []
    for subject in subjects:
        records = []
        try:
            for run in (1, 2):
                path = (get_edf(root, subject, run) if download
                        else root / f"S{subject:03d}R{run:02d}.edf")
                data, rate = load_recording(path)
                records.append((run, path, data, rate))
        except (OSError, ValueError, RuntimeError) as error:
            skipped.append({"subject": int(subject), "reason": type(error).__name__})
            continue
        processed = []
        for run, path, data, rate in records:
            candidates = [extract_window(w, rate) for w in windows(data, rate)]
            valid = [item for item in candidates if item is not None]
            label = LABELS[run]
            processed.append((run, path, label, valid, len(candidates) - len(valid)))
        # Require at least 3 usable windows for both conditions; do not retain
        # only one condition for a participant.
        if any(len(record[3]) < 3 for record in processed):
            exclusions.append({"subject": int(subject), "reason": "Insufficient valid windows in a baseline"})
            continue
        completed_subjects.append(subject)
        for run, path, label, valid, n_reject in processed:
            accepted[label] += len(valid)
            rejected[label] += n_reject
            spectra[label].append(np.mean([item[2] for item in valid], axis=0))
            freq = valid[0][1]
            for feature, _, _ in valid:
                features.append(feature)
                labels.append(label)
                groups.append(subject)
                runs.append(f"{subject:03d}-{run}")
            manifest.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    if len(completed_subjects) < 5:
        raise RuntimeError("At least five complete participants are required")
    X, y, g, run_ids = (np.array(value) for value in (features, labels, groups, runs))
    full = evaluate(X, y, g, run_ids, list(range(len(FEATURE_NAMES))))
    alpha_only = evaluate(X, y, g, run_ids, [1])
    metrics = {
        "dataset": "PhysioNet EEGMMIDB 1.0.0", "requested_subjects": list(subjects),
        "included_subjects": completed_subjects, "skipped_download_or_read": skipped,
        "excluded_quality": exclusions, "windows_accepted": accepted,
        "windows_rejected_in_included_subjects": rejected,
        "channels": list(CHANNELS), "window_seconds": WINDOW_SECONDS,
        "trim_seconds": TRIM_SECONDS, "class_order": ["eyes_open", "eyes_closed"],
        "models": {"multiband_logistic": full, "alpha_only_logistic": alpha_only}
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot_report(output, freq, spectra, full["recording_confusion"])
    print(json.dumps(metrics, indent=2))
    return metrics


def plot_report(output, freq, spectra, confusion):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for label, color, name in [(0, "#2878b5", "Eyes open"), (1, "#e07b39", "Eyes closed")]:
        ax.plot(freq, np.mean(spectra[label], axis=0), color=color, label=name)
    ax.axvspan(8, 13, color="#e8b44e", alpha=.15, label="Alpha 8–13 Hz")
    ax.set(xlim=(4, 30), xlabel="Frequency (Hz)", ylabel="Normalized power / bin",
           title="Mean occipital spectrum")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    matrix = np.array(confusion)
    ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, matrix[row, col], ha="center", va="center",
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Open", "Closed"],
           yticklabels=["Open", "Closed"], xlabel="Predicted", ylabel="True",
           title="Held-out recording confusion")
    fig.suptitle("EEG alpha decoding | Subject-disjoint five-fold evaluation")
    fig.tight_layout()
    fig.savefig(output / "report.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    subjects = sorted(set(args.subjects))
    if any(not 1 <= s <= 109 for s in subjects):
        parser.error("Subject IDs must be in [1, 109]")
    run_experiment(args.data, args.out, subjects, args.download)


if __name__ == "__main__":
    main()
