"""
This script compares generated NIFEADB signals with real recordings. It produces the results for generated signals in the README.

Functionality:
- Similarity: compares windows of generated signals with random real windows of the same class, and real recordings
  with each other as a reference.
- Rhythm: counts the signals that have a regular pattern, as a heartbeat does.
- Classifier: trains the Random Forest of 'nifeadb_classifier.py' on real windows and tests it on the generated signals,
  with a 95% range from resampling whole signals.
- Optionally plots one generated signal below a real recording.

Required Files:
- Original dataset directory: 'data/non-invasive-fetal-ecg-arrhythmia-database-1.0.0'
- Generated signals of one model: CSV files in '<generated_dir>/normal/' and '<generated_dir>/abnormal/', with one column
  for each of the 5 abdominal channels, one row per sample at 1000 Hz, at least 5120 rows and an optional 'Time_s' column.

Arguments:
--generated_dir: Folder with the subfolders 'normal' and 'abnormal' (default: generated_signals).
--plot: Path of an image file for the plot (default: no plot).
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt
from scipy.stats import entropy
from sklearn.model_selection import train_test_split

from ecg_common import NIFEADB_ABNORMAL_RECORDS, NIFEADB_DIR, NIFEADB_NORMAL_RECORDS, normalize_channels
from nifeadb_classifier import create_classifier, load_generated_signal, load_original, split_into_windows

FS = 1000  # Hz
N_CHANNELS = 5
WINDOW_SIZE = 256
WINDOWS_PER_SIGNAL = 40  # used for the similarity metrics
RHYTHM_SAMPLES = 5120  # about five seconds
RHYTHM_SEGMENTS = 4  # segments taken from each real recording
SEED = 0
CLASS_FOLDERS = ('normal', 'abnormal')  # labels 0 and 1


def load_generated_signals(generated_dir):
    """Load and normalize the generated signals as a list of (label, signal), signals having the shape (5, n_times)."""
    signals = []
    for label, name in enumerate(CLASS_FOLDERS):
        files = sorted(glob.glob(os.path.join(generated_dir, name, '*.csv')))
        if not files:
            raise SystemExit(f'No CSV files found in {os.path.join(generated_dir, name)}')
        for path in files:
            signal = load_generated_signal(path)
            if signal.shape[0] != N_CHANNELS or signal.shape[1] < RHYTHM_SAMPLES:
                raise SystemExit(f'{path}: expected {N_CHANNELS} channels and at least {RHYTHM_SAMPLES} samples, '
                                 f'got the shape {signal.shape}')
            signals.append((label, normalize_channels(signal)))
    return signals


def load_real_recording(record):
    """Load the abdominal channels of a NIFEADB recording, normalized like the training data."""
    return normalize_channels(wfdb.rdrecord(os.path.join(NIFEADB_DIR, record)).p_signal.T[1:6].copy())


def compare_windows(real, generated):
    """Compare two windows of one channel. The amplitudes must be in [-1, 1]."""
    p, q = (np.histogram(x, bins=50, range=(-1, 1))[0] / len(x) for x in (real, generated))
    real_psd, generated_psd = (np.abs(np.fft.fft(x))[:len(x) // 2] ** 2 for x in (real, generated))
    return {
        'Relative entropy': entropy(p + 1e-8, q + 1e-8),
        'Histogram intersection': np.minimum(p, q).sum(),
        'PSD correlation': np.corrcoef(real_psd, generated_psd)[0, 1],
        'Correlation': abs(real @ generated) / (np.linalg.norm(real) * np.linalg.norm(generated)),
        'PRD (%)': 100 * np.linalg.norm(real - generated) / np.linalg.norm(real),
    }


def similarity(windows, candidates, rng):
    """Average metrics of windows (n, 5, 256), each compared with a random real window from the candidates."""
    results = []
    for window in windows:
        real = candidates[rng.integers(len(candidates))]
        for channel in range(N_CHANNELS):
            # Skip constant channels, for which the correlations are not defined
            if np.std(real[channel]) > 1e-6 and np.std(window[channel]) > 1e-9:
                results.append(list(compare_windows(real[channel], window[channel]).values()))
    return np.mean(results, axis=0)


def evaluate_similarity(signals, X, y, groups):
    rng = np.random.default_rng(SEED)
    X = X.reshape(-1, N_CHANNELS, WINDOW_SIZE)
    generated = []
    for label, signal in signals:
        windows = np.reshape(split_into_windows(signal, WINDOW_SIZE), (-1, N_CHANNELS, WINDOW_SIZE))
        generated.append(similarity(windows[:WINDOWS_PER_SIGNAL], X[y == label], rng))
    rng = np.random.default_rng(SEED)  # restarted, so that the reference does not depend on the generated signals
    reference = []
    for record in np.unique(groups):
        own = np.flatnonzero(groups == record)
        windows = X[rng.choice(own, WINDOWS_PER_SIGNAL, replace=False)]
        reference.append(similarity(windows, X[(y == y[own[0]]) & (groups != record)], rng))

    print('\n=== SIMILARITY TO REAL WINDOWS ===')
    print(f'{"Metric":<24}{"Generated":>12}{"Real vs. real":>16}')
    names = compare_windows(X[0, 0], X[0, 0])
    for name, value, real in zip(names, np.mean(generated, axis=0), np.mean(reference, axis=0)):
        print(f'{name:<24}{value:>12.2f}{real:>16.2f}')


def has_rhythm(signal):
    """
    Check if the energy between 8 and 35 Hz repeats regularly in at least one channel.

    The autocorrelation of the smoothed energy has to exceed 0.5 for a period between 0.3 and 1 second.
    """
    band = butter(3, (8, 35), 'bandpass', fs=FS, output='sos')
    n_times = signal.shape[1]
    for channel in signal:
        if np.std(channel) <= 1e-6:
            continue
        energy = np.convolve(sosfiltfilt(band, channel) ** 2, np.ones(60) / 60, mode='same')
        energy -= energy.mean()
        autocorrelation = np.fft.irfft(np.abs(np.fft.rfft(energy, 2 * n_times)) ** 2)[:n_times]
        autocorrelation /= np.arange(n_times, 0, -1)  # number of overlapping samples
        if autocorrelation[300:1000].max() > 0.5 * autocorrelation[0]:
            return True
    return False


def evaluate_rhythm(signals):
    rng = np.random.default_rng(SEED)
    real = []
    for record in NIFEADB_NORMAL_RECORDS + NIFEADB_ABNORMAL_RECORDS:
        recording = load_real_recording(record)
        for start in rng.integers(0, recording.shape[1] - RHYTHM_SAMPLES, RHYTHM_SEGMENTS):
            real.append(has_rhythm(recording[:, start:start + RHYTHM_SAMPLES]))
    generated = [has_rhythm(signal[:, :RHYTHM_SAMPLES]) for _, signal in signals]
    noise = [has_rhythm(np.clip(rng.normal(size=(N_CHANNELS, RHYTHM_SAMPLES)), -1, 1)) for _ in range(40)]

    print('\n=== SIGNALS WITH A REGULAR RHYTHM ===')
    for name, results in (('Real', real), ('Generated', generated), ('Random noise', noise)):
        print(f'{name}: {np.sum(results)} of {len(results)} ({np.mean(results) * 100:.0f}%)')


def evaluate_classifier(signals, X, y):
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = create_classifier().fit(X_train, y_train)
    scores = ([], [])  # share of correctly classified windows of each signal, by class
    for label, signal in signals:
        scores[label].append(np.mean(clf.predict(split_into_windows(signal, WINDOW_SIZE)) == label))

    # Resample whole signals, because the windows of a signal are not independent
    rng = np.random.default_rng(SEED)
    resampled = [np.mean([rng.choice(s, len(s)).mean() for s in scores]) for _ in range(5000)]
    low, high = np.percentile(resampled, [2.5, 97.5])

    print('\n=== CLASSIFIER TRAINED ON REAL, TESTED ON GENERATED SIGNALS ===')
    for name, s in zip(CLASS_FOLDERS, scores):
        print(f'{name}: {np.mean(s) * 100:.1f}% of the windows correct, {min(s) * 100:.0f}% to {max(s) * 100:.0f}% per signal')
    print(f'Accuracy, both classes weighted equally: {np.mean([np.mean(s) for s in scores]) * 100:.1f}% '
          f'(95% range {low * 100:.1f}% to {high * 100:.1f}%)')


def plot_comparison(signals, path, n_times=3000, channel=1):
    """Plot the first generated signal below the first real recording of the same class."""
    label, generated = signals[0]
    record = (NIFEADB_NORMAL_RECORDS, NIFEADB_ABNORMAL_RECORDS)[label][0]
    time_axis = np.arange(n_times) / FS
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True)
    for ax, signal, title, color in (
            (axes[0], load_real_recording(record), f'Real recording {record}', 'C0'),
            (axes[1], generated, f'Generated signal, {CLASS_FOLDERS[label]} class', 'C1')):
        ax.plot(time_axis, signal[channel, :n_times], linewidth=1, color=color)
        ax.set_title(f'{title}, abdominal channel {channel + 1}')
        ax.set_ylabel('Normalised\namplitude')
        ax.set_ylim(-1.1, 1.1)
        ax.grid(alpha=0.3)
    axes[1].set_xlabel('Time (seconds)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f'\nPlot saved to {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generated_dir', default='generated_signals', help="Folder with the subfolders 'normal' and 'abnormal'")
    parser.add_argument('--plot', help='Path of an image file for a plot of one generated and one real signal')
    args = parser.parse_args()

    signals = load_generated_signals(args.generated_dir)
    X, y, groups = load_original(WINDOW_SIZE, normalize=True)
    print(f'\nGenerated signals: {len(signals)}')
    evaluate_similarity(signals, X, y, groups)
    evaluate_rhythm(signals)
    evaluate_classifier(signals, X, y)
    if args.plot:
        plot_comparison(signals, args.plot)


if __name__ == '__main__':
    main()
