"""
This script trains and evaluates a Random Forest classifier to distinguish between normal and abnormal non-invasive fetal ECG signals.

Functionality:
- Loads original ECG data from the NIFEADB dataset (using the NIFEADBMultiChannelDataset class).
- Optionally loads generated ECG signals from CSV files in the 'generated_signals/normal/' and 'generated_signals/abnormal/' directories.
- Supports training/testing on original data, generated data, or a combination (augmentation).
- Evaluates classifier performance and prints detailed metrics.

Required Files:
- Original dataset directory: 'data/non-invasive-fetal-ecg-arrhythmia-database-1.0.0'
- Generated signals (optional): CSV files in 'generated_signals/normal/' and 'generated_signals/abnormal/'
- Requires 'dataset_nifeadb.py' for the NIFEADBMultiChannelDataset class.

Arguments:
--use_generated: Use only generated signals from CSV files for training/testing (ignores original dataset).
--window_size: Window size for segmenting signals (default: 256).
--num_generated: Number of generated samples to add to the original dataset (for augmentation).
--train_original_test_generated: Train on original dataset, test on generated signals only.
--no_windowing: Use one sample per generated file, cut or zero-padded to the window size,
    instead of splitting it into windows. No data is normalized then, so the files must use the original units.
--split_by_recording: Evaluate on original data with 5-fold cross-validation in which all windows of a recording
    stay together. This is stricter than the default random split by window.
"""
import argparse
import glob

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from dataset_nifeadb import NIFEADBMultiChannelDataset
from ecg_common import NIFEADB_ABNORMAL_RECORDS, NIFEADB_DIR, NIFEADB_NORMAL_RECORDS, normalize_channels

CLASS_NAMES = ['Normal', 'Abnormal']  # labels 0 and 1


def create_classifier():
    return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)


def class_counts(y):
    return f'Normal: {np.sum(y == 0)}, Abnormal: {np.sum(y == 1)}'


def load_original(window_size, normalize):
    """Load the NIFEADB windows, flattened channel by channel, with their labels and record names."""
    X, y, groups = [], [], []
    for label, records in enumerate((NIFEADB_NORMAL_RECORDS, NIFEADB_ABNORMAL_RECORDS)):
        print(f'Loading {CLASS_NAMES[label].lower()} beats...')
        for record in records:
            dataset = NIFEADBMultiChannelDataset(NIFEADB_DIR, [record], window_size=window_size, normalize=normalize)
            for sample in dataset:
                X.append(sample['waveform'].numpy().flatten())
                y.append(label)
                groups.append(record)
    return np.array(X), np.array(y), np.array(groups)


def load_generated_signal(path):
    """Load a generated signal CSV as an array (n_channels, n_times), like the original data."""
    df = pd.read_csv(path)
    return df.drop(columns='Time_s', errors='ignore').to_numpy().T


def split_into_windows(signal, window_size):
    """Split a signal (n_channels, n_times) into windows, flattened channel by channel."""
    n_windows = signal.shape[1] // window_size
    return [signal[:, i * window_size:(i + 1) * window_size].flatten() for i in range(n_windows)]


def fit_to_window(signal, window_size):
    """Cut or zero-pad a signal (n_channels, n_times) to one window, flattened channel by channel."""
    window = signal[:, :window_size]
    return np.pad(window, ((0, 0), (0, window_size - window.shape[1])), mode='constant').flatten()


def load_generated(window_size, windowing):
    """
    Load the generated samples of both classes from the CSV files.

    With windowing, each file is normalized like an original recording.
    """
    print('Loading generated signals from CSV files...')
    X, y = [], []
    for label, name in enumerate(('normal', 'abnormal')):
        files = glob.glob(f'generated_signals/{name}/*.csv')
        print(f'Found {len(files)} {name} files.')
        for path in files:
            signal = load_generated_signal(path)
            print(f'Loaded {name} file: {path}, shape: {signal.shape}')
            if windowing:
                samples = split_into_windows(normalize_channels(signal), window_size)
            else:
                samples = [fit_to_window(signal, window_size)]
            X += samples
            y += [label] * len(samples)
    if not X:
        print('ERROR: No generated samples loaded. Check your CSV files and folder paths.')
        exit(1)
    X, y = np.array(X), np.array(y)
    print(f'Total generated samples: {len(X)} ({class_counts(y)})')
    return X, y


def add_generated(X, y, generated_X, generated_y, num_generated):
    """Add randomly chosen generated samples, half of them from each class."""
    print(f'Adding {num_generated} generated samples to the original dataset...')
    num_normal = num_generated // 2
    selected = []
    for label, count in enumerate((num_normal, num_generated - num_normal)):
        available = np.flatnonzero(generated_y == label)
        if len(available) < count:
            print(f'WARNING: Requested {count} {CLASS_NAMES[label].lower()} generated samples, '
                  f'but only {len(available)} available. Using all.')
            count = len(available)
        if count:
            selected.append(np.random.choice(available, count, replace=False))
    selected = np.concatenate(selected)
    X = np.concatenate([X, generated_X[selected]], axis=0)
    y = np.concatenate([y, generated_y[selected]], axis=0)
    print(f'Combined dataset: {len(X)} samples ({class_counts(y)})')
    return X, y


def print_report(y_true, y_pred):
    print('\nClassification Report:')
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print('Confusion Matrix:')
    print(confusion_matrix(y_true, y_pred))
    print(f'Accuracy: {accuracy_score(y_true, y_pred):.4f}')
    print(f'Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}')
    print(f'Recall: {recall_score(y_true, y_pred, zero_division=0):.4f}')
    print(f'F1-score: {f1_score(y_true, y_pred, zero_division=0):.4f}')


def evaluate_by_recording(X, y, groups):
    """5-fold cross-validation on original data that never splits a recording between training and test."""
    y_pred = np.empty_like(y)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (train, test) in enumerate(folds.split(X, y, groups), start=1):
        y_pred[test] = create_classifier().fit(X[train], y[train]).predict(X[test])
        print(f'Fold {i}: accuracy {accuracy_score(y[test], y_pred[test]):.4f} on {", ".join(np.unique(groups[test]))}')
    print('\n=== ORIGINAL DATA, SPLIT BY RECORDING ===')
    print(f'Always predicting the larger class: {max(np.mean(y == 0), np.mean(y == 1)):.4f}')
    print_report(y, y_pred)


def print_generated_analysis(clf, X_train, X_test, y_test, y_pred):
    """Show how the classifier treats generated data and how its values compare with the training data."""
    for title, labels in (('Prediction', y_pred), ('True', y_test)):
        print(f'{title} distribution on generated data:')
        for label, count in zip(*np.unique(labels, return_counts=True)):
            print(f'  {CLASS_NAMES[label]}: {count} ({count / len(labels) * 100:.1f}%)')

    proba = clf.predict_proba(X_test)
    print('Prediction probability statistics:')
    for label, name in enumerate(CLASS_NAMES):
        p = proba[:, label]
        print(f'  {name}: mean {np.mean(p):.4f}, min {np.min(p):.4f}, max {np.max(p):.4f}')

    print('\nFeature Statistics Comparison:')
    for name, X in (('Original', X_train), ('Generated', X_test)):
        print(f'{name} data - Mean: {np.mean(X):.6f}, Std: {np.std(X):.6f}, '
              f'Min: {np.min(X):.6f}, Max: {np.max(X):.6f}, Range: {np.ptp(X):.6f}')

    print('\nPrediction confidence analysis:')
    distance = np.abs(proba[:, 0] - 0.5)
    low, high = distance < 0.1, distance > 0.4
    print(f'  Low confidence predictions (40-60%): {np.sum(low)} ({np.mean(low) * 100:.1f}%)')
    print(f'  High confidence predictions (>90% or <10%): {np.sum(high)} ({np.mean(high) * 100:.1f}%)')
    if np.any(high):
        print(f'  High confidence accuracy: {accuracy_score(y_test[high], y_pred[high]):.4f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_generated', action='store_true', help='Use generated signals from CSV files instead of NIFEADB dataset')
    parser.add_argument('--window_size', type=int, default=256, help='Window size for NIFEADB dataset')
    parser.add_argument('--num_generated', type=int, default=0, help='Number of generated samples to add to the original dataset')
    parser.add_argument('--train_original_test_generated', action='store_true', help='Train on original dataset and test on generated signals')
    parser.add_argument('--no_windowing', action='store_true', help='Use one sample per generated file and unnormalized original data')
    parser.add_argument('--split_by_recording', action='store_true', help='Cross-validate on original data without splitting recordings')
    args = parser.parse_args()
    if args.split_by_recording and (args.use_generated or args.train_original_test_generated or args.num_generated > 0):
        parser.error('--split_by_recording works on original data only')
    windowing = not args.no_windowing

    X, y, groups = load_original(args.window_size, normalize=windowing)
    print(f'Original dataset: {len(X)} samples ({class_counts(y)})')
    if args.split_by_recording:
        evaluate_by_recording(X, y, groups)
        return
    if args.use_generated or args.train_original_test_generated or args.num_generated > 0:
        generated_X, generated_y = load_generated(args.window_size, windowing)

    if args.train_original_test_generated:
        title = 'TRAINING ON ORIGINAL, TESTING ON GENERATED'
        X_test, y_test = generated_X, generated_y
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    else:
        title = 'TRAINING AND TESTING ON ORIGINAL DATA'
        if args.use_generated:
            title = 'TRAINING AND TESTING ON GENERATED DATA ONLY'
            X, y = generated_X, generated_y
        elif args.num_generated > 0:
            title += f' (augmented with up to {args.num_generated} generated samples)'
            X, y = add_generated(X, y, generated_X, generated_y, args.num_generated)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = create_classifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print(f'\n=== {title} ===')
    print(f'Training set size: {len(X_train)} ({class_counts(y_train)})')
    print(f'Test set size: {len(X_test)} ({class_counts(y_test)})')
    if args.train_original_test_generated:
        print('\nValidation Performance (Original Data):')
        print_report(y_val, clf.predict(X_val))
        print('\nTest Performance (Generated Data):')
        print_generated_analysis(clf, X_train, X_test, y_test, y_pred)
    print_report(y_test, y_pred)


if __name__ == '__main__':
    main()
