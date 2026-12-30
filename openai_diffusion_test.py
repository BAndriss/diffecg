"""
ECG diffusion test and evaluation
================================

This script loads a trained OpenAI diffusion model for ECG generation,
produces multiple synthetic multi‑channel ECG windows, denormalizes them
to the original scale, selects the statistically closest sample to a real
segment, and performs a comprehensive comparison against real ECG data.
It generates plots and saves the best generated signal as CSV.

Quick start (PowerShell):
        python .\openai_diffusion_test.py

Synopsis:
        python openai_diffusion_test.py

Adjust the configuration variables near the top of the file if needed (paths, record names, window size, etc.).

Prerequisites:
- Trained model weights: result-OpenAI-no-filter/diffusion_ecg_model_best.pth
- Normalization arrays saved from training:
    - result-OpenAI-no-filter/data_min.npy
    - result-OpenAI-no-filter/data_max.npy
- Real ECG data in EDF format (used as reference):
    data/abdominal-and-direct-fetal-ecg-database-1.0.0/r01.edf, r04.edf, ...

Key configurable variables (edit in the script):
- record_names: List of EDF record basenames to load.
- FILTER: Apply the same band/notch filters as training (bool).
- window_size: Number of samples per channel used for evaluation windows.
- height/width: 2D reshape used by the model (must match training; default 32×32 for 1024 samples).
- num_generations: How many synthetic windows to sample; the best is selected by simple stat matching.
- Paths to model/normalization and data folders.

Outputs:
- result/comprehensive_ecg_comparison.png
- result/ecg_overlay.png (one generated window over a real one, for each channel)
- result-OpenAI-no-filter/best_generated_ecg_signal.csv (best sample, channels as columns)

Notes:
- Device: Uses CPU unless you move the model to CUDA manually (the script loads on CPU by default).
- Normalization: Generated outputs are in [-1, 1] and are denormalized using data_min.npy/data_max.npy.
- Data: The first available EDF file sets channel count and names; all plots/statistics use these.
- Training parity: Ensure height/width, attention settings, and network widths match your training config.
I used ChatGPT to assist writing the docstring.
"""
import os

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from scipy.fft import fft, fftfreq
from scipy.signal import correlate
from sklearn.metrics import pairwise_distances

from ecg_common import AADFED_DIR, AADFED_RECORDS, filter_raw_edf
from histogram_similarity import histogram_similarity
from openai_diffusion.improved_diffusion.gaussian_diffusion import GaussianDiffusion, ModelMeanType, ModelVarType, LossType, get_named_beta_schedule
from openai_diffusion.improved_diffusion.script_util import create_model

FILTER = False

# Create result directory if it doesn't exist
os.makedirs("result", exist_ok=True)

# Load EDF files from all records
record_names = AADFED_RECORDS
all_real_data = {}
channels_names = None

# Load data from all records
for record_name in record_names:
    edf_path = f'{AADFED_DIR}/{record_name}.edf'
    if os.path.exists(edf_path):
        raw = mne.io.read_raw_edf(edf_path, preload=True)
        if channels_names is None:
            channels = len(raw.ch_names)
            channels_names = raw.ch_names
        all_real_data[record_name] = raw
        print(f"Loaded {record_name}")

print(f"Loaded {len(all_real_data)} records")
window_size = 512

# Define reshaping parameters (must match training)
height = 32
width = 1024 // height  # 1024 // 32 = 32 (after padding)
print(f"Using {height}x{width} image dimensions")

# Instantiate model and diffusion (match training configuration)
model = create_model(
    image_size=height,  # Use the same height as in training
    num_channels=256,  # Match training
    num_res_blocks=3,  # Match training
    learn_sigma=False,
    class_cond=False,
    use_checkpoint=False,
    attention_resolutions="32,16,8",  # Match training
    num_heads=8,  # Match training
    num_heads_upsample=-1,
    use_scale_shift_norm=True,
    dropout=0.1,  # Match training script
    in_channels=channels,  # number of channels
)
model.load_state_dict(torch.load("result-OpenAI-no-filter/diffusion_ecg_model_best.pth", map_location="cpu", weights_only=True))
model.eval()

# betas = [0.0001] * 1000
betas = get_named_beta_schedule("cosine", 1000)  # Match training 

diffusion = GaussianDiffusion(
    betas=betas,
    model_mean_type=ModelMeanType.EPSILON,
    model_var_type=ModelVarType.FIXED_SMALL,
    loss_type=LossType.MSE,
)

# Generate multiple signals for better evaluation
num_generations = 5
all_generated = []

# Data denormalization setup
data_min = np.load('result-OpenAI-no-filter/data_min.npy')  # shape: (1, 5, 1)
data_max = np.load('result-OpenAI-no-filter/data_max.npy')  # shape: (1, 5, 1)
data_min_reshaped = data_min.squeeze()[:, None]  # shape: (5, 1)
data_max_reshaped = data_max.squeeze()[:, None]  # shape: (5, 1)

print(f"Generating {num_generations} ECG signals...")
with torch.no_grad():
    for i in range(num_generations):
        # Use the same 2D shape as in training: (batch, channels, height, width)
        shape = (1, channels, height, width)
        generated = diffusion.p_sample_loop(model, shape)
        generated_np = generated.squeeze(0).cpu().numpy()  # shape: (channels, height, width)
        # Reshape back to 1D: (channels, height*width) = (channels, 1024)
        generated_np = generated_np.reshape(channels, -1)  # shape: (channels, 1024) 
        # Remove padding to get original 256 samples
        generated_np = generated_np[:, :window_size]  # shape: (channels, 256) 
        
        # Denormalize
        generated_np = ((generated_np + 1) / 2) * (data_max_reshaped - data_min_reshaped) + data_min_reshaped
        all_generated.append(generated_np)
        print(f"Generated signal {i+1}/{num_generations}")

# Use the best generation (closest to real signal statistics)
raw.load_data()  # Ensure data is loaded
real_stats = np.array([np.mean(raw.get_data()[0, :window_size]), np.std(raw.get_data()[0, :window_size])])
best_idx = 0
best_score = float('inf')

for i, gen_signal in enumerate(all_generated):
    gen_stats = np.array([np.mean(gen_signal[0]), np.std(gen_signal[0])])
    score = np.linalg.norm(real_stats - gen_stats)
    if score < best_score:
        best_score = score
        best_idx = i

# generated_np = np.concatenate(all_generated, axis=1)
# window_size = generated_np.shape[1]  # Update window_size for downstream use
generated_np = all_generated[best_idx]
print(f"Using generation {best_idx+1} (best statistical match)")

# Convert to DataFrame for statistics
if len(generated_np.shape) == 1:
    generated_np = generated_np[None, :]
gen_df = pd.DataFrame(generated_np.T, columns=channels_names)
gen_stats = gen_df.describe().T
print("\nStatistical values for generated signal:")
print(gen_stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']])

def comprehensive_signal_comparison(real_signal, generated_signal, window_size=256, fs=1000):
    """
    Comprehensive comparison between real and generated ECG signals
    """
    results = {}
    
    # 1. Histogram similarity
    intersection, correlation = histogram_similarity(real_signal, generated_signal, bins=50, plot=False)
    results['histogram_intersection'] = intersection
    results['histogram_correlation'] = correlation
    
    # 2. Statistical similarity
    results['mean_diff'] = abs(np.mean(real_signal) - np.mean(generated_signal))
    results['std_diff'] = abs(np.std(real_signal) - np.std(generated_signal))
    results['skew_diff'] = abs(stats.skew(real_signal) - stats.skew(generated_signal))
    results['kurtosis_diff'] = abs(stats.kurtosis(real_signal) - stats.kurtosis(generated_signal))
    
    # 3. Cross-correlation
    cross_corr = correlate(real_signal, generated_signal, mode='valid')
    results['max_cross_correlation'] = np.max(np.abs(cross_corr)) / (np.linalg.norm(real_signal) * np.linalg.norm(generated_signal))
    
    # 4. Frequency domain comparison
    real_fft = fft(real_signal)
    gen_fft = fft(generated_signal)
    freqs = fftfreq(window_size, 1/fs)
    
    # Compare power spectral density
    real_psd = np.abs(real_fft)**2
    gen_psd = np.abs(gen_fft)**2
    results['psd_correlation'] = np.corrcoef(real_psd[:window_size//2], gen_psd[:window_size//2])[0,1]
    
    # 5. Dynamic Time Warping distance
    try:
        from dtaidistance import dtw
        dtw_distance = dtw.distance(real_signal, generated_signal)
        results['dtw_distance'] = dtw_distance
    except ImportError:
        results['dtw_distance'] = "DTW library not available"
    
    return results

# Apply same preprocessing as training
raw_copy = raw.copy()
if FILTER:
    filter_raw_edf(raw_copy)
real_window = raw_copy.get_data()[:, :window_size]  # all channels, first window_size samples
generated_signal = generated_np  # all channels of generated (denormalized)

# Comprehensive evaluation (using original window size for detailed metrics)
print("\n=== Comprehensive Signal Comparison (All Channels) ===")
for ch in range(real_window.shape[0]):
    print(f"\nChannel {channels_names[ch]}:")
    comparison_results = comprehensive_signal_comparison(real_window[ch], generated_signal[ch])
    for metric, value in comparison_results.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

# Plot one generated window over a real one (all channels)
time_axis = np.arange(window_size) / 1000  # Convert to seconds
plt.figure(figsize=(15, 2.5 * channels))
for ch in range(channels):
    plt.subplot(channels, 1, ch+1)
    plt.plot(time_axis, real_window[ch], label=f'Real ECG - {channels_names[ch]}', alpha=0.8, linewidth=1.5)
    plt.plot(time_axis, generated_signal[ch], label=f'Generated ECG - {channels_names[ch]}', alpha=0.8, linewidth=1.5)
    plt.title(f'Real vs Generated ECG Signal - Channel {channels_names[ch]}')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("result/ecg_overlay.png", dpi=300, bbox_inches='tight')
plt.show()

# Plot detailed comparison (using shorter segments for detailed analysis, all channels)
fig, axes = plt.subplots(real_window.shape[0], 4, figsize=(20, 4 * real_window.shape[0]))
for ch in range(real_window.shape[0]):
    # Time domain comparison
    axes[ch,0].plot(real_window[ch, :100], label='Real ECG', alpha=0.7)
    axes[ch,0].plot(generated_signal[ch, :100], label='Generated ECG', alpha=0.7)
    axes[ch,0].set_title(f'Time Domain (first 100 samples) - {channels_names[ch]}')
    axes[ch,0].legend()
    axes[ch,0].set_xlabel('Sample')
    axes[ch,0].set_ylabel('Amplitude')

    # Histogram comparison
    axes[ch,1].hist(real_window[ch], bins=30, alpha=0.7, label='Real ECG', density=True)
    axes[ch,1].hist(generated_signal[ch], bins=30, alpha=0.7, label='Generated ECG', density=True)
    axes[ch,1].set_title(f'Amplitude Distribution - {channels_names[ch]}')
    axes[ch,1].legend()
    axes[ch,1].set_xlabel('Amplitude')
    axes[ch,1].set_ylabel('Density')

    # Frequency domain comparison
    real_fft = fft(real_window[ch])
    gen_fft = fft(generated_signal[ch])
    freqs = fftfreq(window_size, 1/1000)
    axes[ch,2].plot(freqs[:window_size//2], np.abs(real_fft)[:window_size//2], label='Real ECG')
    axes[ch,2].plot(freqs[:window_size//2], np.abs(gen_fft)[:window_size//2], label='Generated ECG')
    axes[ch,2].set_title(f'Frequency Domain - {channels_names[ch]}')
    axes[ch,2].legend()
    axes[ch,2].set_xlabel('Frequency (Hz)')
    axes[ch,2].set_ylabel('Magnitude')
    axes[ch,2].set_xlim(0, 50)

    # Cross-correlation
    cross_corr = correlate(real_window[ch], generated_signal[ch], mode='full')
    lags = np.arange(-len(generated_signal[ch])+1, len(real_window[ch]))
    axes[ch,3].plot(lags, cross_corr)
    axes[ch,3].set_title(f'Cross-correlation - {channels_names[ch]}')
    axes[ch,3].set_xlabel('Lag')
    axes[ch,3].set_ylabel('Correlation')
plt.tight_layout()
plt.savefig("result/comprehensive_ecg_comparison.png", dpi=300, bbox_inches='tight')
plt.show()

# Export the best generated signal to CSV
best_generated_df = pd.DataFrame(generated_np.T, columns=channels_names)
best_generated_df.to_csv("result-OpenAI-no-filter/best_generated_ecg_signal.csv", index=False)
print("Best generated ECG signal exported to result-OpenAI-no-filter/best_generated_ecg_signal.csv")

# --- Additional similarity measures ---
def maximum_mean_discrepancy(X, Y, kernel='rbf', gamma=1.0):
    """
    Compute Maximum Mean Discrepancy (MMD) between two signals
    """
    X = X.reshape(-1, 1)
    Y = Y.reshape(-1, 1)
    XX = pairwise_distances(X, X, metric='euclidean')
    YY = pairwise_distances(Y, Y, metric='euclidean')
    XY = pairwise_distances(X, Y, metric='euclidean')
    K_XX = np.exp(-gamma * XX ** 2)
    K_YY = np.exp(-gamma * YY ** 2)
    K_XY = np.exp(-gamma * XY ** 2)
    mmd = K_XX.mean() + K_YY.mean() - 2 * K_XY.mean()
    return mmd

def percent_root_mean_square_difference(X, Y):
    """
    Percent Root Mean Square Difference (PRD)
    """
    prd = 100 * np.sqrt(np.sum((X - Y) ** 2) / np.sum(X ** 2))
    return prd

def relative_entropy(X, Y, bins=50):
    """
    Relative Entropy (Kullback-Leibler divergence)
    """
    p_hist, bin_edges = np.histogram(X, bins=bins, density=True)
    q_hist, _ = np.histogram(Y, bins=bin_edges, density=True)
    # Add small value to avoid log(0)
    p_hist += 1e-8
    q_hist += 1e-8
    re = stats.entropy(p_hist, q_hist)
    return re

def frechet_distance(X, Y):
    """
    Discrete Frechet Distance between the first channels (based on leash length analogy)
    Computed row by row, because a recursive version fails on windows of 512 samples.
    """
    distances = np.abs(X[0][:, None] - Y[0][None, :])
    previous = np.maximum.accumulate(distances[0])
    for row in distances[1:]:
        current = np.empty_like(row)
        current[0] = max(previous[0], row[0])
        for j in range(1, len(row)):
            current[j] = max(min(previous[j], previous[j - 1], current[j - 1]), row[j])
        previous = current
    return previous[-1]


def sliced_wasserstein_distance(X, Y, num_projections=100):
    """
    Sliced Wasserstein Distance (SWD)
    """
    X = X.reshape(-1, 1)
    Y = Y.reshape(-1, 1)
    swd = 0.0
    for _ in range(num_projections):
        direction = np.random.randn(X.shape[1])
        direction /= np.linalg.norm(direction)
        proj_X = X @ direction
        proj_Y = Y @ direction
        proj_X.sort(axis=0)
        proj_Y.sort(axis=0)
        swd += np.mean(np.abs(proj_X - proj_Y))
    swd /= num_projections
    return swd

# Calculate metrics for first channel
real_sig = real_window
gen_sig = generated_signal

mmd_val = maximum_mean_discrepancy(real_sig, gen_sig)
swd_val = sliced_wasserstein_distance(real_sig, gen_sig)
prd_val = percent_root_mean_square_difference(real_sig, gen_sig)
re_val = relative_entropy(real_sig, gen_sig)
fd_val = frechet_distance(real_sig, gen_sig)

print(f"\nAdditional Similarity Measures:")
print(f"Maximum Mean Discrepancy (MMD): {mmd_val}")
print(f"Sliced Wasserstein Distance (SWD): {swd_val}")
print(f"Percent Root Mean Square Difference (PRD): {prd_val}")
print(f"Relative Entropy (RE): {re_val}")
print(f"Frechet Distance (FD): {fd_val}")
# --- End additional measures ---