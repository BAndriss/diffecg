"""
ECG diffusion training
======================

Train a diffusion model (OpenAI improved-diffusion style) on ECG data
from AADFED (EDF), MIT‑BIH (WFDB), or NIFEADB (WFDB) and save the best,
final, and periodic checkpoint weights, plus per‑dataset normalization
arrays used later for generation and evaluation.

Quick start (PowerShell):
- AADFED (EDF files r01,r04,r07,r08,r10):
        python .\openai_diffusion_train.py --dataset aadfed

- MIT‑BIH (two channels MLII,V5; predefined record sets):
        python .\openai_diffusion_train.py --dataset mitbih_normal --apply_filter

- NIFEADB (use 5 abdominal channels only, exclude ECG lead):
        python .\openai_diffusion_train.py --dataset nifeadb_abnormal --window_size 256 --step_size 128

Synopsis:
        python openai_diffusion_train.py [--dataset NAME] [--window_size INT]
                                                                         [--step_size INT] [--apply_filter]

Arguments:
- --dataset {aadfed, mitbih_all, mitbih_normal, mitbih_arrhythmia,
                         nifeadb_normal, nifeadb_abnormal}
        Dataset to train on. Default: aadfed.
        • aadfed: reads EDF files r01,r04,r07,r08,r10 from
            data/abdominal-and-direct-fetal-ecg-database-1.0.0/
        • mitbih_all/normal/arrhythmia: reads WFDB records from
            data/mit-bih-arrhythmia-database-1.0.0/ (predefined record lists)
        • nifeadb_normal/abnormal: reads WFDB records from
            data/non-invasive-fetal-ecg-arrhythmia-database-1.0.0/ (uses only
            abdominal channels 1–5; ECG channel 0 is excluded)

- --window_size INT
        Sliding window length per channel before padding. Default: 256.
        Note: 256 is recommended because the script pads to 1024 samples and
        reshapes to 32×32 for the 2D UNet. If you change this, ensure it’s a
        multiple of 32 so window_size // 32 is an integer.

- --step_size INT
        Hop size between consecutive windows. Default: 128.

- --apply_filter
        If set, apply basic preprocessing filters (high‑pass, low‑pass,
        notch) matched to each dataset’s sampling assumptions.

Data expectations (folders/files):
- AADFED EDFs at: data/abdominal-and-direct-fetal-ecg-database-1.0.0/rXX.edf
- MIT‑BIH WFDB records at: data/mit-bih-arrhythmia-database-1.0.0/
- NIFEADB WFDB records at: data/non-invasive-fetal-ecg-arrhythmia-database-1.0.0/

Behavior and notes:
- Windows with large outliers are skipped. For window_size=256, windows
    are symmetrically padded to 1024 and reshaped to 32×32 images for a
    2D UNet.
- Per‑channel min/max normalization to [-1,1] is computed across the
    training set and saved as data_min_<dataset>.npy and
    data_max_<dataset>.npy for later denormalization during generation.
- Model capacity is adjusted by dataset (see ecg_common.py):
        aadfed → num_channels=384, res_blocks=4, heads=8
        mitbih_* → num_channels=256, res_blocks=3, heads=4
        nifeadb_* → num_channels=320, res_blocks=3, heads=1
- Training uses AdamW, cosine LR schedule, early stopping (patience=3),
    gradient clipping, and diffusion steps/noise schedule matching the
    OpenAI improved‑diffusion setup (cosine, 1000 steps).
- Device: The script loads everything on the default device (CPU). To
    use CUDA, adapt the code to move model and batches to GPU.

Outputs (in working directory):
- diffusion_ecg_model_best_<dataset>.pth    (best by avg epoch loss)
- diffusion_ecg_model_epoch_<N>_<dataset>.pth  (every 10 epochs)
- diffusion_ecg_model_final_<dataset>.pth
- data_min_<dataset>.npy, data_max_<dataset>.npy

I used ChatGPT to assist writing the docstring.
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ecg_common import DATASETS, create_ecg_model, load_training_windows

# Command line arguments
parser = argparse.ArgumentParser(description='Train diffusion model on ECG data')
parser.add_argument('--dataset', type=str, default='aadfed', 
                    choices=list(DATASETS),
                    help='Dataset to use for training')
parser.add_argument('--window_size', type=int, default=256, help='Window size for data extraction')
parser.add_argument('--step_size', type=int, default=128, help='Step size for window sliding')
parser.add_argument('--apply_filter', action='store_true', help='Apply preprocessing filters')
args = parser.parse_args()

NUM_EPOCH = 50  # Increased for better training
EARLY_STOP_PATIENCE = 3  # Stop if no improvement for 3 epochs

# 1. Load data based on dataset choice
print(f"Loading dataset: {args.dataset}")
print(f"Window size: {args.window_size}, Step size: {args.step_size}")
print(f"Apply filter: {args.apply_filter}")

windows = load_training_windows(args.dataset, window_size=args.window_size,
                                step_size=args.step_size, apply_filter=args.apply_filter)

print(f"Data shape: {windows.shape}")
if windows.size > 0:
    print(f"Data range before normalization: [{windows.min():.3f}, {windows.max():.3f}]")
else:
    raise ValueError("No data loaded. Check your dataset and file paths.")

# Normalize the data to [-1, 1] range per channel
data_min = windows.min(axis=(0, 2), keepdims=True)  # shape: (1, n_channels, 1)
data_max = windows.max(axis=(0, 2), keepdims=True)  # shape: (1, n_channels, 1)

# Save normalization parameters with dataset-specific names
np.save(f'data_min_{args.dataset}.npy', data_min)
np.save(f'data_max_{args.dataset}.npy', data_max)

# Normalize data to [-1, 1] per channel
windows = 2 * ((windows - data_min) / (data_max - data_min)) - 1
print(f"Data range after normalization: [{windows.min():.3f}, {windows.max():.3f}]")
print(f"Saved normalization parameters: data_min_{args.dataset}.npy, data_max_{args.dataset}.npy")

X = torch.from_numpy(windows).float()  # (N, C, L)
dataset = TensorDataset(X)
loader = DataLoader(dataset, batch_size=16, shuffle=True)  # Smaller batch size, enable shuffling

print(f"Dataset created with {len(X)} samples")
print(f"Sample shape: {X.shape}")

# 2. Define your model (must match input shape, e.g., UNet1D/2D)
# For 2D UNet, we need to reshape our 1D time series to 2D
# Model supports image sizes: 32, 64, 256
window_size = X.shape[2]  # 1024 (after padding)
n_channels = X.shape[1]  # Number of channels (varies by dataset)

# Use 32x32 format since model supports 32
height = 32
width = window_size // height  # 1024 // 32 = 32
print(f"Reshaping {window_size} samples to {height}x{width} image")

print(f"Input channels: {n_channels} ({args.dataset})")

# Model size, attention and diffusion settings come from ecg_common.py
model, diffusion = create_ecg_model(args.dataset, in_channels=n_channels)

# Use learning rate scheduling
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCH)

# 4. Training loop with early stopping
best_loss = float('inf')
patience_counter = 0

for epoch in range(NUM_EPOCH):
    epoch_loss = 0.0
    num_batches = 0
    for xb, in loader:
        # For 2D UNet, we need to reshape 1D time series to 2D
        # Convert (batch, channels, length) to (batch, channels, height, width)
        batch_size, n_channels, length = xb.shape
        
        # Reshape to proper 2D format: (batch, channels, height, width)
        xb = xb.reshape(batch_size, n_channels, height, width)
        
        t = torch.randint(0, diffusion.num_timesteps, (xb.size(0),), device=xb.device)
        loss_dict = diffusion.training_losses(model, xb, t)
        loss = loss_dict["loss"].mean()
        
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        epoch_loss += loss.item()
        num_batches += 1
    
    avg_loss = epoch_loss / num_batches
    print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.6f}, Loss: {loss.item():.6f}, LR: {scheduler.get_last_lr()[0]:.6f}")
    
    # Early stopping check
    if avg_loss < best_loss:
        best_loss = avg_loss
        patience_counter = 0
        # Save best model with dataset-specific name
        torch.save(model.state_dict(), f"diffusion_ecg_model_best_{args.dataset}.pth")
    else:
        patience_counter += 1
        
    if patience_counter >= EARLY_STOP_PATIENCE:
        print(f"Early stopping at epoch {epoch+1} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
        break
    
    # Update learning rate
    scheduler.step()
    
    # Save checkpoint every few epochs with dataset-specific name
    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), f"diffusion_ecg_model_epoch_{epoch+1}_{args.dataset}.pth")

# 5. Save final model with dataset-specific name
torch.save(model.state_dict(), f"diffusion_ecg_model_final_{args.dataset}.pth")
print(f"Training completed. Best loss: {best_loss:.6f}")
print(f"Models saved:")
print(f"  - Best model: diffusion_ecg_model_best_{args.dataset}.pth")
print(f"  - Final model: diffusion_ecg_model_final_{args.dataset}.pth")
print(f"  - Normalization: data_min_{args.dataset}.npy, data_max_{args.dataset}.npy")
