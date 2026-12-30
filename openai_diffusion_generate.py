"""
ECG diffusion generation
========================

Generate synthetic multi‑channel ECG signals using a trained OpenAI
diffusion model and save each sample as a CSV file plus a metadata file.

Quick start (PowerShell):
    python .\openai_diffusion_generate.py --dataset mitbih_normal \
      --model_path .\checkpoints\mitbih_normal.pth

Synopsis:
    python openai_diffusion_generate.py --model_path PATH [options]

Arguments:
  --dataset {aadfed, mitbih_all, mitbih_normal, mitbih_arrhythmia,
             nifeadb_normal, nifeadb_abnormal}
      Dataset the model was trained on. Determines channel count,
      channel names, default sampling rate, and model config.
      Default: mitbih_normal.

  --model_path PATH
      Required. Path to a .pth state_dict with trained weights.

  --num_signals INT
      Number of signals to generate. Default: 20.

  --length_samples INT
      Target length in samples. If provided, this takes precedence over
      --time_duration. The model generates in 1024‑sample windows
      (32×32). The output is built by concatenating windows and then
      truncated to the requested length. Default: None.

  --time_duration INT
      Duration in seconds used only when --length_samples is not given.
      Actual length will be ceil(duration*sampling_rate/1024)*1024.
      Default: 20.

  --output_dir PATH
      Directory to write CSV files and metadata_*.txt. Created if
      missing. Default: generated_signals.

  --sampling_rate INT
      Override sampling rate (Hz). If omitted, the per‑dataset default
      is used: aadfed/nifeadb = 1000, mitbih = 360. This controls the
      Time_s column and duration calculations only; it does not change
      model behavior. Default: None.

Behavior and notes:
- Normalization: If files data_min_<dataset>.npy and
  data_max_<dataset>.npy exist in the working directory, outputs are
  denormalized back to the original scale; otherwise values remain in
  [-1, 1].
- Channels by dataset:
    aadfed: 5 (Channel_1..Channel_5)
    mitbih_*: 2 (MLII, V5)
    nifeadb_*: 5 (Abdomen_1..Abdomen_5)
- Output: One CSV per generated signal with columns
    [Time_s, <channel_1>, ..., <channel_N>]
  and a metadata_<dataset>.txt describing the run.
- Device: Uses CUDA automatically if available; otherwise CPU.

Examples (PowerShell):
- Minimal:
    python .\openai_diffusion_generate.py \
      --dataset mitbih_normal \
      --model_path .\checkpoints\mitbih_normal.pth

- 50 signals, 30 s each (dataset default sampling rate):
    python .\openai_diffusion_generate.py \
      --dataset mitbih_normal \
      --model_path .\checkpoints\mitbih_normal.pth \
      --num_signals 50 \
      --time_duration 30

- Exact length in samples (e.g., 5000 samples):
    python .\openai_diffusion_generate.py \
      --dataset nifeadb_normal \
      --model_path .\checkpoints\nifeadb_normal.pth \
      --length_samples 5000

- Custom sampling rate and output folder:
    python .\openai_diffusion_generate.py \
      --dataset aadfed \
      --model_path .\checkpoints\aadfed.pth \
      --sampling_rate 500 \
      --output_dir .\runs\aadfed_gen

I used ChatGPT to assist writing the docstring.
"""

import numpy as np
import os
import torch
import argparse
import pandas as pd

from ecg_common import DATASETS, create_ecg_model

# Command line arguments
parser = argparse.ArgumentParser(description='Generate synthetic ECG signals using trained diffusion models')
parser.add_argument('--dataset', type=str, default='mitbih_normal', 
                    choices=list(DATASETS),
                    help='Dataset type that the model was trained on')
parser.add_argument('--model_path', type=str, required=True,
                    help='Path to the trained model (.pth file)')
parser.add_argument('--num_signals', type=int, default=20, 
                    help='Number of signals to generate')
parser.add_argument('--length_samples', type=int, default=None, 
                    help='Length of each signal (number of samples)')
parser.add_argument('--time_duration', type=int, default=20, 
                    help='Length of sample in seconds')
parser.add_argument('--output_dir', type=str, default='generated_signals',
                    help='Output directory for generated signals')
parser.add_argument('--sampling_rate', type=int, default=None,
                    help='Sampling rate for the signals (Hz). If None, uses dataset default')
args = parser.parse_args()

def load_normalization_params(dataset):
    """Load the normalization parameters used during training"""
    min_path = f'data_min_{dataset}.npy'
    max_path = f'data_max_{dataset}.npy'
    
    if os.path.exists(min_path) and os.path.exists(max_path):
        data_min = np.load(min_path)
        data_max = np.load(max_path)
        print(f"Loaded normalization parameters from {min_path} and {max_path}")
        return data_min, data_max
    else:
        print(f"Warning: Normalization files not found. Using default [-1, 1] range.")
        return None, None

def denormalize_signals(signals, data_min, data_max):
    """Denormalize signals from [-1, 1] back to original range"""
    if data_min is not None and data_max is not None:
        # Reverse the normalization: signals = 2 * ((original - min) / (max - min)) - 1
        # So: original = ((signals + 1) / 2) * (max - min) + min
        denormalized = ((signals + 1) / 2) * (data_max - data_min) + data_min
        return denormalized
    else:
        return signals

def generate_signals(model, diffusion, config, num_signals, length_samples):
    """Generate synthetic signals using the trained diffusion model"""
    model.eval()
    device = next(model.parameters()).device
    n_channels = len(config['channel_names'])
    
    # Calculate the size needed for generation
    # The model was trained on 1024-sample windows reshaped to 32x32
    samples_per_window = 1024
    height, width = 32, 32
    
    # Calculate how many windows we need for the desired length
    if length_samples <= samples_per_window:
        num_windows = 1
        actual_length = samples_per_window
    else:
        num_windows = (length_samples + samples_per_window - 1) // samples_per_window
        actual_length = num_windows * samples_per_window
    
    print(f"Generating {num_signals} signals of {actual_length} samples each...")
    print(f"Using {num_windows} window(s) per signal")
    
    all_signals = []
    
    with torch.no_grad():
        for sig_idx in range(num_signals):
            print(f"Generating signal {sig_idx + 1}/{num_signals}...")
            
            signal_windows = []
            for window_idx in range(num_windows):
                # Start with random noise
                noise = torch.randn(1, n_channels, height, width, device=device)
                
                # Run the reverse diffusion process
                sample = noise
                for i in reversed(range(diffusion.num_timesteps)):
                    t = torch.tensor([i], device=device)
                    sample = diffusion.p_sample(
                        model,
                        sample,
                        t,
                        clip_denoised=True
                    )['sample']
                
                # Reshape back to 1D signal (from 32x32 to 1024 samples)
                signal_window = sample.reshape(1, n_channels, -1)  # (1, channels, 1024)
                signal_windows.append(signal_window.cpu())
            
            # Concatenate windows to form the full signal
            if num_windows == 1:
                full_signal = signal_windows[0]
            else:
                full_signal = torch.cat(signal_windows, dim=2)
            
            # Truncate to desired length if necessary
            if length_samples and full_signal.shape[2] > length_samples:
                full_signal = full_signal[:, :, :length_samples]
            
            all_signals.append(full_signal.squeeze(0))  # Remove batch dimension
    
    return torch.stack(all_signals).numpy()  # Shape: (num_signals, channels, length)

def save_signals_as_csv(signals, config, output_dir, sampling_rate):
    """Save generated signals as CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    num_signals, num_channels, length = signals.shape
    time_axis = np.arange(length) / sampling_rate  # Time in seconds
    
    print(f"Saving {num_signals} signals to {output_dir}...")
    
    for sig_idx in range(num_signals):
        # Create DataFrame with time column and channel columns
        data = {'Time_s': time_axis}
        for ch_idx in range(num_channels):
            channel_name = config['channel_names'][ch_idx]
            data[channel_name] = signals[sig_idx, ch_idx, :]
        
        df = pd.DataFrame(data)
        
        # Save as CSV
        filename = f"generated_signal_{sig_idx+1:03d}_{args.dataset}.csv"
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False)
        
        if sig_idx == 0:  # Print info for first signal
            print(f"Sample file: {filename}")
            print(f"  Shape: {signals[sig_idx].shape}")
            print(f"  Duration: {length/sampling_rate:.2f} seconds")
            print(f"  Sampling rate: {sampling_rate} Hz")
            print(f"  Channels: {config['channel_names']}")
    
    # Save metadata file
    metadata = {
        'dataset': args.dataset,
        'model_path': args.model_path,
        'num_signals': num_signals,
        'num_channels': num_channels,
        'length_samples': length,
        'sampling_rate': sampling_rate,
        'duration_seconds': length / sampling_rate,
        'channel_names': config['channel_names']
    }
    
    metadata_path = os.path.join(output_dir, f"metadata_{args.dataset}.txt")
    with open(metadata_path, 'w') as f:
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Metadata saved to: {metadata_path}")

def main():
    """Main generation function"""
    print("=" * 60)
    print("OpenAI Diffusion Model - ECG Signal Generation")
    print("=" * 60)
    
    # Get dataset configuration
    config = DATASETS[args.dataset]
    
    # Set sampling rate
    sampling_rate = args.sampling_rate if args.sampling_rate else config['sampling_rate']
    
    # Calculate length in samples
    if args.length_samples:
        length_samples = args.length_samples
    else:
        length_samples = args.time_duration * sampling_rate
    
    print(f"Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model: {args.model_path}")
    print(f"  Channels: {len(config['channel_names'])} ({config['channel_names']})")
    print(f"  Signals to generate: {args.num_signals}")
    print(f"  Length: {length_samples} samples ({length_samples/sampling_rate:.2f} seconds)")
    print(f"  Sampling rate: {sampling_rate} Hz")
    print(f"  Output directory: {args.output_dir}")
    
    # Check if model file exists
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    # Load normalization parameters
    data_min, data_max = load_normalization_params(args.dataset)
    
    # Create model
    print("\nCreating model...")
    model, diffusion = create_ecg_model(args.dataset)
    
    # Load trained weights
    print(f"Loading model weights from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Generate signals
    print("\nGenerating signals...")
    signals = generate_signals(model, diffusion, config, args.num_signals, length_samples)
    
    print(f"Generated signals shape: {signals.shape}")
    print(f"Generated signals range: [{signals.min():.3f}, {signals.max():.3f}]")
    
    # Denormalize signals
    if data_min is not None and data_max is not None:
        print("Denormalizing signals...")
        signals = denormalize_signals(signals, data_min, data_max)
        print(f"Denormalized signals range: [{signals.min():.3f}, {signals.max():.3f}]")
    
    # Save signals as CSV files
    print("\nSaving signals...")
    save_signals_as_csv(signals, config, args.output_dir, sampling_rate)
    
    print("\n" + "=" * 60)
    print("✅ Signal generation completed successfully!")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"📊 Generated {args.num_signals} signals")
    print(f"⏱️  Duration: {length_samples/sampling_rate:.2f} seconds each")
    print("=" * 60)

if __name__ == "__main__":
    main()
