import os
import torch
import numpy as np
import wfdb
from torch.utils.data import Dataset

from ecg_common import normalize_channels

class NIFEADBMultiChannelDataset(Dataset):
    """
    Multi-channel NIFEADB dataset that uses only abdominal channels (excludes ECG).
    NIFEADB channels: 0=ECG, 1-5=Abdomen_1 to Abdomen_5
    Returns each sample as a tensor of shape (5, window_size) containing only abdominal channels.
    When batched, DataLoader will produce (batch, 5, window_size).
    """
    def __init__(self, data_dir, record_names, window_size=256, normalize=True):
        self.samples = []
        self.labels = []
        # We use 5 abdominal channels (excluding ECG channel 0)
        self.n_abdominal_channels = 5
        
        for record_name in record_names:
            record = wfdb.rdrecord(os.path.join(data_dir, record_name))
            data = record.p_signal.T  # shape: (n_channels, n_times)
            n_channels, n_times = data.shape
            
            # Check if we have the expected 6 channels (1 ECG + 5 abdominal)
            if n_channels != 6:
                raise ValueError(f"Record {record_name} has {n_channels} channels, "
                               f"but expected 6 channels (1 ECG + 5 abdominal). Please check your data.")
            
            # Extract only abdominal channels (channels 1-5, excluding ECG channel 0)
            abdominal_data = data[1:6, :]  # shape: (5, n_times)
            
            if normalize:
                abdominal_data = normalize_channels(abdominal_data)
            
            print(f"Processing {record_name}:")
            print(f"  Original data shape: {data.shape}")
            print(f"  Abdominal data shape: {abdominal_data.shape}")
            print(f"  Abdominal channels value range: [{np.min(abdominal_data):.3f}, {np.max(abdominal_data):.3f}]")
            print(f"  Abdominal channels mean: {np.mean(abdominal_data):.3f}, std: {np.std(abdominal_data):.3f}")
            
            # Create sliding windows that preserve all abdominal channels
            for i in range(0, n_times - window_size, window_size):
                window = abdominal_data[:, i:i+window_size]  # shape: (5, window_size)
                self.samples.append(window)
                self.labels.append(0)  # Dummy label, change if you have actual labels
        
        self.samples = np.stack(self.samples)  # shape: (n_samples, 5, window_size)
        self.labels = np.array(self.labels)
        
        print(f"\nDataset created with {len(self.samples)} samples")
        print(f"Sample shape: {self.samples.shape}")
        print(f"Using {self.n_abdominal_channels} abdominal channels (excluding ECG)")
        print(f"Abdominal channels: Abdomen_1, Abdomen_2, Abdomen_3, Abdomen_4, Abdomen_5")

    def get_channel_names(self):
        """Return the names of the channels used in this dataset"""
        return ['Abdomen_1', 'Abdomen_2', 'Abdomen_3', 'Abdomen_4', 'Abdomen_5']

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        waveform = self.samples[idx]  # shape: (5, window_size) - only abdominal channels
        label = self.labels[idx]
        
        return {
            'waveform': torch.from_numpy(waveform).float(),
            'label': torch.tensor(label).long()
        }
