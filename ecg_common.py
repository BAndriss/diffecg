"""
Settings and preprocessing shared by the ECG scripts.

- Folder names and record lists of the PhysioNet datasets
- Channel names, sampling rate and model size for each dataset
- Filtering, normalization and sliding windows
- Creation of the diffusion model, so that training and generation always match
"""
import os

import numpy as np

AADFED_DIR = 'data/abdominal-and-direct-fetal-ecg-database-1.0.0'
MITBIH_DIR = 'data/mit-bih-arrhythmia-database-1.0.0'
NIFEADB_DIR = 'data/non-invasive-fetal-ecg-arrhythmia-database-1.0.0'

AADFED_RECORDS = ['r01', 'r04', 'r07', 'r08', 'r10']

MITBIH_NORMAL_RECORDS = [
    '100', '101', '103', '105', '112', '114', '115', '116', '118', '119', '122', '124'
]
MITBIH_ARRHYTHMIA_RECORDS = [
    '102', '104', '106', '107', '108', '109', '111', '113', '117', '121', '123',
    '200', '201', '202', '203', '205', '207', '208', '209', '210', '212', '213',
    '214', '215', '217', '219', '220', '221', '222', '223', '228', '230', '231',
    '232', '233', '234'
]
MITBIH_ALL_RECORDS = sorted(MITBIH_NORMAL_RECORDS + MITBIH_ARRHYTHMIA_RECORDS)

NIFEADB_NORMAL_RECORDS = [f'NR_{i:02d}' for i in range(1, 15)]
# ARR_10 is excluded because it has only 5 channels
NIFEADB_ABNORMAL_RECORDS = [f'ARR_{i:02d}' for i in range(1, 13) if i != 10]

AADFED = {
    'channel_names': ['Channel_1', 'Channel_2', 'Channel_3', 'Channel_4', 'Channel_5'],
    'sampling_rate': 1000,  # Hz
    'model_channels': 384,
    'model_res_blocks': 4,
    'model_heads': 8,
    'attention_resolutions': '32,16,8',
}
MITBIH = {
    'channel_names': ['MLII', 'V5'],
    'sampling_rate': 360,  # Hz
    'model_channels': 256,
    'model_res_blocks': 3,
    'model_heads': 4,
    'attention_resolutions': '32,16,8',
}
NIFEADB = {
    'channel_names': ['Abdomen_1', 'Abdomen_2', 'Abdomen_3', 'Abdomen_4', 'Abdomen_5'],
    'sampling_rate': 1000,  # Hz
    'model_channels': 320,
    'model_res_blocks': 3,
    'model_heads': 1,  # 320-based widths are not divisible by 6
    'attention_resolutions': '16,8',
}

DATASETS = {
    'aadfed': {**AADFED, 'records': AADFED_RECORDS},
    'mitbih_all': {**MITBIH, 'records': MITBIH_ALL_RECORDS},
    'mitbih_normal': {**MITBIH, 'records': MITBIH_NORMAL_RECORDS},
    'mitbih_arrhythmia': {**MITBIH, 'records': MITBIH_ARRHYTHMIA_RECORDS},
    'nifeadb_normal': {**NIFEADB, 'records': NIFEADB_NORMAL_RECORDS},
    'nifeadb_abnormal': {**NIFEADB, 'records': NIFEADB_ABNORMAL_RECORDS},
}


def create_ecg_model(dataset, in_channels=None):
    """Create the 32x32 U-Net and the diffusion process used for a dataset."""
    from openai_diffusion.improved_diffusion.script_util import create_model_and_diffusion

    config = DATASETS[dataset]
    return create_model_and_diffusion(
        image_size=32,
        class_cond=False,
        learn_sigma=False,
        sigma_small=False,
        num_channels=config['model_channels'],
        num_res_blocks=config['model_res_blocks'],
        num_heads=config['model_heads'],
        num_heads_upsample=-1,
        attention_resolutions=config['attention_resolutions'],
        dropout=0.1,
        diffusion_steps=1000,
        noise_schedule="cosine",
        timestep_respacing="",
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=True,
        rescale_learned_sigmas=True,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        in_channels=in_channels or len(config['channel_names']),
    )


def normalize_channels(data):
    """Scale each channel of an array (n_channels, n_times) to mean 0 and std 1, then clip to [-1, 1]."""
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    return np.clip((data - mean) / (std + 1e-8), -1, 1)


def filter_raw_edf(raw, notch_hz=50):
    """Apply high-pass (0.5 Hz), low-pass (100 Hz) and notch filters to an MNE recording in place."""
    raw.filter(l_freq=0.5, h_freq=None, verbose=False)
    raw.filter(l_freq=None, h_freq=100, verbose=False)
    raw.notch_filter(freqs=notch_hz, verbose=False)
    return raw


def filter_signal(data, fs, notch_hz):
    """Apply high-pass (0.5 Hz), low-pass (100 Hz) and notch filters to an array (n_channels, n_times)."""
    from scipy import signal

    for b, a in (
        signal.butter(4, 0.5 / (fs / 2), btype='high'),
        signal.butter(4, 100 / (fs / 2), btype='low'),
        signal.iirnotch(notch_hz, 30, fs),
    ):
        data = signal.filtfilt(b, a, data, axis=1)
    return data


def sliding_windows(data, window_size, step_size, max_std):
    """
    Cut an array (n_channels, n_times) into overlapping windows.

    Windows with missing values, or with a value above max_std standard
    deviations, are skipped. Windows of 256 samples are padded symmetrically to
    1024 samples, so that they can be reshaped to a 32x32 image.
    """
    windows = []
    for start in range(0, data.shape[1] - window_size + 1, step_size):
        window = data[:, start:start + window_size]
        if np.any(np.isnan(window)) or np.any(np.abs(window) > max_std * np.std(window)):
            continue
        if window_size == 256:
            window = np.pad(window, ((0, 0), (0, 1024 - window_size)), mode='symmetric')
        windows.append(window)
    return windows


def load_edf_windows(record_names, window_size=256, step_size=128, apply_filter=False):
    """Load ADFECGDB windows with all channels. Shape: (n_windows, n_channels, length)."""
    import mne

    windows = []
    for record_name in record_names:
        raw = mne.io.read_raw_edf(f'{AADFED_DIR}/{record_name}.edf', preload=True)
        if apply_filter:
            filter_raw_edf(raw)
        windows += sliding_windows(raw.get_data(), window_size, step_size, max_std=5)
    return np.stack(windows) if windows else np.empty((0, 0, 0))


def load_wfdb_windows(data_dir, record_names, n_channels, first_channel=0, notch_hz=50,
                      window_size=256, step_size=128, apply_filter=False):
    """
    Load windows from WFDB records. Shape: (n_windows, n_used_channels, length).

    Records without exactly n_channels channels are skipped. Channels before
    first_channel are left out.
    """
    import wfdb

    all_windows = []
    for record_name in record_names:
        try:
            record = wfdb.rdrecord(os.path.join(data_dir, record_name))
            data = record.p_signal.T  # shape: (n_channels, n_times)
            if data.shape[0] != n_channels:
                print(f"Warning: Record {record_name} has {data.shape[0]} channels, expected {n_channels}. Skipping.")
                continue
            data = data[first_channel:]
            if apply_filter:
                data = filter_signal(data, record.fs, notch_hz)

            print(f"Processing record {record_name}: {data.shape}")
            windows = sliding_windows(data, window_size, step_size, max_std=10)
            all_windows += windows
            print(f"  Extracted {len(windows)} windows from {record_name}")
        except Exception as e:
            print(f"Error processing record {record_name}: {e}")
    return np.stack(all_windows) if all_windows else np.empty((0, 0, 0))


def load_training_windows(dataset, window_size=256, step_size=128, apply_filter=False):
    """Load all training windows of a dataset from DATASETS."""
    records = DATASETS[dataset]['records']
    options = dict(window_size=window_size, step_size=step_size, apply_filter=apply_filter)
    if dataset == 'aadfed':
        return load_edf_windows(records, **options)
    if dataset.startswith('mitbih'):
        return load_wfdb_windows(MITBIH_DIR, records, n_channels=2, notch_hz=60, **options)
    # NIFEADB: channel 0 is the ECG lead, only the 5 abdominal channels are used
    return load_wfdb_windows(NIFEADB_DIR, records, n_channels=6, first_channel=1, **options)
