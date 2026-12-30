#Data: https://physionet.org/content/nifeadb/1.0.0/
import wfdb
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

data_path = 'data/non-invasive-fetal-ecg-arrhythmia-database-1.0.0'
sample_rate = 1000  # Hz
plot_duration_sec = 5
plot_samples = sample_rate * plot_duration_sec

# Arrhythmia record
arr_record_name = 'ARR_01'
arr_record = wfdb.rdrecord(f'{data_path}/{arr_record_name}')
arr_annotation = wfdb.rdann(f'{data_path}/{arr_record_name}', 'hea')

print(f"Arrhythmia Record Channel Names: {arr_record.sig_name}")

# Plot 5 seconds of arrhythmia ECG (matplotlib)
plt.figure(figsize=(12, 4))
for ch in range(arr_record.p_signal.shape[1]):
    plt.plot(np.arange(plot_samples) / sample_rate, arr_record.p_signal[:plot_samples, ch], label=arr_record.sig_name[ch])
plt.title(f'Arrhythmia Record {arr_record_name} (First 5 sec)')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.tight_layout()
plt.show()

fig_arr = go.Figure()
fig_arr.add_trace(go.Scatter(y=arr_record.p_signal[:plot_samples, 0], mode='lines', name=arr_record.sig_name[0]))
fig_arr.update_layout(
    title=f'Arrhythmia Record {arr_record_name} (First 5 sec)',
    xaxis_title="Time (samples)",
    yaxis_title="Amplitude (mV)",
)
fig_arr.show()

# Normal record (example: NR_01)
normal_record_name = 'NR_01'
normal_record = wfdb.rdrecord(f'{data_path}/{normal_record_name}')
normal_annotation = wfdb.rdann(f'{data_path}/{normal_record_name}', 'hea')

print(f"Normal Record Channel Names: {normal_record.sig_name}")

# Plot 5 seconds of normal ECG (matplotlib)
plt.figure(figsize=(12, 4))
for ch in range(normal_record.p_signal.shape[1]):
    plt.plot(np.arange(plot_samples) / sample_rate, normal_record.p_signal[:plot_samples, ch], label=normal_record.sig_name[ch])
plt.title(f'Normal Record {normal_record_name} (First 5 sec)')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude (mV)')
plt.legend()
plt.tight_layout()
plt.show()

fig_norm = go.Figure()
fig_norm.add_trace(go.Scatter(y=normal_record.p_signal[:plot_samples, 0], mode='lines', name=normal_record.sig_name[0]))
fig_norm.update_layout(
    title=f'Normal Record {normal_record_name} (First 5 sec)',
    xaxis_title="Time (samples)",
    yaxis_title="Amplitude (mV)",
)
fig_norm.show()
