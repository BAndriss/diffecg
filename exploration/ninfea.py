# Data: https://doi.org/10.13026/c4n5-3b04
# Plot the NINFEA signal 
import wfdb
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go


data_path = 'data/ninfea-non-invasive-multimodal-foetal-ecg-doppler-dataset-for-antenatal-cardiology-research-1.0.0/wfdb_format_ecg_and_respiration'

record_name = '1'

record = wfdb.rdrecord(f'{data_path}/{record_name}')   # Fill in the missing variable
header = wfdb.rdheader(f'{data_path}/{record_name}')   # Fill in the missing variable
# Basic information
print(record.__dict__)     # Fill in to inspect record metadata
print(header.__dict__) # Fill in to inspect annotation metadata

# Plot ECG
wfdb.plot_wfdb(record=record, title=f'Record {record_name} from NlnFEA')  # Fill in the arguments

# fig = go.Figure()
# fig.add_trace(go.Scatter(y=record.p_signal[:, 0], mode='lines', name=record.sig_name[0]))
# fig.update_layout(
#     title=f'Record {record_name} from NlnFEA',
#     xaxis_title="Time (samples)",
#     yaxis_title="Amplitude (mV)",
# )
# fig.show()

print(f"Signal Names: {header.sig_name}")
print(f"Sampling Frequency: {header.fs} Hz")
print(f"Channel Names: {header.sig_name}")
# print(f"Number of Signals: {header.nsig}")

# Plot all signals dynamically using matplotlib
sub_number = 2#len(header.sig_name)
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for i, signal_name in enumerate(header.sig_name):
    if i >= sub_number:
        break
    ax[i].plot(record.p_signal[:, i], label=signal_name)
    ax[i].set_title(signal_name)
    ax[i].set_ylabel("Amplitude (mV)")
    ax[i].legend()

plt.xlabel("Time (samples)")
plt.tight_layout()
plt.show()
