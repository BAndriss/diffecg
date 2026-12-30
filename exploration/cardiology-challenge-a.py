#Data: https://physionet.org/content/challenge-2013/1.0.0/
# Plot the a01 signal to investigate the signal characteristic
import wfdb
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

data_path = 'data/noninvasive-fetal-ecg-the-physionet-computing-in-cardiology-challenge-2013-1.0.0/set-a'
data_path_b = 'data/noninvasive-fetal-ecg-the-physionet-computing-in-cardiology-challenge-2013-1.0.0/set-b'

record_name = 'a01'
record = wfdb.rdrecord(f'{data_path}/{record_name}')   # Fill in the missing variable
annotation = wfdb.rdann(f'{data_path}/{record_name}', 'fqrs ')  # Fill in the annotation extension

# Basic information
print(record.__dict__)     # Fill in to inspect record metadata
print(annotation.__dict__) # Fill in to inspect annotation metadata

print(f"Channel Names: {record.sig_name}")
# Plot ECG
wfdb.plot_wfdb(record=record, annotation=annotation, title=f'Record {record_name} from NlnFEA')  # Fill in the arguments


fig = go.Figure()
fig.add_trace(go.Scatter(y=record.p_signal[:, 0], mode='lines', name=record.sig_name[0]))
fig.update_layout(
    title=f'Record {record_name} from NlnFEA',
    xaxis_title="Time (samples)",
    yaxis_title="Amplitude (mV)",
)
fig.show()
