# Data: https://www.physionet.org/content/adfecgdb/1.0.0/
# Read the AADFED dataset and print the statistical values and plot the record_name signal
import wfdb
import math
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data_path = 'data/abdominal-and-direct-fetal-ecg-database-1.0.0'

record_name = 'r04'

raw = mne.io.read_raw_edf(f'{data_path}/{record_name}.edf', preload=True)
# Print basic information about the data
print(raw.info)
print(f"Signal Names: {raw.ch_names}")
# Plot the raw data
# raw.plot(scalings='auto', title=f'AADFED - Raw Data from {record_name}', show=True, block=True)

print(f"Sampling Frequency: {raw.info['sfreq']} Hz")

# Print time information
print(f"Time Duration: {raw.times[-1]} seconds")

# Plot all channels in subplots - showing only first 5 seconds
sampling_freq = raw.info['sfreq']
samples_5sec = int(5 * sampling_freq)  # 5 seconds worth of samples

fig, axes = plt.subplots(len(raw.ch_names), 1, figsize=(20, 4*len(raw.ch_names)))
if len(raw.ch_names) == 1:
    axes = [axes]  # Make it iterable if only one channel

data = raw.get_data()
time_axis_5sec = raw.times[:samples_5sec]  # First 5 seconds

for i, ch_name in enumerate(raw.ch_names):
    axes[i].plot(time_axis_5sec, data[i, :samples_5sec], color='purple', linewidth=0.8)
    axes[i].set_title(f'Channel {i}: {ch_name} (First 5 seconds)')
    axes[i].set_xlabel('Time (seconds)')
    axes[i].set_ylabel('Amplitude')
    axes[i].grid(True, alpha=0.3)
    axes[i].set_xlim(0, 5)  # Ensure x-axis shows 0-5 seconds

plt.tight_layout()
plt.show()

# Alternative: Plot all channels overlaid on single plot - 5 seconds
plt.figure(figsize=(20, 8))
for i, ch_name in enumerate(raw.ch_names):
    plt.plot(time_axis_5sec, data[i, :samples_5sec], label=f'Channel {i}: {ch_name}', alpha=0.7, linewidth=0.8)

plt.title(f'All Channels - {record_name} (First 5 seconds)')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 5)
plt.show()

# df = raw.to_data_frame()
# print(df.head())
data = raw.get_data()
df = pd.DataFrame(data.T, columns=raw.ch_names)

stats = df.describe().T  # Transpose for easier reading

# print("\nStatistical values for each channel:")
# print(stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']])
record_names = ['r01', 'r04', 'r07', 'r08', 'r10']
every_data = []
for record_name in record_names:
    raw = mne.io.read_raw_edf(f'{data_path}/{record_name}.edf', preload=True)
    data = raw.get_data()
    df = pd.DataFrame(data.T, columns=raw.ch_names)
    every_data.append(df)
    stats = df.describe().T
    print(f"\nStatistical values for {record_name}:")
    print(stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']])

every_data = pd.concat(every_data, ignore_index=True)
print("Max: ", every_data.max())
print("Min: ", every_data.min())
stats = every_data.describe().T 
print("\nStatistical values for all records combined:")
print(stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']])


# Normalize the data to [-1, 1] range
data_min = np.load('data_min.npy')
data_max = np.load('data_max.npy')

# Denormalize generated data back to original scale
every_data = ((every_data + 1) / 2) * (data_max - data_min) + data_min
stats = every_data.describe().T 
print("\nStatistical values for all records combined, normalized:")
print(stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']])

#                  mean        std         min        25%         50%         75%         max
# time       149.999500  86.602685    0.000000  74.999750  149.999500  224.999250  299.999000
# Direct_1     0.175548  83.862597 -752.661485 -19.050291   -0.850013   19.150292  471.957201
# Abdomen_1    0.025178  37.642446 -358.855476  -7.950121    1.850028   11.150170  146.952242
# Abdomen_2   -0.011083  52.648285 -482.957369 -14.950228    0.950014   17.850272  257.253925
# Abdomen_3   -0.016606  48.361770 -465.957110 -11.050169    0.550008   13.450205  218.353332
# Abdomen_4   -0.015268  58.335289 -512.357818 -16.750256   -1.650025   16.250248  318.854865

#Statistical values for generated signal:
#                 mean       std       min       25%       50%       75%      max
#            -0.049847  0.174048 -0.687957 -0.165877 -0.057314  0.065348  0.65755
# Statistical values for generated sample 1: {'mean': np.float64(-0.04664743979778934), 'std': np.float64(0.1730734125768417), 'min': np.float64(-0.7904374532842464), '25%': np.float64(-0.16057470055985096), '50%': np.float64(-0.05654732870587581), '75%': np.float64(0.06180965847807976), 'max': np.float64(0.7404404465431733)}

#
#
# Statistical values for generated signal:
#                         mean       std       min       25%       50%       75%       max
# Generated sample 1 -0.000866  0.001156 -0.027492 -0.001439 -0.000716 -0.000114  0.005509



# Statistical values for generated signal:
#                mean       std       min       25%       50%       75%       max
# Direct_1  -0.029649  0.183825 -0.818639 -0.111028 -0.016104  0.083858  0.408628
# Abdomen_1  0.047022  0.222928 -0.627829 -0.058361  0.031046  0.121156  0.833805
# Abdomen_2  0.040567  0.204463 -0.512412 -0.088743  0.012421  0.128013  0.875930
# Abdomen_3  0.015901  0.194698 -0.791006 -0.080206  0.003965  0.109306  0.754621
# Abdomen_4  0.051347  0.195899 -0.579302 -0.058029  0.029251  0.130283  0.685321

# Statistical values for generated signal:
# No shuffle
#                mean       std       min       25%       50%       75%       max
# Direct_1   0.001886  0.130053 -0.330846 -0.093634  0.005147  0.099986  0.294017
# Abdomen_1  0.001922  0.127969 -0.326194 -0.090488 -0.002157  0.094455  0.294202
# Abdomen_2  0.005586  0.139663 -0.421656 -0.082157  0.000271  0.104146  0.376258
# Abdomen_3  0.005738  0.124592 -0.313569 -0.083413  0.000871  0.088075  0.417579
# Abdomen_4  0.005030  0.128574 -0.348405 -0.078065  0.002524  0.100348  0.293648