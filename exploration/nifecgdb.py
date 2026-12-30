# Data: https://physionet.org/content/nifecgdb/1.0.0/
# https://www.ahajournals.org/doi/10.1161/01.cir.101.23.e215?url_ver=Z39.88-2003&rfr_id=ori:rid:crossref.org&rfr_dat=cr_pub%20%200pubmed
# Read the NIFECGDB dataset and print the statistical values and plot the record_name signal
import wfdb
import math

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data_path = 'data/non-invasive-fetal-ecg-database-1.0.0'

record_name = 'ecgca102'

raw = mne.io.read_raw_edf(f'{data_path}/{record_name}.edf', preload=True)
# Print basic information about the data
print(raw.info)
print(f"Signal Names: {raw.ch_names}")
# Plot the raw data
raw.plot(scalings='auto', title=f'NIFECGDB - Raw Data from {record_name}', show=True, block=True)

# fig = plt.figure(figsize=(150,50))
# ax = plt.axes()
# for i in np.arange(n):
#     ax.plot(signals[i] , color='purple' )
#     plt.show()

df = raw.to_data_frame()
print(df.head())