# DiffECG: Diffusion Models for Synthetic Fetal ECG

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Healthcare%20AI-009260)

**Can diffusion models generate realistic non-invasive fetal ECG signals?** This project adapts two diffusion architectures to multi-channel ECG recordings, trains them on public PhysioNet data, and evaluates the output with statistical, spectral and distribution-based metrics.

> **In short:** I adapted two diffusion models to ECG signals with up to 6 channels and compared the output with real recordings.<br>
> **Key finding:** neither model produced realistic signals yet. Some similarity scores looked good, but heartbeat peaks, rhythm and amplitude did not match real recordings.

Large Master Project, M.Sc. Computer Science, University of Bayreuth, summer 2025, by [András Bidló](https://www.linkedin.com/in/andrasbidlo).

## Why it matters

Fetal ECG helps clinicians assess the health of a fetus, and machine learning models that analyse it need large amounts of clinical data. Public recordings are scarce, especially recordings with arrhythmias. Synthetic signals could help fill that gap, but only if they preserve the structure of a real ECG.

## What I built

- **OpenAI Improved Diffusion for time series.** I adapted a 2D image model to ECG by padding each window to 1,024 samples, reshaping it to 32×32, and treating ECG leads like colour channels. The network accepts a variable number of leads.
- **Multi-channel DiffWave.** I extended a single-channel 1D ECG model to 2, 5 or 6 leads and added loaders for three datasets, CSV export and an extended evaluation. This code is not in the repository; see [DiffWave code](#diffwave-code).
- **Preprocessing.** Optional high-pass, low-pass and notch filtering, overlapping windows, outlier rejection and per-channel normalisation.
- **Evaluation.** Relative entropy, Fréchet distance, MMD, sliced Wasserstein distance, PRD, DTW, histogram similarity and spectral correlation, next to visual comparison.
- **Downstream test.** A random forest that separates normal from arrhythmic recordings, with options to add generated signals to the training data or to test on them.

```mermaid
flowchart LR
    A[PhysioNet recordings] --> B[Filter and normalise]
    B --> C[Sliding windows]
    C --> D[Improved Diffusion<br/>32×32 2D U-Net]
    C --> E[DiffWave<br/>1D dilated convolutions]
    D --> F[Synthetic ECG]
    E --> F
    F --> G[Similarity metrics]
    F --> H[Arrhythmia classifier]
```

## Results

Both models trained and produced multi-channel signals, but **neither reproduced a realistic fetal ECG waveform**. The metrics did not agree with each other or with what the plots show, which became one of the main lessons of the project.

| Metric | Improved Diffusion | DiffWave | Better |
|---|---:|---:|:---:|
| Relative entropy | 5.682 | 1.660 | lower |
| PRD (%) | 96.07 | 135.60 | lower |
| Histogram intersection | 0.023 | 0.536 | higher |
| Max. cross-correlation | 0.544 | 0.285 | higher |
| PSD correlation | 0.940 | 0.931 | higher |

*Values as of July 2025. The two models were evaluated on differently scaled signals, so scale-dependent metrics (Fréchet distance, MMD, sliced Wasserstein, DTW) are not comparable and are left out of this table. The DiffWave evaluation also used a random label, so its values may change when it is repeated with label 0 (see [the classifier test](#can-a-classifier-detect-arrhythmia)).*

**Improved Diffusion** compared with a real recording. The generated window is repeated to fill five seconds. It has a peak-like shape, but its amplitude and rhythm do not match.

![Real ECG and Improved Diffusion output over five seconds](docs/images/openai_real_vs_generated.png)

**DiffWave**, one channel over a 256-sample window. The amplitude range is closer, but the output is noisy. It was also generated with a random label.

![Real ECG and DiffWave output over 256 samples](docs/images/diffwave_real_vs_generated.png)

### Can a classifier detect arrhythmia?

I trained a random forest on real NIFEADB recordings to separate normal from arrhythmic signals. The result depends strongly on how the data is split:

| Real signals, split by | Accuracy | Arrhythmias detected (recall) |
|---|---:|---:|
| Window (random 80/20 split) | 86% | 83% |
| Recording (5-fold cross-validation) | 71% | 62% |
| *Always answering "normal"* | *57%* | *0%* |

With a split by window, parts of the same recording are in both the training and the test data, so the classifier can recognise the recording instead of the arrhythmia. The split by recording is the fairer number, and it varies between 47% and 97% from fold to fold.

I then tested the classifier, trained on real recordings only, on generated signals. It has to tell which class each signal was generated for. Both classes have equally many signals, so guessing gives 50%:

| Generated signals | Number of signals | Accuracy | 95% range |
|---|---:|---:|---:|
| Improved Diffusion | 80 | 51% | 46–55% |
| DiffWave, random label (0 to 3) | 16 | 49% | 39–59% |
| DiffWave, label 0 as in training | 16 | **80%** | 77–83% |

**The label made the difference for DiffWave.** All NIFEADB training windows had the label 0, but my generation script picked a random label from 0 to 3, so most signals used a label the model had never learned. With label 0, the normal and the arrhythmia model produce signals that the classifier can tell apart.

This does not make the signals medically realistic. The classifier and the DiffWave models learned from the same recordings, so the score may partly reflect features of those recordings. The DiffWave test is also small: 16 signals of about five seconds, from one trained model per class.

The Improved Diffusion signals are nearly flat within each window and jump at the window borders, which fits the score at chance level.

### What I learned

**One good metric proves little.** A nearly flat signal can score well on distance metrics when amplitudes are tiny. Metrics need normalised inputs, a visual check and a practical test such as classification.

**The split matters.** Splitting by window instead of by recording made the classifier look 15 percentage points better than it is.

**Generate with the labels you trained on.** A wrong label raises no error, but it moved the DiffWave score from 80% to chance level.

### Why the signals were not realistic

The plots show the problem: heartbeat peaks, rhythm and amplitude do not match real recordings. The causes below are likely explanations based on the code and data. I have not tested them separately.

- **Very short windows.** At 1,000 Hz, 256 samples cover about a quarter of a second, less than one full heartbeat cycle, so the models never see a rhythm.
- **Mirrored padding.** For Improved Diffusion, each 256-sample window is mirrored to fill 1,024 samples, so three quarters of the input is repeated signal.
- **Preprocessing that affects peaks.** Outlier rejection can drop windows with sharp QRS peaks, and the clipping used for DiffWave on the fetal datasets flattens them.
- **2D reshaping.** Turning a 1D signal into a 32×32 image can break up the time structure that defines an ECG.
- **Mixed signals.** Abdominal recordings contain the mother's ECG, which is usually much stronger than the baby's.
- **Limited data.** The fetal datasets are small, with only 12 arrhythmia recordings.

### Next steps

1. Lower the sampling rate and use windows that cover several heartbeats, without mirrored padding.
2. Keep the QRS peaks: replace clipping and outlier rejection with robust scaling.
3. Separate the maternal ECG first, then train on the fetal signal. The trade-off is that separation can remove medically relevant information.
4. Guide the generation with physiological rules, such as heart rate or a maximum R-peak amplitude.
5. Train on larger and more diverse fetal ECG data.
6. Evaluate on normalised signals, and add clinical checks such as heart rate and QRS detection.
7. Repeat the DiffWave evaluation with label 0, and the classifier test with more signals and with recordings that the generative models have not seen.

### Known limitations

- By default, the classifier splits data by window; use `--split_by_recording` for the stricter test. With `--num_generated`, some generated signals also end up in the test data.
- Trained checkpoints are not included.

## Datasets

All datasets are public. Download them from PhysioNet and extract them into `data/`.

| Dataset | Recordings | Used for |
|---|---|---|
| [ADFECGDB](https://physionet.org/content/adfecgdb/1.0.0/) (`aadfed` in the code) | 5 | Training, evaluation |
| [NIFEADB](https://physionet.org/content/nifeadb/1.0.0/) | 26 (12 arrhythmia, 14 normal) | Training, classification |
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) | 48 | Training on adult ECG |
| [CinC Challenge 2013](https://physionet.org/content/challenge-2013/1.0.0/) | 75 | Exploration |
| [NInFEA](https://physionet.org/content/ninfea/1.0.0/) | 60 | Exploration |
| [NIFECGDB](https://physionet.org/content/nifecgdb/1.0.0/) | 55 | Exploration |

The scripts expect these folder names:

```
data/
├── abdominal-and-direct-fetal-ecg-database-1.0.0/
├── mit-bih-arrhythmia-database-1.0.0/
└── non-invasive-fetal-ecg-arrhythmia-database-1.0.0/
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Improved Diffusion** (run from the repository root)

```bash
python openai_diffusion_train.py --dataset nifeadb_normal --apply_filter
python openai_diffusion_generate.py --dataset nifeadb_normal \
    --model_path diffusion_ecg_model_best_nifeadb_normal.pth --num_signals 10
```

Training runs on the CPU by default. `openai_diffusion_test.py` evaluates a trained model; set its checkpoint paths and model size at the top of the script first.

**Classifier** (run from the repository root)

```bash
python nifeadb_classifier.py
python nifeadb_classifier.py --split_by_recording
python nifeadb_classifier.py --num_generated 200
```

The last command adds generated signals to the data. It reads CSV files from `generated_signals/normal/` and `generated_signals/abnormal/`; use `--output_dir` when generating to put them there.

### DiffWave code

My multi-channel DiffWave version is a modification of [tnquoc/ECG-Diffusion-DiffWave](https://github.com/tnquoc/ECG-Diffusion-DiffWave), so its code is not included here. Please see the original repository for the base model. My changes were:

- input and output layers for 2, 5 or 6 ECG channels instead of one
- dataset loaders for ADFECGDB, NIFEADB and MIT-BIH
- early stopping, CSV export of generated signals, and evaluation with the metrics listed above

## Repository structure

```
├── openai_diffusion_train.py        Train Improved Diffusion on ECG
├── openai_diffusion_generate.py     Generate signals as CSV
├── openai_diffusion_test.py         Compare generated and real signals
├── nifeadb_classifier.py            Normal vs. arrhythmia classifier
├── dataset_nifeadb.py               NIFEADB loader for the classifier
├── ecg_common.py                    Shared dataset settings, filters, windows and model setup
├── histogram_similarity.py          Shared similarity metric
├── openai_diffusion/                Adapted OpenAI model code
├── exploration/                     First look at each dataset
└── docs/images/                     Result plots used in this README
```

## Credits

Supervised by Prof. Dr.-Ing. Heike Leutheuser, [Chair of Machine Learning in Medicine](https://ai11.uni-bayreuth.de/), University of Bayreuth.

This project builds on existing work:

- [openai/improved-diffusion](https://github.com/openai/improved-diffusion) (MIT License), Nichol and Dhariwal, [*Improved Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2102.09672), 2021. The code in `openai_diffusion/` is theirs, changed to support a variable number of channels.
- [tnquoc/ECG-Diffusion-DiffWave](https://github.com/tnquoc/ECG-Diffusion-DiffWave), by Tran et al. (2023), the official implementation of [*A Novel Approach for Long ECG Synthesis Utilize Diffusion Probabilistic Model*](https://dl.acm.org/doi/10.1145/3591569.3591621). **The DiffWave experiments in this project build on this repository.**
- [PhysioNet](https://physionet.org/) for the ECG databases.

AI tools used during development: GitHub Copilot, Gemini, ChatGPT and Claude AI.

*This is a research project. It is not a medical device and must not be used for diagnosis.*
