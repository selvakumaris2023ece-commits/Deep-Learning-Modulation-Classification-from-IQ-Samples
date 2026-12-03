                          SLOT 48 — Deep-learning modulation classification from IQ samplesz

Project objective
-----------------
Build a CNN in Python/PyTorch that classifies wireless modulation schemes
from raw I/Q samples and study how accuracy changes with SNR.

Modulations used
----------------
BPSK, QPSK, 8PSK and 16QAM.

What is included
----------------
- slot48_modulation_classification.py : complete reproducible source code
- iq_modulation_cnn.pth                : trained PyTorch model
- outputs/01_iq_constellations.png     : I/Q constellation visualization
- outputs/02_training_accuracy.png     : CNN training/validation curve
- outputs/03_accuracy_vs_snr.png       : accuracy versus SNR
- outputs/04_confusion_matrix.png      : classification confusion matrix
- outputs/05_snr_distribution.png      : generated dataset SNR distribution

One-run result from the generated experiment
---------------------------------------------
Test accuracy: 68.14%

SNR test points:
-5 dB: 25.0%, 0 dB: 51.2%, 5 dB: 64.2%, 10 dB: 72.2%, 15 dB: 74.2%, 20 dB: 75.7%

How to run
----------
1. Install Python 3.10+.
2. Install packages:
   pip install numpy matplotlib scikit-learn torch
3. Run:
   python slot48_modulation_classification.py

Important note
--------------
The dataset is synthetically generated for an academic demonstration.
The reported values are results of this generated experiment, not claims
about a real-world radio receiver. For a stronger project, an open IQ
dataset can later be substituted.
