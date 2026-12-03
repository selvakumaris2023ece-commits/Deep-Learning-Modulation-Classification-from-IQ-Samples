"""
Slot 48 - Deep-learning modulation classification from IQ samples
Python + PyTorch

This standalone script:
1. Synthesizes labelled IQ samples for BPSK, QPSK, 8PSK and 16QAM.
2. Adds AWGN over a range of SNR values.
3. Trains a 1-D CNN directly on I/Q sequences.
4. Evaluates test accuracy and a confusion matrix.
5. Produces accuracy-vs-SNR, training curves and IQ constellation plots.

Requirements:
    pip install numpy matplotlib scikit-learn torch

Run:
    python slot48_modulation_classification.py
"""

import random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
MODS = ["BPSK", "QPSK", "8PSK", "16QAM"]
N = 128

def symbols_for(mod, n):
    if mod == "BPSK":
        bits = np.random.randint(0, 2, n)
        return (2 * bits - 1).astype(np.complex64)
    if mod == "QPSK":
        k = np.random.randint(0, 4, n)
        return np.exp(1j * (np.pi/4 + k*np.pi/2)).astype(np.complex64)
    if mod == "8PSK":
        k = np.random.randint(0, 8, n)
        return np.exp(1j * k*np.pi/4).astype(np.complex64)
    if mod == "16QAM":
        levels = np.array([-3, -1, 1, 3], dtype=np.float32)
        i = np.random.choice(levels, n)
        q = np.random.choice(levels, n)
        return ((i + 1j*q) / np.sqrt(10)).astype(np.complex64)

def make_example(mod, snr_db):
    z = symbols_for(mod, N)
    z *= np.random.uniform(0.90, 1.10)
    z *= np.exp(1j * np.random.uniform(-0.15, 0.15))
    signal_power = np.mean(np.abs(z)**2)
    noise_power = signal_power / (10**(snr_db/10))
    noise = np.sqrt(noise_power/2) * (
        np.random.randn(N) + 1j*np.random.randn(N)
    )
    return z + noise

def build_dataset(per_mod=700, snr_low=0, snr_high=20):
    X, y, snrs = [], [], []
    for label, mod in enumerate(MODS):
        for _ in range(per_mod):
            snr = np.random.uniform(snr_low, snr_high)
            z = make_example(mod, snr)
            X.append(np.stack([z.real, z.imag]).astype(np.float32))
            y.append(label)
            snrs.append(snr)
    return np.stack(X), np.array(y), np.array(snrs)

class IQCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, len(MODS))
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def main():
    X, y, snrs = build_dataset()
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )

    mean = Xtr.mean(axis=(0,2), keepdims=True)
    std = Xtr.std(axis=(0,2), keepdims=True) + 1e-6
    Xtr = (Xtr - mean) / std
    Xte = (Xte - mean) / std

    model = IQCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(Xtr),
                      torch.tensor(ytr, dtype=torch.long)),
        batch_size=128, shuffle=True
    )

    train_acc, val_acc, losses = [], [], []
    Xte_t = torch.tensor(Xte)
    yte_t = torch.tensor(yte, dtype=torch.long)

    for epoch in range(10):
        model.train()
        correct = total = running_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

        model.eval()
        with torch.no_grad():
            val_logits = model(Xte_t)
        train_acc.append(correct/total)
        val_acc.append((val_logits.argmax(1) == yte_t).float().mean().item())
        losses.append(running_loss/total)
        print(f"Epoch {epoch+1:02d}: loss={losses[-1]:.4f}, "
              f"train_acc={train_acc[-1]*100:.1f}%, "
              f"val_acc={val_acc[-1]*100:.1f}%")

    model.eval()
    with torch.no_grad():
        pred = model(Xte_t).argmax(1).numpy()
    test_acc = accuracy_score(yte, pred)
    cm = confusion_matrix(yte, pred)

    # Accuracy vs SNR
    snr_points = [-5, 0, 5, 10, 15, 20]
    snr_acc = []
    for snr in snr_points:
        Xs, ys, _ = build_dataset(
            per_mod=180, snr_low=snr, snr_high=snr
        )
        Xs = (Xs - mean) / std
        with torch.no_grad():
            ps = model(torch.tensor(Xs)).argmax(1).numpy()
        snr_acc.append(accuracy_score(ys, ps))

    # Training curve
    plt.figure(figsize=(8,5))
    plt.plot(range(1,11), np.array(train_acc)*100, marker="o", label="Train")
    plt.plot(range(1,11), np.array(val_acc)*100, marker="s", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("CNN training and validation accuracy")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT/"training_accuracy.png", dpi=180)
    plt.close()

    # Accuracy vs SNR
    plt.figure(figsize=(8,5))
    plt.plot(snr_points, np.array(snr_acc)*100, marker="o")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Classification accuracy (%)")
    plt.title("Modulation classification accuracy vs SNR")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT/"accuracy_vs_snr.png", dpi=180)
    plt.close()

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(7,6))
    ConfusionMatrixDisplay(
        cm, display_labels=MODS
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion matrix — {test_acc*100:.1f}% test accuracy")
    plt.tight_layout()
    plt.savefig(OUT/"confusion_matrix.png", dpi=180)
    plt.close()

    # Example constellations
    fig, axes = plt.subplots(2,2,figsize=(9,7))
    for ax, mod in zip(axes.ravel(), MODS):
        z = make_example(mod, 10)
        ax.scatter(z.real, z.imag, s=12, alpha=0.65)
        ax.set_title(f"{mod} at 10 dB SNR")
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT/"iq_constellations.png", dpi=180)
    plt.close()

    torch.save({
        "model_state_dict": model.state_dict(),
        "mods": MODS,
        "mean": mean,
        "std": std
    }, "iq_modulation_cnn.pth")

    print(f"\nFinal test accuracy: {test_acc*100:.2f}%")
    print("Outputs saved in ./outputs/")

if __name__ == "__main__":
    main()
