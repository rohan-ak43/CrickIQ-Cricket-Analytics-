"""Train RNN, LSTM and CNN-LSTM on bowler_dataset.npz (run from ML/).

python train.py           3 classes: fast, leg, off
python train.py --six     all 6 classes
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn


class Recurrent(nn.Module):
    def __init__(self, cell, classes):
        super().__init__()
        self.rnn = cell(51, 64, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, classes))

    def forward(self, x):
        y, _ = self.rnn(x)
        return self.out(y.mean(dim=1))


class CNNLSTM(Recurrent):
    def __init__(self, classes):
        super().__init__(nn.LSTM, classes)
        self.conv = nn.Sequential(nn.Conv1d(51, 51, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return super().forward(self.conv(x.transpose(1, 2)).transpose(1, 2))


def split(y, groups):
    """Train/validation/test with no source group shared between them."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    parts = [test for _, test in folds.split(y, y, groups)]
    test, val = parts[0], parts[1]
    train = np.concatenate(parts[2:])
    assert not set(groups[train]) & set(groups[test])
    assert not set(groups[val]) & set(groups[test])
    assert not set(groups[train]) & set(groups[val])
    return train, val, test


def train(model, X, y, tr, va, epochs=80):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        for batch in torch.as_tensor(np.random.permutation(tr)).split(32):
            opt.zero_grad()
            loss_fn(model(X[batch]), y[batch]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(X[va]).argmax(1)
        score = f1_score(y[va], pred, average="macro")
        if score > best:
            best, state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--six", action="store_true")
    six = ap.parse_args().six
    data = np.load("bowler_dataset.npz")
    labels = data["y"] if six else np.array([s.split("_")[0] for s in data["y"]])
    groups = data["source"]
    if any(g == "" for g in groups):
        raise SystemExit("Empty source_video: run group_mirrors.py, then rebuild.")
    names, y = np.unique(labels, return_inverse=True)
    X = torch.tensor(data["X"], dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    tr, va, te = split(y.numpy(), groups)
    print(f"train {len(tr)}, validation {len(va)}, test {len(te)}")

    Path("logs").mkdir(exist_ok=True)
    report = [f"classes: {list(names)}", f"train {len(tr)}, val {len(va)}, test {len(te)}"]
    for name, make in [("RNN", lambda: Recurrent(nn.RNN, len(names))),
                       ("LSTM", lambda: Recurrent(nn.LSTM, len(names))),
                       ("CNN-LSTM", lambda: CNNLSTM(len(names)))]:
        torch.manual_seed(42)
        np.random.seed(42)
        model = make()
        val_f1 = train(model, X, y, tr, va)
        with torch.no_grad():
            pred = model(X[te]).argmax(1)
        ids = list(range(len(names)))
        report += [f"\n=== {name} (validation F1 {val_f1:.3f}) ===",
                   classification_report(y[te], pred, labels=ids,
                                         target_names=list(names), zero_division=0),
                   "confusion matrix (rows = true):",
                   str(confusion_matrix(y[te], pred, labels=ids))]
        torch.save({"state": model.state_dict(), "classes": list(names)},
                   f"logs/{name}.pt")
    text = "\n".join(report)
    print(text)
    Path("logs/results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()