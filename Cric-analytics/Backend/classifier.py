# Cric analytics/Cric-analytics/Backend/classifier.py

"""Bowling type (fast / leg / off) from the trained model."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).parent / "models" / "bowling_type.pt"


class Net(nn.Module):
    def __init__(self, state, classes):
        super().__init__()
        size = state["rnn.weight_ih_l0"].shape[0]      # 64 = RNN, 256 = LSTM
        self.rnn = (nn.LSTM if size == 256 else nn.RNN)(51, 64, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, classes))
        self.conv = (nn.Sequential(nn.Conv1d(51, 51, 3, padding=1), nn.ReLU())
                     if "conv.0.weight" in state else None)

    def forward(self, x):
        if self.conv is not None:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        y, _ = self.rnn(x)
        return self.out(y.mean(dim=1))


def _normalise(kp):
    """Same scaling as the training data."""
    hips = kp[[11, 12], :2].mean(axis=0)
    size = max(np.linalg.norm(kp[[5, 6], :2].mean(axis=0) - hips), 1.0)
    out = kp.copy()
    out[:, :2] = (kp[:, :2] - hips) / size
    return out


def predict(seq, release):
    """seq is {frame: 17x3 keypoints}. Returns None if it can't predict."""
    if not WEIGHTS.is_file():
        return None
    start = max(release - 10, 0)
    have = sorted(i for i in seq if start <= i < start + 16)
    if len(have) < 8:
        return None
    data = np.stack([_normalise(seq[i]) for i in have]).reshape(len(have), -1)
    times = [i - start for i in have]
    x = np.stack([np.interp(np.arange(16), times, data[:, c]) for c in range(51)], axis=1)

    # Our own training file; never load a downloaded one this way.
    saved = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = Net(saved["state"], len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor(x[None], dtype=torch.float32)), 1)[0]
    i = int(p.argmax())
    return {"label": str(saved["classes"][i]), "confidence": round(float(p[i]), 2)}