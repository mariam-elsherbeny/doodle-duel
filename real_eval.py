"""Tests the model on REAL player drawings. In the Sheet: open the "drawings" tab,
File > Download > CSV, save it here as drawings.csv, then run: python real_eval.py"""
import base64
import numpy as np
import pandas as pd
import torch
from data import KNOWN
from model import cnn

cols = ["time", "session", "target", "guess", "conf", "correct", "model", "extra", "px"]
d = pd.read_csv("drawings.csv", header=None, names=cols).drop_duplicates("px")
d = d[d.target.isin(KNOWN) & (d.px.str.len() == 1048)]
X = np.stack([np.frombuffer(base64.b64decode(p), np.uint8) for p in d.px]).astype(np.float32) / 255
y = d.target.map(KNOWN.index).to_numpy()
print("real drawings:", len(X))

model = cnn(len(KNOWN) + 1)
model.load_state_dict(torch.load("cnn.pt"))
model.eval()
with torch.no_grad():
    p = model(torch.from_numpy(X).view(-1, 1, 28, 28)).softmax(1)[:, :len(KNOWN)].numpy()
print("top-1 accuracy on real drawings:", (p.argmax(1) == y).mean())
print("top-3 accuracy on real drawings:", np.mean([t in np.argsort(-r)[:3] for r, t in zip(p, y)]))
print(pd.DataFrame({"target": d.target.to_numpy(), "ok": p.argmax(1) == y}).groupby("target").ok.agg(["count", "mean"]))
np.savez("real.npz", X=X, y=y)  # reviewed, labelled drawings for evaluation or fine-tuning
print("saved real.npz (review it before training on it)")
