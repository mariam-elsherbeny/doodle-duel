import json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
import nn
from data import KNOWN, UNKNOWN, load, splits
from model import cnn

torch.manual_seed(0)
(X, y), (Xv, yv), (Xt, yt) = splits()
K = len(KNOWN)  # class number K means "other"

print("--- NumPy network (baseline) ---")
p = nn.train(nn.init(784, 128, K + 1), X, y, Xv, yv, epochs=10)
print("test acc:", nn.accuracy(p, Xt, yt))


def tensor(a):
    return torch.from_numpy(a).view(-1, 1, 28, 28)


def probs(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b).softmax(1) for b in tensor(x).split(512)]).numpy()


print("--- CNN ---")
model = cnn(K + 1)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
Xtr, ytr, best = tensor(X), torch.from_numpy(y), 0
for epoch in range(1, 7):
    model.train()
    for idx in torch.randperm(len(X)).split(64):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
    acc = (probs(model, Xv).argmax(1) == yv).mean()
    print(f"epoch {epoch}  val_acc {acc:.4f}")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), "cnn.pt")

model.load_state_dict(torch.load("cnn.pt"))
test = probs(model, Xt)
print("test acc:", (test.argmax(1) == yt).mean())
print(KNOWN + ["other"])
print(confusion_matrix(yt, test.argmax(1)))

# "I don't know": score = probability of the best KNOWN class
threshold = float(np.quantile(probs(model, Xv[yv < K])[:, :K].max(1), 0.10))
known = test[yt < K][:, :K].max(1)
unknown = probs(model, np.concatenate([load(n, 1000) for n in UNKNOWN]))[:, :K].max(1)
print("threshold:", threshold)
print("known drawings wrongly rejected:", (known < threshold).mean())
print("never-seen drawings rejected:", (unknown < threshold).mean())
print("AUROC:", roc_auc_score(np.r_[np.ones(len(known)), np.zeros(len(unknown))],
                              np.r_[known, unknown]))
json.dump({"threshold": threshold}, open("config.json", "w"))
