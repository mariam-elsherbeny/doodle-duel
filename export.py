"""Turns the trained model into web/model.js so the browser can run it."""
import base64
import json
import torch
from data import KNOWN

state = torch.load("cnn.pt", map_location="cpu")
weights = {k: {"shape": list(v.shape),
               "data": base64.b64encode(v.numpy().astype("<f4").tobytes()).decode()}
           for k, v in state.items()}
model = {"labels": KNOWN, "threshold": json.load(open("config.json"))["threshold"],
         "weights": weights}
open("web/model.js", "w").write("const MODEL = " + json.dumps(model) + ";")
print("wrote web/model.js")
