import csv
import json
import os
import random
import time
import uuid
import gradio as gr
import numpy as np
import torch
from PIL import Image
from data import KNOWN
from model import cnn

model = cnn(len(KNOWN) + 1)
model.load_state_dict(torch.load("cnn.pt"))
model.eval()
THRESHOLD = json.load(open("config.json"))["threshold"]
SECONDS = 20


def preprocess(img):
    """White strokes on black, cropped and centred like Quick, Draw! bitmaps."""
    if img is None:  # empty or cleared canvas
        return None
    im = Image.fromarray(img).convert("RGBA")
    white = Image.new("RGBA", im.size, "white")
    g = 255 - np.array(Image.alpha_composite(white, im).convert("L"))
    ys, xs = np.nonzero(g > 30)
    if len(ys) == 0:
        return None
    crop = Image.fromarray(g[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    scale = 26 / max(crop.size)
    crop = crop.resize([max(1, round(s * scale)) for s in crop.size], Image.LANCZOS)
    out = Image.new("L", (28, 28))
    out.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    a = np.array(out, np.float32)
    return a / max(a.max(), 1)


FIELDS = ["time", "session", "event", "target", "guess", "confidence", "correct"]


def log(session, event, target="", guess="", confidence="", correct=""):
    """Anonymous traffic and results. Drawings are not saved."""
    new = not os.path.exists("events.csv")
    with open("events.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), session, event,
                    target, guess, confidence, correct])


def read(drawing):
    """Returns (scores, best word or None if unsure, confidence)."""
    a = None if drawing is None else preprocess(drawing.get("composite"))
    if a is None:
        return None, None, 0
    with torch.no_grad():
        p = model(torch.from_numpy(a)[None, None]).softmax(1)[0].tolist()
    scores = dict(zip(KNOWN, p))
    top = max(scores, key=scores.get)
    return scores, top if scores[top] >= THRESHOLD else None, scores[top]


def guess(drawing, game, session):
    scores, word, conf = read(drawing)
    if scores is None:
        return None, "### Start drawing!", game
    if word is None:
        return None, "### 🤷 I don't know what that is...", game
    msg = f"### I think it's a **{word}**!"
    if game:
        target, start = game
        left = SECONDS - (time.time() - start)
        if left < 0:
            msg += " ⏰ Time's up. Press Done."
        elif word == target:
            msg += f" 🎉 You win with {left:.0f}s left!"
            log(session, "round", target, word, round(conf, 3), 1)
            game = None
    return scores, msg, game


def done(drawing, game, session):
    scores, word, conf = read(drawing)
    if not game or scores is None:
        return "### Press New round and draw first.", game
    target = game[0]
    log(session, "round", target, word or "idk", round(conf, 3), int(word == target))
    return f"### Saved! It was **{target}**. I said **{word or 'idk'}**.", None


def new_round():
    word = random.choice(KNOWN)
    return (word, time.time()), f"## ✏️ Draw a **{word}** in {SECONDS} seconds!", None, None, ""


def visit():
    session = uuid.uuid4().hex[:8]
    log(session, "visit")
    return session


BUTTER, INK = "#FFF1A8", "#3B2F13"
theme = gr.themes.Soft(primary_hue="yellow", font=gr.themes.GoogleFont("Fredoka")).set(
    body_background_fill=BUTTER, body_background_fill_dark=BUTTER,
    body_text_color=INK, body_text_color_dark=INK,
    block_background_fill="#FFFDF0", block_background_fill_dark="#FFFDF0",
    button_primary_background_fill="#F2C94C", button_primary_text_color=INK,
    button_secondary_background_fill="#FFFDF0", button_secondary_text_color=INK,
)
CSS = """
.gradio-container {max-width: 760px !important; margin: auto !important}
h1 {text-align: center; font-size: 2.8rem !important}
.block, button {border-radius: 20px !important}
"""

with gr.Blocks(title="Doodle Duel") as demo:
    gr.Markdown("# 🧈 Doodle Duel\nCan you make the AI guess it? "
                "*We save anonymous guesses and results, not your drawings.*")
    game, session = gr.State(None), gr.State("")
    task = gr.Markdown("## Press New round to play")
    with gr.Row():
        new = gr.Button("🎲 New round", variant="primary")
        finish = gr.Button("✅ Done")
    pad = gr.Sketchpad(type="numpy", label="Draw here",
                       brush=gr.Brush(default_size=8, colors=["#000000"]))
    verdict = gr.Markdown()
    top3 = gr.Label(num_top_classes=3, label="Guesses")
    new.click(new_round, None, [game, task, pad, top3, verdict])
    finish.click(done, [pad, game, session], [verdict, game])
    pad.change(guess, [pad, game, session], [top3, verdict, game])
    demo.load(visit, None, session)

if __name__ == "__main__":
    demo.launch(share=True, theme=theme, css=CSS)
