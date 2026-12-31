# Doodle Duel

<p align="center">
  <strong>Draw it. Make the AI guess it.</strong><br/>
  A doodling game that turns image classification into a playful challenge — including the moments when the model isn't confident enough to guess.
</p>

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/web/"><strong>▶ PLAY DOODLE DUEL</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/mariam-elsherbeny/doodle-duel">Explore the project</a>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/8f391a8d-107b-408a-b855-9f64f0e0900f" alt="Doodle Duel home screen" width="680" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white" alt="Gradio" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" alt="JavaScript" />
  <img src="https://img.shields.io/badge/GitHub_Pages-222222?logo=github&logoColor=white" alt="GitHub Pages" />
</p>

---

## The idea

Can a model recognise a quick, messy doodle? Doodle Duel makes that question a game. Players sketch while the AI updates its guesses — and, when confidence is low, it can choose **not** to guess.

The browser game is the playable experience; this repository contains the dataset pipeline, model training and evaluation code, and the Gradio prototype.

## How a round works

1. **Draw** a prompt on the canvas.
2. **Preprocess** the sketch: crop, resize while preserving aspect ratio, centre it on a 28×28 canvas, and normalise.
3. **Predict** with the CNN and show the leading class probabilities.
4. **Handle uncertainty:** compare the highest known-class probability with a confidence threshold selected on validation data.
5. **Play:** check the prediction against the target and log anonymous interaction events. The Gradio prototype does not save drawings.

## Models

Two classifiers are implemented and compared:

| Model | Implementation |
|---|---|
| Neural network baseline | NumPy, from scratch: one ReLU hidden layer, softmax output, cross-entropy, L2 regularisation, and mini-batch SGD |
| Convolutional neural network | PyTorch: two convolutional blocks (32 and 64 channels), ReLU, max pooling, dropout, and dense layers |

The models cover 10 known categories: **cat, house, tree, fish, car, star, apple, bicycle, clock, and flower**.

An **other** class is formed from 15 additional categories. Three more categories — **airplane, guitar, and snake** — are held out from training to evaluate rejection of unfamiliar drawings.

## Data & evaluation

The project uses Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) in Numpy bitmap format.

For each known category, the data is split in order into:

- 4,500 training drawings
- 750 validation drawings
- 750 test drawings

The 15 categories used for the *other* class contribute 400 drawings each, then follow the same per-class split procedure. The split for the *other* class is reproducible through a fixed random seed.

**Validation is kept for model selection and threshold calibration.** The CNN checkpoint with the best validation accuracy is saved. The rejection threshold is set using the 10th percentile of maximum known-class confidence on validation examples from known categories.

The held-out test set is used for final classification evaluation, while the three unseen categories assess rejection of unfamiliar inputs. The training script reports test accuracy, a confusion matrix, known/unknown rejection rates, and AUROC for separating known from unknown examples. No headline metrics are hard-coded here; results should come from an actual run.

## Anonymous interaction data

The Gradio prototype logs visits and round results to `events.csv`. Logged fields include event type, target, prediction, confidence, and correctness. **Player drawings are not stored.** Run `python stats.py` to inspect the collected events.

## Gradio prototype

To run the training pipeline and prototype locally:

```bash
pip install -r requirements.txt
python train.py
python app.py
```

Training downloads the required Quick, Draw! bitmap categories, trains the NumPy baseline and CNN, and saves `cnn.pt` and `config.json`. The Gradio app launches with a temporary share link; the host machine must remain running while that link is active.

## Dataset credit

Quick, Draw! dataset drawings are provided by Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset project for details.

---

<p align="center">
  **Built by [Mariam Elsherbeny](https://github.com/mariam-elsherbeny)** ·
  <a href="https://www.linkedin.com/in/mariam-el-sherbeny/">LinkedIn</a>
</p>
