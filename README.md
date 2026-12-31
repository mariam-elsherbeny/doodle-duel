# Doodle Duel

<p align="center">
  <strong>Draw it. Make the AI guess it.</strong><br/>
  A doodling game that turns image classification into a playful challenge — including the moments when the model isn't confident enough to guess.
</p>

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/web/"><strong>Play Doodle Duel</strong></a>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/9048d506-96f5-40a6-ae14-732fa369b1b8" alt="Doodle Duel home screen" width="680" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" alt="JavaScript" />
  <img src="https://img.shields.io/badge/GitHub_Pages-222222?logo=github&logoColor=white" alt="GitHub Pages" />
</p>

---

## Overview

Doodle Duel is a browser-based drawing game that evaluates how well image classifiers recognise quick, hand-drawn sketches. The model updates its predictions as a player draws and can abstain when confidence is low.

The playable interface is hosted separately. This repository contains the dataset pipeline, model implementations, training, and evaluation code.

## Prediction pipeline

1. The player draws the assigned prompt on the browser canvas.
2. The sketch is cropped, resized while preserving aspect ratio, centred on a 28×28 canvas, and normalised.
3. The CNN predicts the drawing and returns class probabilities.
4. A validation-calibrated confidence threshold determines whether the model should return a prediction or abstain.
5. The game checks the prediction against the target. Anonymous interaction events are logged; drawings are not stored.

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

## Training pipeline

The pipeline downloads the required Quick, Draw! bitmap categories, trains both classifiers, and saves the CNN checkpoint (`cnn.pt`) and model configuration (`config.json`).

## Dataset credit

Quick, Draw! dataset drawings are provided by Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset project for details.

---

<p align="center">
  **Built by [Mariam Elsherbeny](https://github.com/mariam-elsherbeny)** ·
  <a href="https://www.linkedin.com/in/mariam-el-sherbeny/">LinkedIn</a>
</p>
