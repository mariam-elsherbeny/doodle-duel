# Doodle Duel

Doodle Duel is an interactive drawing game that tests image classification on hand-drawn sketches. As a player draws, the model updates its predictions and can abstain when its confidence is too low.

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/web/"><strong>Live Demo</strong></a>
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

## Project overview

The browser game provides the player experience. This repository contains the machine-learning pipeline: data preparation, model training, and evaluation.

The prediction flow:
1. Crop the drawing and resize it while preserving its aspect ratio.
2. Centre it on a 28 × 28 canvas and normalise pixel values.
3. Run inference with the CNN and obtain class probabilities.
4. Apply a confidence threshold calibrated on validation data.
5. Return the predicted class or abstain when confidence is insufficient.

The game compares predictions with the target prompt. Anonymous interaction events are logged; drawings are not stored.

## Models

Two classifiers are implemented as a baseline comparison.

| Model | Architecture |
|---|---|
| Neural network baseline | NumPy implementation with one ReLU hidden layer, softmax output, cross-entropy loss, L2 regularisation, and mini-batch SGD |
| Convolutional neural network | PyTorch implementation with two convolutional blocks (32 and 64 channels), ReLU, max pooling, dropout, and fully connected layers |

The classifiers recognise 10 known categories: cat, house, tree, fish, car, star, apple, bicycle, clock, and flower.

An additional **other** class is built from 15 categories. Airplane, guitar, and snake are excluded from training and reserved as unseen categories for evaluating the model's ability to reject unfamiliar inputs.

## Dataset and evaluation

The project uses Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), in NumPy bitmap format.

For each known category, the dataset is divided in order into:
- 4,500 training examples
- 750 validation examples
- 750 test examples

Each of the 15 categories used to form the **other** class contributes 400 examples and follows the same split procedure. A fixed random seed makes the **other**-class split reproducible.

Validation data is used for model selection and confidence-threshold calibration. The CNN checkpoint with the highest validation accuracy is retained. The rejection threshold is set to the 10th percentile of maximum known-class confidence on validation examples from known categories.

Final classification performance is measured on the held-out test set. The three unseen categories are used to assess rejection of unfamiliar inputs. The evaluation script reports:
- Test accuracy and confusion matrix
- Known-class and unknown-class rejection rates
- AUROC for distinguishing known from unknown examples

Metrics are intentionally not stated in this README; they should be taken from an actual evaluation run.

## Training outputs

The training pipeline downloads the required Quick, Draw! bitmap categories, trains both classifiers, and saves the CNN checkpoint as `cnn.pt` and its configuration as `config.json`.

## Dataset attribution

Quick, Draw! dataset drawings are provided by Google under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).

---

<p align="center">
  <a href="https://github.com/mariam-elsherbeny">Mariam Elsherbeny</a>
  · <a href="https://www.linkedin.com/in/mariam-el-sherbeny/">LinkedIn</a>
</p>
