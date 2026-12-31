# Doodle Duel

**Can an AI recognise your doodle? Draw it, watch the guesses update, and see when the model admits it doesn't know.**

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/web/"><strong>PLAY DOODLE DUEL ↗</strong></a>
</p>
<img width="800" height="948" alt="doodle" src="https://github.com/user-attachments/assets/8f391a8d-107b-408a-b855-9f64f0e0900f" />

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" />
  <img src="https://img.shields.io/badge/GitHub%20Pages-222222?logo=github&logoColor=white" />
</p>

## The idea

Doodle Duel turns image classification into a small interactive game. As you draw, the model predicts what it sees. But instead of always forcing a label, it can reject uncertain drawings and respond with an “I don't know.”

The repository contains the data pipeline, model training and evaluation code, and the Gradio prototype. The browser-based game is available through the live demo above.

## How it works

1. **Draw:** the player sketches on a canvas.
2. **Preprocess:** the drawing is cropped, resized while preserving aspect ratio, centred on a 28×28 canvas, and normalised.
3. **Predict:** a CNN produces class probabilities and the top guesses.
4. **Reject when unsure:** the highest known-class probability is compared with a validation-selected confidence threshold.
5. **Play:** the game checks the prediction against the target and records anonymous interaction events; drawings are not saved by the Gradio prototype.

## Model

Two classifiers are implemented and compared:

- **NumPy neural network:** a from-scratch dense network with one ReLU hidden layer, softmax output, cross-entropy loss, L2 regularisation, and mini-batch SGD.
- **CNN (PyTorch):** two convolutional blocks (32 and 64 channels), ReLU and max pooling, followed by dropout and dense layers.

The classifier is trained on 10 known drawing categories: cat, house, tree, fish, car, star, apple, bicycle, clock, and flower. An additional **other** class is built from 15 categories that are not part of the known labels.

Three further categories — airplane, guitar, and snake — are held out from training and used to evaluate the model's ability to reject unfamiliar drawings.

## Data & evaluation

The project uses Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) (Numpy bitmap format).

For each known category, the data is split in order into:
- **4,500** training drawings
- **750** validation drawings
- **750** test drawings

The 15 categories used to form the *other* class contribute 400 drawings each, then follow the same per-class split procedure. The split is reproducible for the *other* class through a fixed random seed.

The validation set is used for model selection and confidence-threshold calibration. The CNN checkpoint with the best validation accuracy is saved, and the rejection threshold is set from the 10th percentile of the maximum known-class confidence on validation examples from known categories. The held-out test set is used for final classification evaluation; the three unseen categories are used to assess rejection of unfamiliar inputs.

The training script reports test accuracy and a confusion matrix, along with the rejection rate for known and unseen drawings and AUROC for separating known from unknown examples. The repository does not hard-code headline metrics, so results should be taken from an actual run rather than assumed.

## Run the Gradio prototype

```bash
pip install -r requirements.txt
python train.py
python app.py
```

Training downloads the required Quick, Draw! bitmap categories, trains the NumPy baseline and CNN, and saves `cnn.pt` and `config.json`. The Gradio app launches with a temporary share link; the host machine must remain running while that link is active.

## Data collection

The Gradio prototype logs anonymous visits and round results to `events.csv`. It records event type, target, prediction, confidence, and correctness; it does **not** save the player's drawings. Use `python stats.py` to inspect the collected event data.

## License & data

Quick, Draw! dataset drawings are provided by Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset project for details.

## Author

**Mariam Elsherbeny** · [GitHub](https://github.com/mariam-elsherbeny) · [LinkedIn](https://www.linkedin.com/in/mariam-el-sherbeny/)
