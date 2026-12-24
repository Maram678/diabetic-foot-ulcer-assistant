# Rafiqi: a patient-support assistant for diabetic foot care

Rafiqi is a Flask web app in which a patient can chat in Arabic with a language-model assistant about diabetic foot care and upload a foot photo that a Keras EfficientNet classifier labels as ulcer or healthy skin. It was delivered as a freelance prototype; this repository is the cleaned-up app together with my own training code for the classifier.

> **Medical disclaimer.** This is an educational prototype. It is not a diagnostic device, it has not been clinically validated, and neither the image classifier nor the language model has been evaluated on real patients. The language model can be wrong and can sound confident when it is. Nothing the app says replaces an examination by a doctor.

## Problem

Foot ulcers are a common and serious complication of diabetes, and they are easier to treat when noticed early. Patients look after their feet at home between appointments, often without anyone to ask. The prototype explores whether a chat assistant that answers foot-care questions, encourages daily checks and gives a first automated look at a photo could support them, while always pointing back to the doctor.

## Where it is useful

- As a demonstration of combining an image classifier with a language-model chat in one small web app.
- As a starting point for a patient-education tool, after proper clinical evaluation.
- It is not suitable for triage, diagnosis or any decision about treatment.

## Key features

- Arabic, right-to-left chat page. The interface, the assistant's instructions and its fixed replies are in Arabic because the assistant serves Arabic-speaking patients. Code, comments and documentation are in English, and all Arabic text sits in one module ([`messages_ar.py`](src/rafiqi/messages_ar.py)) with English notes.
- Chat through the OpenRouter API with a system prompt for supportive, cautious foot-care guidance. The conversation history is kept in the browser and sent with each message.
- A keyword rule that recognises when a patient wants to send a photo and answers with instructions for the upload button, without calling the language model.
- Photo upload: the image is checked and classified in memory by a Keras EfficientNet model, and (optionally) described in text by a vision model through OpenRouter.
- Training code for an EfficientNetB0 ulcer classifier with a stratified train/validation/test split, test-set evaluation and Grad-CAM boxes.
- Tests that run without TensorFlow and without network access.

## How it works

```mermaid
flowchart LR
    U["Browser page"] -->|"message + history"| C["POST /chat"]
    U -->|"foot photo"| P["POST /predict"]
    C --> K{"Photo request?"}
    K -->|yes| R["Fixed Arabic reply:<br/>use the camera button"]
    K -->|no| L["OpenRouter<br/>chat model"]
    P --> V["Check and decode<br/>in memory"]
    V --> E["EfficientNet classifier:<br/>ulcer probability"]
    V --> G["OpenRouter vision model:<br/>written description"]
    E --> J["JSON result"]
    G --> J
```

**Routes** (unchanged from the delivered app):

| Route | Input | Output |
|---|---|---|
| `GET /` | | The chat page |
| `POST /chat` | JSON `{"message": "...", "context": [{"role": "user", "content": "..."}, ...]}` | `{"response": "..."}`; failures of the language model come back as a readable Arabic reply in the same field |
| `POST /predict` | multipart form with an `image` file | `{"confidence": 0.93, "label": "ulcer", "severity": "...", "detailed_analysis": "..."}` or `{"error": "..."}` |

**How the model output becomes a label.** The app expects a classifier that returns two probabilities in the order `Abnormal(Ulcer)`, `Normal(Healthy skin)`. This is the alphabetical order of the dataset's class folders, which is the label order Keras assigns. The app reads the first value as the ulcer probability and returns it as `confidence`; `label` is `ulcer` above 0.5 and `healthy` otherwise, the same threshold the page uses. The training code refuses to run if the class folders would produce any other order. The `severity` text is kept from the delivered app: it bands the same probability (below 0.3, 0.6, 0.8, and above). It expresses how confident the classifier is that an ulcer is present, not how severe a wound is.

**App settings** (environment variables, see [`.env.example`](.env.example)). Model ids and generation settings default to the values of the delivered app; the limits and the `VISION_ANALYSIS` switch are new:

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | none | Required for chat and for the written photo description |
| `CHAT_MODEL` | `google/gemini-2.0-flash-exp:free` | Model id for chat |
| `VISION_MODEL` | `google/gemini-pro-vision` | Model id for the photo description |
| `MAX_TOKENS` / `TEMPERATURE` / `TOP_P` | 800 / 0.7 / 0.9 | Chat generation settings |
| `OPENROUTER_TIMEOUT` | 30 | Seconds before a request is abandoned |
| `MODEL_PATH` | `models/dfu_classifier.h5` | Keras classifier file (not included) |
| `VISION_ANALYSIS` | `true` | `false` keeps photos on the server and skips the written description |
| `MAX_UPLOAD_MB` / `MAX_IMAGE_PIXELS` | 8 / 40,000,000 | Upload limits |
| `MAX_MESSAGE_CHARS` / `MAX_CONTEXT_MESSAGES` | 4000 / 20 | Chat limits |

The two default model ids are the ones the delivered app used. OpenRouter retires models from time to time, and the ids were not checked against the live API while preparing this repository, so set current ones if requests fail.

**Training settings** ([`configs/default.yaml`](configs/default.yaml)):

| Setting | Value |
|---|---|
| Backbone | EfficientNetB0, ImageNet weights, all layers trainable |
| Head | Global average pooling, batch normalisation, dropout 0.4, 2-way softmax |
| Input | 224 x 224 RGB, pixel values 0-255 (the network rescales internally) |
| Augmentation (training only) | Rotation 0.15, translation 0.1, flip, Gaussian noise 0.09, contrast 0.1 |
| Optimiser / loss | Adam, learning rate 1e-3 / sparse categorical cross-entropy |
| Batch size / epoch limit | 32 / 200 |
| Callbacks | Reduce learning rate x0.1 after 3 epochs without improvement; stop after 8 and restore the best weights; save the best model by validation accuracy |
| Split | 70 / 15 / 15 train / validation / test, stratified, seed 0 |

### Privacy

- Uploaded photos are decoded and classified in memory. The app does not write them to disk, and it does not log photos or chat text. The file name sent by the browser is ignored.
- With the default settings the photo is sent to OpenRouter, and through it to the provider of the vision model, to obtain the written description. Chat messages and history go the same way. Their data-retention terms apply. The photo is re-encoded as JPEG first, which removes EXIF metadata such as location. Set `VISION_ANALYSIS=false` to keep photos on your server.
- The conversation history lives only in the open browser page; the server keeps no record of it.
- The page loads its stylesheet, icons, font and Markdown library from public CDNs.
- There is no consent step and no user accounts. Do not use the prototype with real patient data without a legal basis and the patient's consent.

## Dataset

The training code expects the Kaggle dataset `laithjj/diabetic-foot-ulcer-dfu` ("Diabetic Foot Ulcer (DFU)"). According to the log of the original run it holds 1,055 labelled patch images in two classes, `Abnormal(Ulcer)` and `Normal(Healthy skin)`; the log does not print the number per class. The patches are crops taken from larger foot photos. The dataset also contains a folder of unlabelled test photos and the original full-size photos.

The dataset is not included. Download it from Kaggle, read its page for the origin, licence and citation requirements, and arrange it like this:

```
data/DFU/
├── Patches/
│   ├── Abnormal(Ulcer)/
│   └── Normal(Healthy skin)/
└── TestSet/               # unlabelled photos, used only by the notebook for a visual check
```

## Results

**No test-set result exists yet for any model in this project.**

*The classifier in the delivered app.* The model file is not in this repository, and no training log or evaluation record for it was available when the repository was prepared. No accuracy is claimed for it.

*The EfficientNetB0 notebook.* The numbers below come from the log of the original Kaggle run, made before the corrections listed further down. That run split the 1,055 patches at random into 844 for training and 211 for validation, and early stopping ended it after 27 of 200 epochs.

| Epoch | Training accuracy | Validation accuracy (211 patches) |
|---|---|---|
| 1 | 0.9336 | 0.6919 |
| 2 | 0.9704 | 0.5687 |
| 4 | 0.9822 | 0.7867 |
| 8 | 0.9964 | 0.8531 |
| 11 | 0.9917 | 0.9431 |
| 12 | 0.9905 | 0.9810 |
| 14 | 0.9917 | 0.9953 |
| 19 (highest) | 0.9953 | 1.0000 |
| 27 (last) | 0.9941 | 0.9905 |

From epoch 12 to epoch 27 the validation accuracy stayed between 0.9810 and 1.0000. These figures need care:

- The validation set is small, and it was also used to decide when to stop, so it is not an independent test.
- The split was made at patch level. Patches cut from the same photo can sit on both sides of it, which makes validation accuracy optimistic.
- The best weights were not restored, so the model left at the end of the run was the one from epoch 27.
- The notebook also printed accuracy, precision, recall and F1 of 1.00, but it computed them on the 844 training patches. They say nothing about new images and are left out of the table.

The corrected code in this repository has not been run: no training was done while preparing it. To produce held-out results:

```bash
python -m rafiqi.training.train --config configs/default.yaml
python -m rafiqi.training.evaluate --config configs/default.yaml   # writes outputs/metrics_test.json
```

## Getting started

Python 3.10 or 3.11 is needed to run the app or the training code, because they target the Keras 2 releases of TensorFlow: 2.12 to 2.15 for the app (the delivered app's environment pinned 2.12.0) and 2.13 to 2.15 for training. Training needs 2.13 or later because Keras 2.10 to 2.12 cannot save a full EfficientNet model; the training script checks this before it starts. The tests do not need TensorFlow and also run on newer Python versions.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # app code and tests, no TensorFlow
pip install -e ".[model]"          # adds TensorFlow, to classify photos in the app
pip install -e ".[train]"          # adds what training, evaluation and Grad-CAM need (TensorFlow 2.13+)
```

### Run the app

```bash
cp .env.example .env               # then put your OpenRouter key in .env
python -m rafiqi.app               # http://127.0.0.1:10000
```

The trained model is not included (see "Results" and "Source"). Without a model file the chat still works and a photo upload returns a handled error. To enable uploads, train a model as shown below or supply your own Keras model that takes 224 x 224 RGB images with values 0-255 and returns two probabilities in the order ulcer, healthy; then point `MODEL_PATH` at it.

For deployment the repository keeps the delivered setup: `gunicorn "rafiqi.app:create_app()"` (see `Procfile` and `gunicorn.conf.py`), with the dependencies in `requirements.txt`.

To show a local demo to someone outside your network, a tunnelling tool such as ngrok can expose the local port (`ngrok http 10000`), using your own ngrok token configured outside this repository. The app itself does not use ngrok. Keep in mind that the page has no login and spends your API quota.

### Train, evaluate, explain, predict

```bash
python -m rafiqi.training.train --config configs/default.yaml      # outputs/dfu_classifier.h5, split.json, history.json
python -m rafiqi.training.evaluate --config configs/default.yaml   # metrics and confusion matrix on the test split
python -m rafiqi.training.gradcam --config configs/default.yaml    # outputs/gradcam.png for a test image
python -m rafiqi.predict foot.jpg --model outputs/dfu_classifier.h5

MODEL_PATH=outputs/dfu_classifier.h5 python -m rafiqi.app           # serve the model you trained
```

A GPU is recommended for training; an epoch took about 9 seconds on the Kaggle GPU in the original log.

### Tests

```bash
pytest
ruff check .
```

The tests cover image preprocessing, the mapping from model output to label, the photo-request detector, the OpenRouter client (with a fake HTTP call), every route (with fakes for the classifier and the language model), configuration, and the TensorFlow-free parts of the training code: file listing, the split, metrics and the heatmap helpers. Building the model, the `tf.data` pipeline, training, loading a real model file and the Grad-CAM gradient step need TensorFlow and are not covered.

## Project structure

```
├── README.md
├── pyproject.toml
├── requirements.txt            # runtime dependencies for deployment
├── Procfile, gunicorn.conf.py  # production server, as delivered
├── .env.example
├── configs/default.yaml        # training settings
├── src/rafiqi/
│   ├── app.py                  # Flask app factory and routes
│   ├── config.py               # settings from environment variables
│   ├── chat.py                 # photo-request detector, reply logic
│   ├── llm.py                  # OpenRouter client
│   ├── classifier.py           # upload checks, preprocessing, lazy model loading, labels
│   ├── messages_ar.py          # all Arabic text, with English notes
│   ├── predict.py              # classify one image from the command line
│   ├── templates/index.html    # the chat page, unchanged from the delivered app
│   └── training/
│       ├── data.py             # file listing, stratified split, tf.data pipeline
│       ├── model.py            # EfficientNetB0 with built-in augmentation
│       ├── train.py
│       ├── evaluate.py
│       ├── gradcam.py
│       └── utils.py
├── tests/
└── notebooks/dfuc_efficientnet.ipynb   # cleaned copy of the Kaggle notebook
```

## Changes from the original notebook

The architecture, augmentation, image size, batch size, optimiser, learning rate, epoch limit, dropout and early-stopping patience are those of the original notebook. The following were changed because they were bugs or methodology flaws.

| Original | Now | Why |
|---|---|---|
| Random 80/20 split into training and validation; accuracy, precision, recall, F1 and the confusion matrix computed on the training set | Stratified 70/15/15 train/validation/test split, saved to `outputs/split.json`; all metrics computed on the test split | Metrics on training data do not measure generalisation, and a validation set used for early stopping is not an independent test |
| `Dense(2, activation="sigmoid")` with sparse categorical cross-entropy | `softmax` | The loss expects one probability distribution over the classes; two independent sigmoids do not sum to 1, and the app reads the first output as a probability |
| `ReduceLROnPlateau` and `EarlyStopping` both with patience 8, best weights not restored | Learning-rate patience 3, stopping patience 8, `restore_best_weights=True`; equal values are rejected | With equal patience the learning rate is first reduced in the epoch in which training stops, so the reduction never takes effect |
| Seeds set after the model was built, and set again to a different value before Grad-CAM | One helper seeds Python, NumPy and TensorFlow before datasets and model are created; the split uses the same seed | Reproducibility |
| Model never saved (the save cell was empty) | The best model by validation accuracy is saved | The model could not be reused or evaluated later |
| `cache()` applied after shuffling and batching | Decoded images are cached, then shuffled each epoch, then batched | Caching the batched dataset freezes the batch composition and order after the first epoch |
| Grad-CAM and single-image prediction run on hard-coded files, one of them a training patch | Both default to an ulcer image of the held-out test split; an all-zero heatmap no longer divides by zero | An explanation shown on a training image says little about new images |
| Class order taken from whatever folders exist | Training stops unless the folders are exactly the two expected classes | The app depends on output column 0 being the ulcer class |

Also: Arabic comments were translated, duplicate imports and unused ones (`ResNet50`, `pandas`) removed, hard-coded Kaggle paths moved into the config, and the seaborn heatmap replaced by plain matplotlib. Predictions on the dataset's unlabelled test photos remain in the notebook as a visual check only.

### Changes from the delivered app

- The classifier was loaded at import time from a hard-coded file name. It is now loaded on first use from `MODEL_PATH`, and a missing file gives a handled error instead of preventing the app from starting.
- Uploads are validated by content (format allow-list, size and pixel limits) before use. Images with transparency or a palette, which made the delivered app fail while re-encoding, are converted first.
- `/predict` did not check the API key and sent the request anyway. Both routes now return a handled response when the key is missing or still the placeholder.
- All OpenRouter calls go through one client with a timeout and distinct handling of timeouts, connection errors, API errors and malformed replies. The photo is sent in the `{"image_url": {"url": ...}}` form that the OpenRouter documentation describes; the delivered app passed a bare string. No request was sent to the live API while preparing this repository.
- Model ids, generation settings, timeout and request headers are environment settings with the original defaults.
- The delivered app printed complete requests and replies, including patient messages, to the console. Logging now records model, status and error type only.
- Conversation history supplied by the browser is limited to `user` and `assistant` messages and to the last 20, so a visitor cannot inject a `system` message.
- Errors return HTTP 400, 413, 500, 502 or 503 instead of 200. The JSON bodies are unchanged, so the page behaves as before. `/predict` gained a `label` field and no longer returns the upstream error body.
- `requirements.txt` listed 185 pinned packages from a whole environment, most of them unrelated to the app (chatbot frameworks, messaging SDKs, database drivers), and lacked gunicorn and gevent, which the `Procfile` and `gunicorn.conf.py` require. It now lists the eight packages the app uses.
- The built-in server binds to 127.0.0.1 by default and never runs in debug mode.

The page template is byte-for-byte the delivered one, including its Arabic comments.

## Limitations

- **Not validated.** See the disclaimer. There is no test-set result for any model here, and no evaluation of the language model's answers.
- **The delivered classifier is undocumented.** Its training run and accuracy cannot be verified from the material available.
- **Patches versus photos.** The classifier is trained on close-up skin patches, while patients upload whole-foot photos taken with a phone. How well it transfers is unknown; the original notebook tried a single full photo.
- **Possible leakage in the split.** Patches from one photo may fall into different subsets. The corrected split is stratified but still made per patch, because the file names seen in the notebook (plain numbers) do not appear to identify the source photo. This has not been checked against the dataset itself.
- **Small, single-source dataset.** About a thousand patches cannot represent the range of skin tones, lighting, cameras and wound types.
- **Unstable early training.** In the original log the validation loss reached 4.14 while training accuracy was 0.97, which is typical of fine-tuning every layer at a learning rate of 1e-3 from the first epoch.
- **"Severity" is not severity.** The field, and the wording on the page, grade the classifier's confidence. They should be reworded before any real use.
- **The language model can be wrong.** The photo prompt asks a general vision model to act as a specialist, and its description is shown to the patient without checks.
- **Front end.** The page renders the assistant's Markdown as HTML without sanitising it, and there is no login or rate limiting. The front end was outside the scope of this clean-up.
- **Arabic keyword rule.** The photo-request detector matches Arabic substrings only; requests in other languages, or phrased differently, go to the language model.
- **Small inconsistencies kept from the original.** Training resizes with TensorFlow (bilinear) and the app with Pillow (bicubic); the Gaussian-noise augmentation has a standard deviation of 0.09 on a 0-255 scale and so has almost no effect.
- **Not re-run.** The refactored training code and the gunicorn configuration have not been executed.

## Next steps

- Train with the corrected pipeline and report test-set metrics, including recall on the ulcer class.
- Split by source photo if a patch-to-photo mapping can be obtained, and evaluate on whole-foot phone photos.
- Train the new head first with the backbone frozen, then fine-tune at a lower learning rate.
- Replace the severity wording with a plain statement of what the classifier found and how sure it is.
- Sanitise rendered Markdown, add rate limiting, and add a consent notice before any upload.

## Source

- Training code: refactored from my Kaggle notebook [DFUC-EfficientNet](https://www.kaggle.com/code/maramkhalid67/dfuc-efficientnet). The notebook follows the structure of the Keras code example "Image classification via fine-tuning with EfficientNet" by Yixing Fu, and its Grad-CAM step follows the Keras example "Grad-CAM class activation visualization" by François Chollet; the bounding-box step on top of the heatmap is my addition.
- Web app: refactored from a private repository of the delivered prototype.
- Classifier used in the delivered app: trained separately with a transfer-learning notebook adapted from a public Kaggle template by the Kaggle user gpiosenka. That code is not mine and is not included. The training code in this repository is my own EfficientNetB0 notebook, cleaned up; it is not the run that produced the delivered model, and the results quoted above do not describe that model.
- Dataset: `laithjj/diabetic-foot-ulcer-dfu` on Kaggle. Check its licence before use.

## Licence

Released under the [MIT License](LICENSE).
