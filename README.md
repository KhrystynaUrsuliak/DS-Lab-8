# DS Lab 8 — CNN Pet Image Classification

Implementation of [UNI-DS/DS-Lab-8](https://github.com/UNI-DS/DS-Lab-8). The university describes a reduced cat/dog dataset with 700 images per class and an approximate expected accuracy of 70–75%. That range is an expectation, not a measured result.

## Setup (Windows PowerShell)

Use 64-bit Python 3.11. TensorFlow can run on CPU; GPU is optional.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_dataset.py
```

The downloader retrieves the original archive from the university's Google Cloud Storage URL. It checks HTTP status and extracts into a temporary directory before moving the validated dataset into PetImages. The images are not committed to Git.

## Run

```powershell
python src/tasks.py
```

Default: 10 epochs, batch size 32. For a quick demonstration:

```powershell
python src/tasks.py --epochs 1 --batch-size 8 --no-show
```

## CNN architecture

| Layer | Configuration |
| --- | --- |
| Input | 180 x 180 x 3 |
| Conv block 1 | Conv2D 128, BatchNormalization, MaxPooling2D |
| Conv block 2 | Conv2D 256, BatchNormalization, MaxPooling2D |
| Conv block 3 | Conv2D 512, BatchNormalization, MaxPooling2D |
| Flatten | 1D feature vector |
| Dense | 1024, ReLU |
| Dropout | 0.3 |
| Output | 2, softmax |

All convolutions use 3 x 3 kernels, stride 2, same padding and ReLU. Pooling uses 3 x 3 windows, stride 2 and valid padding. Training uses Adam, categorical cross-entropy, accuracy and IntervalLogger.

## Dataset splitting

The supplied archive has train/ and val/ folders. Following the starter's split, 10% of train/ is reserved for internal validation and the supplied val/ folder is used as the held-out test set. Only training images receive augmentation; validation and test images are rescaled without augmentation. Both classes use consistent label indices (Cat=0, Dog=1).

## Outputs

- pets_model.keras: trained model
- augmented_images.png: example augmented training images
- training_history.png: training and validation loss and accuracy
- predictions.png: predicted and actual labels on held-out images

## Tests

```powershell
python -m pytest tests/ -v
```

The original repository did not contain tests. Four new tests check architecture, a real forward pass, training-call contracts (mocked model) and dataset separation using synthetic images. CI does not download the full dataset or train the network on the real images. Actual accuracy must be measured by running the training script.
