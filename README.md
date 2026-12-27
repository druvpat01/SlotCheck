# Parking Slot Classifier

A binary image classifier that looks at a small photo of one parking slot and answers: is it **free (0)** or **busy (1)**?

**Status:** the data stage is done: a clean manifest, a leak-proof split, and data tracking. No model has been trained yet.

We started with the data because it decides whether the final score can be trusted. The images come from fixed cameras that photograph the same slots again and again, so a random split would put almost identical photos in both training and test. The model would score well by remembering, not learning.

## Tech stack

| Purpose | Tool |
|---|---|
| Language | Python 3.12 |
| Tables and analysis | pandas |
| Fingerprint maths | NumPy |
| Reading images | Pillow |
| Plots | Matplotlib |
| Exploration | Jupyter notebook |
| Data versioning | DVC |
| Code versioning | Git |
| Split checks | pytest |

## Data

| Dataset | Images | Use so far |
|---|---|---|
| CNR-EXT | 144,965 | Everything below |
| CNRPark (A and B) | 12,584 | Tracked with DVC, not used yet |

CNR-EXT covers 9 cameras, 164 slots and 23 days (November 2015 to February 2016) in sunny, overcast and rainy weather.

## What we did

### 1. Built a manifest

[src/manifest.py](src/manifest.py) turns the image folders into one table with one row per image. Weather, day, time, camera and slot come from the file name, and the label comes from the dataset's label files. The script stops if an image has two different labels.

Every image had a label and every label had an image, so no rows were lost.

### 2. Explored the data

| Finding | Why it matters |
|---|---|
| Classes are fairly balanced: 54.7% busy, 45.3% free | Accuracy is usable, but should be read per class |
| Weekdays are 64–79% busy, weekends only 4–7% | Each split needs both kinds of day |
| At 07:00 about 7% of slots are busy, at 11:00 about 74% | Time of day is linked to the label, so lighting could become a shortcut |
| Each day has only one weather type | Weather and day cannot be fully separated |
| Cameras differ in angle, blur, colour and obstructions such as trees and signs | The model must be tested on cameras it has never seen |
| 174 images are almost blank, mostly black | Their labels cannot be learned from the picture |
| 115 images are grayscale, and about 2% are not 150×150 | Images need one common format before training |

![Sample images from each camera](reports/manifests/cam_snapshots.png)

### 3. Split by day and camera

These findings shaped [src/split.py](src/split.py). Whole days go to a single split, and cameras 1 and 7 are kept out of training completely.

| Split | Days | Images | Busy | Purpose |
|---|---|---|---|---|
| `train` | 10 | 46,607 | 59.7% | Learn |
| `val` | 4 | 18,716 | 53.5% | Choose the model and settings |
| `calib` | 4 | 18,317 | 56.5% | Adjust confidence scores and the threshold |
| `test_new_day` | 5 | 23,876 | 46.7% | Known cameras, unseen days |
| `test_new_camera` | 5 | 8,111 | 45.3% | Unseen cameras, unseen days |
| `unused_camera` | 18 | 28,718 | 56.2% | Cameras 1 and 7 on non-test days, left out |
| `unused_duplicate` | 10 | 620 | 16.9% | Near duplicates removed from training |

Every split that we use contains weekdays, weekends and all three weather types.

### 4. Removed near duplicates

An empty slot can look the same on two different days, so splitting by day is not enough. We gave each image a 64-bit fingerprint (dHash) and compared every training image with all validation, calibration and test images. If the closest match differed by 2 bits or fewer, the training image was removed.

This removed **620 images, 83% of them free slots**. Below, removed training images are on top and their matches are underneath. One pair is simply two blank images.

![Near duplicate pairs](reports/split/duplicate_pairs.png)

### 5. Tested the split

[tests/test_splits.py](tests/test_splits.py) checks that:

- no day appears in both training and evaluation
- cameras 1 and 7 appear only in `test_new_camera`
- every image appears once
- every split has both labels

All four checks pass.

## What we are taking care of

- **Leakage:** handled by day, by camera and by image similarity.
- **Honest testing:** new days and new cameras are scored separately, so we can see where the model struggles.
- **Reproducibility:** the split days are fixed in code, the manifests are in Git, and DVC records the exact version of the raw images.

**Known limits**

- 73 slots are seen by both hidden and training cameras. `test_new_camera` therefore tests a new viewpoint, not a new parking lot.
- Near duplicates are removed only between training and evaluation, not inside a split.
- Almost blank images are still in the data, including some in the test sets.

## What comes next

1. Decide what to do with the blank images, and convert all images to RGB at one size.
2. Train a simple baseline, then a stronger model, and track the experiments.
3. Report results per class, camera, weather and time of day to catch shortcuts.
4. Use `calib` to set the confidence scores and threshold.
5. Run the two test sets once, at the end.
6. Consider CNRPark as extra data, after the same checks.

## Project structure

```text
├── data/
│   ├── raw/                 # images, tracked by DVC
│   └── manifests/           # cnr_ext.csv, cnr_ext_split.csv
├── reports/                 # saved outputs and figures
├── src/
│   ├── manifest.py          # images + labels -> one table
│   └── split.py             # splits + near-duplicate removal
├── tests/test_splits.py     # leakage checks
├── playbook.ipynb           # exploration
└── requirements.txt
```

## How to run

Run everything from the project root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
```

The DVC storage is a local folder, so `dvc pull` works only on a machine that has it. Otherwise, download the two dataset archives and unzip them:

```bash
mkdir -p data/raw/cnr_ext data/raw/cnrpark
unzip CNR-EXT-Patches-150x150.zip -d data/raw/cnr_ext
unzip CNRPark-Patches-150x150.zip -d data/raw/cnrpark
```

Then create the split and check it. The manifest is already in the repository, and fingerprinting takes a few minutes.

```bash
python src/split.py
python -m pytest tests
```
