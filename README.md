# Parking Slot Classifier

A binary image classifier that looks at a small photo of one parking slot and answers: is it **free (0)** or **busy (1)**?

**Status:** the data stage is done: a clean manifest, a leak-proof split, quality checks, a label audit and data tracking. No model has been trained yet.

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
| Data checks | pytest |

## Data

| Dataset | Images | Use so far |
|---|---|---|
| CNR-EXT | 144,965 | Everything below |
| CNRPark (A and B) | 12,584 | Tracked with DVC, not used yet |

CNR-EXT covers 9 cameras, 164 slots and 23 days (November 2015 to February 2016) in sunny, overcast and rainy weather.

## What we did

### 1. Built a manifest

[manifest.py](src/spotcheck/data/manifest.py) turns the image folders into one table with one row per image. Weather, day, time, camera and slot come from the file name, and the label comes from the dataset's label files. The script stops if an image has two different labels.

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

![Sample images from each camera](reports/manifest/camera_samples.png)

### 3. Split by day and camera

These findings shaped [split.py](src/spotcheck/data/split.py). Whole days go to a single split, and cameras 1 and 7 are kept out of training completely.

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

**How the split is stored.** No image is copied or moved into `train` or `test` folders. `split.py` writes a `split` column in the table, and later code picks its images by filtering on that column. This keeps one copy of the data, and the split can be rebuilt from code at any time.

### 4. Removed near duplicates

An empty slot can look the same on two different days, so splitting by day is not enough. We gave each image a 64-bit fingerprint (dHash) and compared every training image with all validation, calibration and test images. If the closest match differed by 2 bits or fewer, the training image was removed.

This removed **620 images, 83% of them free slots**. Below, removed training images are on top and their matches are underneath. One pair is simply two blank images.

![Near duplicate pairs](reports/split/duplicate_pairs.png)

### 5. Tested the split

[tests/test_split.py](tests/test_split.py) checks that:

- no day appears in both training and evaluation
- cameras 1 and 7 appear only in `test_new_camera`
- every image appears once
- every split has both labels

All four checks pass.

### 6. Checked image quality

[quality.py](src/spotcheck/data/quality.py) opens every image and measures its size, colour mode, brightness, contrast and sharpness. It then gives each image a `status`:

| Status | Meaning | Images |
|---|---|---|
| `ok` | Usable | 144,222 |
| `too_dark` | Average brightness below 15 (out of 255) | 743 (0.5%) |

The script also checks for unreadable files, images smaller than 32 pixels, and identical files with opposite labels. It found none.

- **Why a darkness limit?** Below 15, a person cannot see what is in the picture, so the label cannot be learned from it. The finished app must apply the same rule and answer `unsure`.
- **Dark images are marked, not deleted.** They stay on disk and in the table, and later steps use only rows with `status == "ok"`.
- **Difficult images stay.** Glare, fog, blur and branches happen in real use, so the model should learn from them.

### 7. Audited the labels

**Why we did it.** A model learns from its labels and is scored against them. If many are wrong, it learns mistakes and the score cannot be trusted. We wanted to know how many labels are wrong, whether the mistakes follow a pattern, and which images are hard even for a person.

**How we did it.** One person labelled 400 images as free, busy or unsure, without seeing the dataset's answer. 300 were picked at random to estimate the error rate. The other 100 were picked because they looked difficult: 50 dark ones and 50 busy ones with little sharpness.

| Group | Images | Unsure | Disagreements among the rest |
|---|---|---|---|
| Random | 300 | 15 | 1 of 285 = 0.4% (likely 0.1% to 2.0%) |
| Difficult | 100 | 25 | 1 of 75 = 1.3% (likely 0.2% to 7.2%) |

**Finding 1: the labels are good, with a few isolated mistakes.** For both disagreements, we looked at the same spot earlier and later that day. Both labels were wrong, and this showed a third wrong label. In all three, the spot is empty but was labelled busy.

![The same spot before and after each suspect image](reports/audit/neighbour_frames.png)

We also viewed every other spot labelled busy in those two camera frames, and all of them were correct. Spots labelled free in those frames were not checked.

**Finding 2: darkness is the main reason for being unsure.** Each of the 40 unsure images got one reason:

| Reason | Images |
|---|---|
| Too dark | 19 |
| Blur, fog or noise | 10 |
| Plain ground with nothing to recognise | 7 |
| View blocked | 2 |
| Only part of a car visible | 1 |
| Other | 1 |

26 of the 40 have a brightness below 30, and so do all three that the dataset labels busy. Dark busy spots are therefore where our costliest mistake, calling a busy spot free, is most likely.

![The 40 unsure images, darkest first](reports/audit/unsure_gallery.png)

**What the audit changed**

| Item | Result |
|---|---|
| Labels | 3 changed from busy to free: 2 in `test_new_day`, 1 in `val` |
| Split | Not changed. Every image stayed in the same split |
| Darkness limit | Kept at 15. A limit of 20 would refuse 190 more images, so we will decide again during evaluation |
| Later checks | Measure how often busy spots with a brightness of 15 to 30 are called free |

The corrections are listed with reasons in [label_corrections.csv](data/manifests/label_corrections.csv). `quality.py` applies them on every run, and stops if a file is missing or its old label is not the expected one. The original label files are never edited.

We stopped searching by hand here. Later, the trained model's most confident errors will point to other labels worth checking.

### 8. Where the data stands now

Each step writes a new table and leaves the earlier one untouched:

| Table | Made by | Adds |
|---|---|---|
| `cnr_ext.csv` | `manifest.py` | One row per image, with its label |
| `cnr_ext_split.csv` | `split.py` | `split` |
| `cnr_ext_final.csv` | `quality.py` | Corrected labels, measurements and `status` |

All later code reads `cnr_ext_final.csv`. After leaving out the dark images, these are the usable numbers:

| Split | Images | Too dark | Usable | Busy among usable |
|---|---|---|---|---|
| `train` | 46,607 | 204 | 46,403 | 59.8% |
| `val` | 18,716 | 17 | 18,699 | 53.6% |
| `calib` | 18,317 | 101 | 18,216 | 56.5% |
| `test_new_day` | 23,876 | 178 | 23,698 | 46.9% |
| `test_new_camera` | 8,111 | 37 | 8,074 | 45.5% |

The code that loads these images for training is not written yet. It comes with the next stages.

## What we are taking care of

- **Leakage:** handled by day, by camera and by image similarity.
- **Honest testing:** new days and new cameras are scored separately, so we can see where the model struggles.
- **Reproducibility:** the split days are fixed in code, the manifests are in Git, and DVC records the exact version of the raw images.

**Known limits**

- 73 slots are seen by both hidden and training cameras. `test_new_camera` therefore tests a new viewpoint, not a new parking lot.
- Near duplicates are removed only between training and evaluation, not inside a split.
- There is no real night coverage: about 17% of images at 17:00 are refused as too dark.
- The input must be a crop of a known parking spot. A road or a random picture is out of scope, and the model may answer it wrongly.

## What comes next

1. Write one shared preprocessing function (RGB, one size, normalised), then augmentation.
2. Train a simple baseline, then a stronger model, and track the experiments.
3. Report results per class, camera, weather and time of day to catch shortcuts.
4. Use `calib` to set the confidence scores and threshold.
5. Run the two test sets once, at the end.
6. Consider CNRPark as extra data, after the same checks.

## Project structure

```text
├── data/
│   ├── raw/                     # images, tracked by DVC
│   ├── manifests/               # tables: one row per image, plus corrections and notes
│   └── reference/               # official split lists, not in Git
├── notebooks/                   # exploration
├── reports/                     # figures, one folder per stage
│   ├── manifest/
│   ├── split/
│   ├── quality/
│   └── audit/
├── src/spotcheck/
│   ├── paths.py                 # every file location in one place
│   ├── data/                    # the pipeline: manifest -> split -> quality
│   └── audit/                   # tools for checking images and labels by eye
├── tests/
└── pyproject.toml               # dependencies and package settings
```

## How to run

Run everything from the project root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

The DVC storage is a local folder, so `dvc pull` works only on a machine that has it. Otherwise, download the two dataset archives and unzip them:

```bash
mkdir -p data/raw/cnr_ext data/raw/cnrpark
unzip CNR-EXT-Patches-150x150.zip -d data/raw/cnr_ext
unzip CNRPark-Patches-150x150.zip -d data/raw/cnrpark
```

Then build the tables in this order and check them. The results are already in the repository, so this is only needed after a change. It takes a few minutes.

```bash
python -m spotcheck.data.manifest
python -m spotcheck.data.split
python -m spotcheck.data.quality
python -m pytest
```

The audit tools run the same way, for example `python -m spotcheck.audit.blind_report`.
