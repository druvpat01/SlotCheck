# Parking Slot Classifier

A binary image classifier that looks at a small photo of one parking slot and answers: is it **free (0)** or **busy (1)**?

**Status:** the data and input stages are done: a clean manifest, a leak-proof split, quality checks, a label audit, and the code that prepares, augments and loads images for training. Two simple baselines and a pretrained network have been compared on the validation images. Our own network, SpotNet, is built but not trained yet.

We started with the data because it decides whether the final score can be trusted. The images come from fixed cameras that photograph the same slots again and again, so a random split would put almost identical photos in both training and test. The model would score well by remembering, not learning.

## Tech stack

| Purpose | Tool |
|---|---|
| Language | Python 3.12 |
| Tables and analysis | pandas |
| Fingerprints and augmentation | NumPy |
| Reading and transforming images | Pillow |
| Loading batches for the model | PyTorch |
| Checking our augmentations | torchvision |
| Edge features (HOG) | scikit-image |
| Simple models and metrics | scikit-learn |
| Pretrained ResNet-18 | torchvision |
| Plots | Matplotlib |
| Exploration | Jupyter notebook |
| Data versioning | DVC |
| Code versioning | Git |
| Data and code checks | pytest |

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

### 9. Prepared images for the model

[preprocess.py](src/spotcheck/preprocessing/preprocess.py) turns any image into the numbers the model reads. Training and the future app will both use it, so they cannot drift apart. It applies, in order:

1. EXIF rotation, because phones can store photos sideways
2. RGB conversion
3. Resize to 128×128
4. Scale from 0–255 to 0–1
5. Normalize each colour channel with the training-set mean and standard deviation

[stats.py](src/spotcheck/preprocessing/stats.py) measured those values on the 46,403 usable training images only, so nothing leaks from the evaluation images:

| Channel | Mean | Standard deviation |
|---|---|---|
| Red | 0.4093 | 0.1825 |
| Green | 0.3994 | 0.1776 |
| Blue | 0.3424 | 0.1855 |

They are saved in [normalization.json](src/spotcheck/preprocessing/normalization.json).

![Pixel values before and after normalization](reports/preprocessing/normalization.png)

**What we found**

- All 115 grayscale files are already marked `too_dark`, so training never sees them. The RGB conversion is still needed for other inputs.
- 2.5% of the usable training images are not square, so resizing stretches them slightly. The most extreme size is 126×150, and we accepted that.

### 10. Augmented the training images

[augment.py](src/spotcheck/preprocessing/augment.py) makes random changes that imitate real conditions without changing the label. Validation, calibration and test images are never augmented.

| Change | Imitates | Used on |
|---|---|---|
| Horizontal flip | A camera on the other side | 50% |
| Crop to 80–100%, rotation up to 10°, mild tilt | A different camera position | 80% |
| Brightness and contrast, up to 30% | Different time and weather | 80% |
| Blur | A lens out of focus | 20% |
| Noise | A cheap camera in low light | 30% |
| JPEG compression | Low-quality files | 30% |
| Random erasing, 2–15% of the image | A pole or branch in the way | 25% |

We viewed 64 augmented images, and all of them could still be labelled correctly by eye. In the grid below, the coloured rectangles are the random erasing.

![Original images and eight augmented versions of each](reports/preprocessing/augment_grid.png)

**Checked against torchvision.** We ran both versions with the same settings on 200 images. Differences are in pixel levels from 0 to 255:

| Change | Average | Largest | Reason |
|---|---|---|---|
| Flip, normalize, brightness | 0.000 | 0.000 | Same result |
| Contrast | 0.962 | 4.287 | torchvision uses the average of a grayscale copy |
| Perspective | 0.481 | 1.000 | Our version rounds to whole pixel levels |
| Blur | 0.543 | 31.290 | Image borders are filled differently. Away from them, the largest gap is 2.6 |

**Known effects**

- Several changes can land on one image. In one batch, a dark car became hard to recognise after darkening, noise and erasing. Its label is correct.
- In a sample of 1,000 images, about 0.1% fell below the darkness limit after augmentation.
- We do not know yet whether augmentation improves the model. Training with and without it will show that.

### 11. Built the data loader

[dataset.py](src/spotcheck/data/dataset.py) reads, augments and normalizes images, and groups them into batches of 128.

- Every epoch gets new random changes, but the same seed and number of workers repeat a run exactly.
- Test sets are locked: loading one raises an error unless it is asked for explicitly.
- It loads about 1,600 training images per second on a laptop CPU, so the model will be the slow part of training, not the loading.

### 12. Compared the first models

Before training our own network, we need to know which score it has to beat. All results below are on the 18,699 usable validation images. The test sets are still closed.

| Model | Accuracy | Busy called free | Free called busy | PR-AUC |
|---|---|---|---|---|
| Always answer "busy" | 53.58% | 0 | 8,680 | 0.5358 |
| HOG + logistic regression | 98.11% | 224 (2.24%) | 130 | 0.9979 |
| Frozen ResNet-18 + logistic regression | **99.49%** | **63 (0.63%)** | **32** | 0.9996 |

- **HOG** ([baselines.py](src/spotcheck/models/baselines.py)) describes an image by the direction of its edges.
- **Frozen ResNet-18** ([pretrained.py](src/spotcheck/models/pretrained.py)) uses features learned from ImageNet. The network itself is not trained on our images.
- Both use the same classifier and no augmentation, so the difference comes from the features.

**Against our targets**

| Target | HOG | Frozen ResNet-18 |
|---|---|---|
| At most 2% of busy slots called free | 2.24%, missed | 0.63%, met |
| At least 95% recall for both classes in every camera and weather type | 94.7% in camera 3, missed | Lowest is 97.7%, met |

These are validation results. Unseen cameras and new days may be harder.

**What the mistakes show**

![Most confident mistakes of the frozen ResNet-18](reports/pretrained/frozen_mistakes.png)

- Dark cars on asphalt and cars behind branches are often missed.
- A neighbouring car that is partly in view can make a free slot look busy.
- Two of these "mistakes" are wrong labels, both in the frame where a car arrives. We will correct them together with others during error analysis.

**Our own network.** [spotnet.py](src/spotcheck/models/spotnet.py) contains SpotNet, a small ResNet with 2.8 million parameters, a quarter of ResNet-18. It is not trained yet. Its first loss is 0.6931, as expected for a model that starts by answering 50/50. One image takes well under our 50 ms limit on a laptop CPU, without counting image loading.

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

1. Write the training script and check that SpotNet can memorise 32 images.
2. Train SpotNet, fine-tune the pretrained ResNet-18, and track the experiments.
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
│   ├── audit/
│   ├── preprocessing/
│   ├── baselines/
│   └── pretrained/
├── src/spotcheck/
│   ├── paths.py                 # every file location in one place
│   ├── data/                    # manifest -> split -> quality, and the PyTorch dataset
│   ├── preprocessing/           # shared preprocessing, normalization values, augmentation
│   ├── models/                  # baselines, SpotNet, pretrained ResNet-18
│   ├── evaluation/              # metrics, overall and per camera, weather, hour and day
│   └── audit/                   # tools for checking images and labels by eye
├── tests/
└── pyproject.toml               # dependencies and package settings
```

## How to run

Run everything from the project root.

```bash
python3 -m venv .venv && source .venv/bin/activate
# Without an NVIDIA GPU, install the smaller CPU version of PyTorch first:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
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
python -m spotcheck.preprocessing.stats
python -m pytest
```

To repeat the model comparison:

```bash
python -m spotcheck.models.baselines
python -m spotcheck.models.spotnet       # shapes, parameters and speed
python -m spotcheck.models.pretrained    # about 8 minutes on a laptop CPU
```

The audit tools run the same way, for example `python -m spotcheck.audit.blind_report`. To look at the prepared images, run `spotcheck.audit.augment_check` and `spotcheck.audit.loader_check`.
