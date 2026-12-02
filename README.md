# Khana AI - Smart Cooking Assistant

Khana AI is a CPU-friendly demonstration app that turns a countertop photo into
ingredient suggestions, matches those ingredients to local Indian recipes, and
estimates nutrition per serving. Ingredient recognition uses a multi-label
MobileNetV2 model. Recipe matching and nutrition calculations use local JSON
data and do not call paid APIs.

> **Current project status:** a provisional CPU checkpoint is trained from the
> integrated Kaggle subset: 1,050 single-label images across ten target
> classes. Chickpeas, kidney beans, and mixed-countertop annotations are
> absent, so the prototype does not support all ingredients or establish
> multi-ingredient countertop recognition.

## Features

- Upload a countertop image or capture one through the browser camera.
- Run supported-class ingredient predictions locally on CPU from the available
  checkpoint; the current prototype supports ten labels only.
- Review predictions with confidence percentages and add or remove ingredients
  manually.
- Rank 25 local recipes by required-ingredient coverage; see recipes ready now,
  missing ingredients, preparation time, and instructions.
- Estimate calories, protein, carbohydrates, fat, and fiber per serving from
  ingredient quantities and local per-100 g nutrition data.
- Display nutrition estimates with Streamlit metrics and Plotly charts.

### Typical photo-to-calories flow

1. Capture or upload a well-lit, top-down image with raw ingredients spread in
   one visible layer and minimal overlap.
2. Select **Detect Ingredients**, then review or correct the visible ingredient
   list.
3. Select **Find Recipes** to see recipe matches and estimated calories and
   other nutrients per serving.

Nutrition is calculated from the matched recipe's local ingredient weights;
it is not measured directly from image pixels. A photo cannot establish exact
ingredient quantities or reveal occluded items. Until a trained checkpoint is
available, use the manual ingredient selector to reach recipe and nutrition
estimates.

## Technology

Python, PyTorch, Torchvision, OpenCV, Streamlit, NumPy, Pandas, and Plotly.
Inference and training are configured for CPU; CUDA is not required.

## Dataset and licensing

The expected image directory is `data/raw/`. The Kaggle importer copied its
selected class folders to `data/raw/kaggle_food_ingredient_51/`; it does not
create mixed-scene annotations or a trained checkpoint. No classification
accuracy is reported until an appropriate held-out evaluation has been
completed. Before adding or redistributing images, confirm that you have the
rights and any necessary consent; the project does not grant rights to
third-party images.

### Food-101 is not ingredient-labeled data

The official [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
contains images in 101 prepared-food categories, with one dish category per
image. Those labels do not say which raw ingredients are present, and they do
not provide the multi-label targets needed by this countertop ingredient
classifier. Selecting a subset of Food-101 categories does not turn dish labels
into ingredient labels. It could support a different dish-classification
project, but not train the 12 raw-ingredient outputs as-is.

### Kaggle produce dataset integration

The project includes an importer for
[Food-Ingredient-Dataset-51](https://www.kaggle.com/datasets/sunnyagarwal427444/food-ingredient-dataset-51).
Kaggle metadata reports 4,501 JPG images in 51 single-class folders and an MIT
license. The dataset description separately says academic/research use; review
the current Kaggle terms and source before redistribution or other use.

Run this from the project root to download it with KaggleHub and copy the
supported classes:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m khana_ai.import_kaggle_dataset
```

KaggleHub stores the 1.83 GB archive in its user cache. The importer copied
1,050 supported images (about 579 MB) to `data/raw/kaggle_food_ingredient_51/`
and wrote `kaggle_dataset_metadata.json` there. It maps Apple, Banana, Bell pepper /
Capsicum, Carrot, Cucumber, Lemon, Onion, Peas, Potato, and Tomato to ten
Khana AI labels. `Peas` maps to `green peas`; both Bell pepper and Capsicum map
to `capsicum`. Chickpeas and kidney beans are not represented. The selected
images total much less than the full 1.99 GB Kaggle dataset, but KaggleHub
downloads the full archive before the importer can select folders.

The prepared contact sheet is `data/processed/samples.png`; the split counts
and class coverage are in `data/processed/dataset_report.json`. Review the
preview before training: source photos have varied backgrounds and viewpoints,
and individual examples may be ambiguous or include processed/cut produce.

The source folders provide one ingredient class per image, not annotations for
all visible items. They are useful for a preliminary single-item classifier
and transfer learning, but do not validate recognition of several overlapping
ingredients in a countertop scene. The prepared 12-output target can represent
multiple labels, but training with this source alone would incorrectly treat
the two unsupported ingredients as absent. Add correctly labeled images for
chickpeas and kidney beans and collect/annotate mixed countertop photos before
training the intended 12-class multi-label system. Do not report multi-label
countertop accuracy from this source alone.

The workspace `.mcp.json` configures the Kaggle remote MCP endpoint for
Copilot; it requires client trust/reload and is separate from the KaggleHub
download command. It contains no credentials.

The 12 model labels are: tomato, potato, onion, carrot, cucumber, apple, banana,
lemon, chickpeas, kidney beans, green peas, and capsicum. The dataset
preparation tool accepts either:

- `labels.csv` with an `image` column and a `labels` column (ingredient names
  separated by `|` or `;`, or a JSON list), or
- twelve binary columns named for the ingredients, in addition to `image`.

Image paths in the annotation file are relative to the dataset root. Example:

```csv
image,labels
countertop/a.jpg,tomato|onion|potato
countertop/b.jpg,banana|lemon
```

Class-folder layouts are also accepted, but each image receives only the
folder's single label. This does **not** establish that other ingredients are
absent and is not genuine multi-label supervision. To train for multiple
ingredients per image, create or obtain verified multi-label annotations for
real mixed-ingredient images.

Nutrition values are from USDA FoodData Central SR Legacy (April 2018 release);
the local JSON records retain source identifiers and notes. See the [USDA
download page](https://fdc.nal.usda.gov/download-datasets/) and [FoodData
Central FAQ](https://fdc.nal.usda.gov/faq/) for dataset details and terms. The
recipe ingredient weights are practical estimates. Paneer and urad dal do not
have values in the local nutrition table; recipes that require them show
incomplete values as N/A rather than treating missing data as zero.

## Model and training

The classifier uses Torchvision MobileNetV2 with ImageNet pretrained weights
and a linear 12-logit output head. Most feature layers are initially frozen;
the last two feature blocks and classifier are trainable. For the provisional
ten-class model, loss and metrics include only those ten outputs, and inference
filters out the two unsupported classes. Inputs are decoded with OpenCV,
converted from BGR to RGB, resized to 224 x 224, converted to tensors, and
normalized with ImageNet mean and standard deviation. Training augmentation
uses random horizontal flips, rotations up to 10 degrees, and color jitter.

This is multi-label classification: each of the 12 outputs is an independent
ingredient probability. Training uses `BCEWithLogitsLoss` (sigmoid is included
stably in the loss); inference applies sigmoid and a configurable threshold.
Softmax is not used because it would force the labels to compete as though
exactly one class could be present.

The default dataset split is 70% training, 15% validation, and 15% test, using
seed 42. The default batch size is 8, the initial training limit is 5 epochs,
and early stopping patience is 2. The best validation-F1 checkpoint is written
to `models/best_mobilenetv2.pt`; the held-out test metrics are printed after
training. These settings are starting points, not a guarantee of useful model
quality.

From the project root, in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m khana_ai.prepare_dataset --inspect-only
```

For the supported Kaggle single-label subset, inspect and prepare splits with
the commands below only for reviewing the data and its generated labels:

```powershell
python -m khana_ai.prepare_dataset --dataset-dir data\raw\kaggle_food_ingredient_51 --output-dir data\processed --seed 42
```

**Do not train the 12-class multi-label model on the Kaggle subset alone.**
It has no examples for chickpeas or kidney beans and no mixed-countertop
annotations.

To reproduce the explicitly limited ten-class single-item prototype, train
only the available classes (this does not create a mixed-scene model):

```powershell
python -m khana_ai.train --data-root data\raw\kaggle_food_ingredient_51 --processed-dir data\processed --epochs 2 --patience 2 --batch-size 8 --seed 42 --active-classes tomato potato onion carrot cucumber apple banana lemon "green peas" capsicum
```

For genuine multi-label training, add correctly labeled images for the missing
ingredients and verified multi-ingredient countertop photos, prepare that
fully annotated dataset root, and train:

```powershell
python -m khana_ai.prepare_dataset --dataset-dir data\raw --output-dir data\processed --seed 42
python -m khana_ai.train --data-root data\raw --processed-dir data\processed --epochs 5 --checkpoint models\best_mobilenetv2.pt
```

By default the training CLI stops if the training split lacks a positive
example for any of the 12 output classes. `--active-classes` permits an
explicit partial prototype; only those requested classes are trained,
evaluated, and emitted by inference. This is not a substitute for complete
multi-label annotations.

The preparation step writes `train.csv`, `validation.csv`, `test.csv`,
`class_to_index.json`, a report, and a sample-image sheet under
`data/processed/`. Review the generated samples and labels before training.
After training, `models/training_report.json` records parameter counts, epochs,
split sizes, and evaluation metrics; the Streamlit dashboard displays them.
If annotations are stored outside `data/raw/labels.csv`, pass their path with
`--annotations` (a relative annotation path is resolved from the dataset root).
Torchvision may need to download the pretrained weights on the first training
run; use `--no-pretrained` to initialize without them.

## Installation

Use a Python environment with compatible PyTorch and Torchvision wheels. Install
the CPU-only PyTorch wheels first, then the remaining project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The workspace used for this evaluation had Python 3.15.0, PyTorch 2.15.0+cpu,
Torchvision 0.29.2+cpu, OpenCV 5.1.0, and Streamlit 1.67.0. Wheel availability
depends on the Python version and platform; consult the official PyTorch
installation selector if a compatible wheel is unavailable.

## Run the application

From the project root:

```powershell
streamlit run app.py
```

The current workspace contains a provisional checkpoint at
`models/best_mobilenetv2.pt`. The app warns that its single-item source has not
been validated on mixed countertop scenes and that chickpeas and kidney beans
are unavailable. The confidence slider defaults to 0.30, selected using the
validation split for this prototype. In a fresh checkout without a checkpoint,
image detection is disabled while manual ingredient selection and recipe
search remain available. Camera capture depends on browser camera permission;
uploaded images and inference are processed locally.

## Testing and evaluation

Run the automated tests from the project root:

```powershell
python -m pip install pytest
python -m pytest -q
```

The latest automated suite has 27 passing tests. Streamlit integration smoke
tests passed for real Kaggle-image upload and inference, partial-class
filtering and warnings, recipe search and nutrition charts, invalid-image
messaging, and the no-camera fallback. Recipe matching and nutrition
calculations were also exercised.

The MobileNetV2 has **2,239,244 total parameters**, of which **901,452 are
trainable** under the current partial fine-tuning policy and 1,337,792 are
frozen. The provisional model was fine-tuned for 2 epochs on CPU (batch size 8,
seed 42, pretrained weights, ten supported classes). The deterministic split
is 735 training, 158 validation, and 157 test images (approximately 70/15/15).
A threshold of 0.30 was selected on the validation split. At that threshold,
the held-out 157-image test split scored macro precision 0.9439, recall 0.7257,
F1 0.7880, label accuracy 96.94%, and exact-match accuracy 73.89% across those
ten classes.
These metrics measure single-item images from this Kaggle dataset split only;
they are **not** countertop or multi-ingredient accuracy, and the dataset
contains no chickpea or kidney-bean labels. The class support counts and split
sizes are in `data/processed/dataset_report.json`; per-class test F1 was:

| Class | Test F1 |
|---|---:|
| tomato | 0.875 |
| potato | 0.846 |
| onion | 0.833 |
| carrot | 1.000 |
| cucumber | 0.833 |
| apple | 0.267 |
| banana | 0.700 |
| lemon | 0.762 |
| green peas | 0.842 |
| capsicum | 0.921 |

CPU inference on one source image took about 239 ms in one local run; this
single-image measurement is not a benchmark. The model is closed-set and has
no unknown-object rejection mechanism. A physical webcam permission/capture
test was not performed.

## Known limitations

- Recognition on mixed countertop scenes remains unknown until a
  representative, correctly labeled multi-label dataset is assembled and
  evaluated.
- A mixed scene needs labels for every ingredient present. Single-class folder
  labels alone are insufficient.
- The current checkpoint supports ten classes and is not an object detector:
  it does not locate ingredients or distinguish multiple instances, and it may
  assign known classes to unfamiliar objects.
- Recipe matching is rule-based. Common pantry staples are assumed available;
  check each card's missing-ingredient list.
- Nutrition is an estimate based on raw-ingredient weights and serving counts.
  Actual values vary with portions, brands, varieties, substitutions, and
  cooking method; some ingredient values are unavailable.
- Model training may be slow on a laptop CPU, and downloading Torchvision's
  pretrained weights requires network access unless they are already cached.
