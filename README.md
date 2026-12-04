# Deep Learning Regression and Classification with TensorFlow v2 and Ludwig

This repository teaches you how to build and train deep learning models for two of the most fundamental supervised learning tasks - regression (predicting a continuous value) and classification (assigning an input to a discrete category). You will use TensorFlow v2 and Keras to build sequential neural networks from scratch, managing every step of the pipeline by hand: data cleaning, normalization, model definition, training, and evaluation. Then, in Part 3, you will solve the same tasks using Ludwig, a declarative deep learning framework that replaces hand-written model code with a YAML-style Python config. Comparing the two approaches side by side is the central lesson of the material: understanding what work the framework is doing for you and why that matters.

---

## Learning Objectives

By the end of this material you will be able to:

- Load, clean, and one-hot encode a tabular dataset using pandas
- Normalize features using training-set statistics only, avoiding data leakage
- Build and compile a sequential neural network using the Keras API
- Train a regression model to predict a continuous target variable (fuel efficiency in MPG)
- Use `EarlyStopping` and `TensorBoard` callbacks to monitor and control training
- Evaluate model performance using MAE and MSE on held-out data
- Build and train a multi-layer image classification model on the Fashion-MNIST dataset
- Recognize the signature of overfitting in training vs. test accuracy curves
- Define a Ludwig config dictionary to run regression and binary classification without writing model code
- Compare and contrast hand-coded Keras models with declarative Ludwig experiments

---

## Data / File Dictionary

| File / Directory | Description |
|---|---|
| `regression_and_classification_tensorflow_ludwig.ipynb` | Main notebook - Part 1: Keras regression on Auto MPG, Part 2: Keras image classification on Fashion-MNIST, Part 3: Ludwig regression and binary classification, Part 4: wrap-up |
| `homeworks/homework_regression_classification_tensorflow_ludwig.ipynb` | Practice exercises on tensors, gradient computation with `tf.GradientTape`, and model building |
| `assets/homeworks/m410_homework_1_tensorflow.ipynb` | Archived homework on tensors and gradients (reference only, not executed in the main flow) |
| `assets/content/images/` | Supporting images referenced in notebook markdown cells |
| `requirements.txt` | Python dependencies for reproducing the environment |

---

## Workflow Diagram

```
Raw Data
    |
    +-- Auto MPG (tabular, UCI)         Fashion-MNIST (image, Keras built-in)
    |
    v
Load and Inspect
    |
    v
Clean: drop NaN rows, map Origin strings
    |
    v
Normalize: subtract training mean, divide by training std
    |
    v
Train / Test Split (80/20, random_state=0)
    |
    v
Build Sequential Model (Keras)
    |
    +-- Part 1: Regression              +-- Part 2: Classification
    |   Dense(64, relu)                 |   Flatten(28x28 -> 784)
    |   Dense(1)                        |   Dense(128, relu)
    |   Loss: MSE  Metrics: MAE, MSE    |   Dense(10)
    |                                   |   Loss: SparseCategoricalCrossentropy
    |                                   |   Metrics: accuracy
    v                                   v
Train with EarlyStopping + TensorBoard callbacks
    |
    v
Evaluate on Test Set, Visualize Predictions / Error Distribution
    |
    v
Part 3: Repeat regression and classification using Ludwig config dict
    (no manual normalization or OHE - Ludwig handles both automatically)
    |
    +-- 3.1 Ludwig regression (output: type=number, loss=MSE)
    +-- 3.2 Ludwig binary classification (output: type=binary, loss=BCE)
    +-- Concept check: multi-class (output: type=category, loss=softmax CE)
```

---

## Step-by-Step Walkthrough

### Part 1: Keras Regression on Auto MPG

**Why this dataset?** The Auto MPG dataset is a classic regression benchmark from the UCI repository. It has a mix of numeric and categorical features, a clear continuous target (miles per gallon), and is small enough to train quickly on a CPU - ideal for focusing on the pipeline rather than compute.

**Why drop rows with missing values rather than impute?** The dataset has only a handful of missing `Horsepower` entries. Dropping them keeps the pipeline simple and avoids introducing imputation assumptions that would complicate the story. The main notebook calls `dataset.dropna()` immediately after loading.

**Why one-hot encode `Origin`?** The `Origin` column stores country of manufacture as an integer (1=USA, 2=Europe, 3=Japan). Feeding raw integers to a `Dense` layer implies a false ordinal relationship - "Japan" (3) would appear three times "larger" than "USA" (1). Converting to three binary columns (USA, Europe, Japan) removes that assumption. Ludwig handles this automatically when you declare `"type": "category"` in the config.

**Why normalize features using training-set statistics only?** The features span wildly different scales - `Weight` is in the thousands while the one-hot columns are 0 or 1. Gradient descent converges much faster when all inputs share the same scale. Using training-set mean and standard deviation to normalize both train and test sets is critical: if you computed statistics on the full dataset first, you would leak information about the test distribution into training, producing an optimistic bias.

**Why a shallow network (one hidden layer)?** For a dataset with fewer than 400 rows and 9 features, a single `Dense(64, relu)` hidden layer is usually sufficient. Adding more layers increases the risk of overfitting faster than it increases model capacity on data this small.

**Why MSE as the loss and MAE as a reported metric?** MSE penalizes large errors more heavily than small ones because it squares the residual, which makes it a good optimization target - the model is strongly discouraged from making catastrophically wrong predictions. MAE is reported alongside because it is in the same units as the target (MPG), making it directly interpretable to a human reader.

**Why `EarlyStopping` with `patience=10`?** Training for a fixed 1000 epochs wastes compute and risks overfitting. The `EarlyStopping` callback stops training once validation loss has not improved for 10 consecutive epochs and restores the weights from the best checkpoint automatically. TensorBoard is wired in via a callback so you can watch the loss curves live rather than reading numbers from a log.

**Why RMSprop as the optimizer?** The main notebook uses `RMSprop(0.001)` for the regression task. RMSprop adapts the learning rate per parameter, which often outperforms plain SGD on small regression problems. Adam is used in Part 2 for classification - a deliberate contrast showing that optimizer choice is task-dependent.

### Part 2: Keras Image Classification on Fashion-MNIST

Fashion-MNIST contains 70,000 grayscale clothing images across 10 categories (T-shirt, Trouser, Pullover, etc.). Each image is 28x28 pixels with pixel values in [0, 255]. The task is to assign each image to one of the 10 classes.

**Why normalize pixel values to [0, 1]?** Dividing by 255 brings every pixel into the same unit range. This is the image equivalent of the tabular normalization in Part 1: it stabilizes training and makes the gradient magnitudes comparable across the input dimensions.

**Why `Flatten` as the first layer?** A `Dense` layer expects a 1D input vector. The raw image is a 2D array of shape `(28, 28)`. `Flatten` reshapes it to `(784,)` without modifying any values and without adding any trainable parameters. It is purely a shape adapter.

**Why `SparseCategoricalCrossentropy(from_logits=True)`?** Fashion-MNIST labels are integers (0-9), not one-hot vectors. `SparseCategoricalCrossentropy` accepts integer labels directly, which keeps the pipeline cleaner. The `from_logits=True` flag tells Keras that the final `Dense(10)` layer outputs raw scores (logits) rather than probabilities, so Keras applies the softmax internally during loss computation. This is numerically more stable than attaching a `softmax` activation to the output layer and then using `from_logits=False`.

**Why does test accuracy lag training accuracy?** This is textbook overfitting. The model has memorized patterns specific to the 60,000 training examples and does not generalize perfectly to the 10,000 held-out test images. The notebook points to TensorFlow's documentation on dropout, data augmentation, and weight regularization as standard remedies, but does not apply them - the gap itself is the lesson.

### Part 3: Ludwig Regression and Classification

Parts 1 and 2 required writing every component by hand: layer definitions, optimizer selection, loss function, normalization, and callback wiring. Part 3 reproduces the same two tasks - regression on Auto MPG and binary classification on a derived `high_mpg` target - using Ludwig.

**Why Ludwig?** Ludwig makes the cost of switching between task types nearly zero. The input features stay the same; only the `output_features` entry changes. Switching from `"type": "number"` (regression, MSE loss) to `"type": "binary"` (binary classification, binary cross-entropy loss) to `"type": "category"` (multi-class classification, softmax cross-entropy loss) is one line in the config. Ludwig also handles normalization and one-hot encoding automatically, which eliminates a whole class of data-leakage bugs.

**Why derive a binary `high_mpg` target from the continuous MPG column?** The Auto MPG dataset does not have a natural categorical label. Converting MPG to a binary label (`high_mpg = MPG > training-set median`) demonstrates how to frame a regression dataset as a classification problem. The threshold is computed from the training set only - using the full-dataset median would leak test-set information into the label definition, the same leakage problem illustrated in the Concept Check of Part 3.1.

**Why use the training-set median rather than mean for the threshold?** The median is more robust to the right-skewed distribution of fuel efficiency values. Using the median also guarantees close-to-equal class balance in the training set, which matters for binary classification.

---

## How to Run

Prerequisites: [Nix](https://nixos.org/download) with flakes enabled.

This repo's Python environment is fully project-local - a `flake.nix` devShell provides Python and `uv`, and `uv` installs every dependency pinned in `pyproject.toml`/`uv.lock` into a `.venv` inside this directory. Nothing is installed system-wide, and nothing here needs to be added to `home.nix` or `configuration.nix`.

```bash
# 1. Clone the repo
git clone https://github.com/ehcastroh-teach/Ludwig_Regression_and_Classification.git
cd Ludwig_Regression_and_Classification

# 2. Enter the project's dev shell - this also runs `uv sync` automatically
# the first time, creating .venv with every pinned dependency installed
nix develop

# 3. Launch Jupyter
uv run jupyter notebook

# 4. Open regression_and_classification_tensorflow_ludwig.ipynb and run all cells top to bottom
```

If you don't use Nix, any Python 3.12+ environment with `uv` installed works the same way: run `uv sync` in place of `nix develop` and use the `uv run ...` commands above unchanged.

To view TensorBoard logs after training:

```bash
tensorboard --logdir logs/fit
```

The Auto MPG dataset is downloaded automatically by `tf.keras.utils.get_file` when the relevant cell runs. No manual data download is required.

---

## Key Concepts Glossary

| Term | Definition |
|---|---|
| **Regression** | A supervised learning task where the model predicts a continuous numeric value, such as fuel efficiency in MPG |
| **Classification** | A supervised learning task where the model assigns an input to one of a fixed set of discrete categories |
| **Sequential model** | A Keras model where layers are stacked in a linear chain, each receiving the output of the previous layer |
| **Dense layer** | A fully connected layer where every neuron is connected to every neuron in the preceding layer |
| **ReLU** | Rectified Linear Unit - an activation function that outputs 0 for negative inputs and passes positive inputs through unchanged; widely used because it is cheap to compute and avoids the vanishing-gradient problem |
| **Normalization** | Rescaling features to have zero mean and unit variance using training-set statistics, which improves gradient descent convergence and prevents features on large numeric scales from dominating those on small scales |
| **Data leakage** | The accidental inclusion of information about the test set in the training process, which causes over-optimistic evaluation metrics that do not generalize to new data |
| **Overfitting** | When a model performs well on training data but poorly on held-out data because it has memorized training examples rather than learned general patterns |
| **EarlyStopping** | A Keras callback that halts training once a monitored metric stops improving for a specified number of epochs, then restores the best weights seen during training |
| **TensorBoard** | TensorFlow's visualization toolkit for tracking loss curves, accuracy, weight histograms, and model graphs during and after training |
| **MAE** | Mean Absolute Error - the average absolute difference between predictions and true values; expressed in the same units as the target and easy to interpret |
| **MSE** | Mean Squared Error - the average squared difference between predictions and true values; penalizes large errors more heavily than MAE and is the standard regression loss |
| **Ludwig** | A declarative deep learning framework built on TensorFlow that lets you configure and train models via a Python dictionary or YAML file without writing layer-level code |
| **One-hot encoding** | Representing a categorical variable as a binary vector with exactly one 1 at the position corresponding to the category and 0 everywhere else |
| **Logits** | The raw, unnormalized scores output by the final layer of a classifier before any softmax or sigmoid activation is applied |

---

## Further Reading

- TensorFlow Core Tutorials
- Keras Developer Guides
- Ludwig Documentation and Examples
- Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow
- Deep Learning with Python
- Deep Learning Illustrated

---

## Credits and Acknowledgements

- Auto MPG dataset: UCI Machine Learning Repository
- Fashion-MNIST dataset: Zalando Research
- TensorFlow and Keras documentation examples served as the basis for the regression and classification walkthroughs
- Ludwig framework: Ludwig AI (Uber Engineering)
- Original notebook content: Elias Castro Hernandez, Ikhlaq Sidhu, Debbie Yuen

---

## Contact and feedback

These materials are actively maintained. Bug reports and suggestions belong on the relevant repository's issue tracker. For anything about the organization itself - new topics, collaboration, general feedback - reach out via contact@ehcastroh.me

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <a href="https://www.ehcastroh.me">ehcastroh.me</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>

<br>

<sub>Last updated: 2026-12-03</sub>
