# Deep Learning Regression and Classification with TensorFlow v2 and Ludwig

This repository teaches you how to build and train deep learning models for two of the most common machine learning tasks - **regression** (predicting a continuous value) and **classification** (assigning an input to a category). You will use TensorFlow v2 and Keras to build models from scratch, and Ludwig to train models without writing model code. Both tools are widely used in industry.

---

## Learning Objectives

By the end of this material you will be able to:

- Build and compile a sequential neural network using the Keras API
- Normalize tabular data and split it into training and test sets
- Train a regression model to predict a continuous target variable (fuel efficiency)
- Use `EarlyStopping` and `TensorBoard` callbacks to monitor and control training
- Evaluate model performance using MAE and MSE on held-out data
- Build and train an image classification model on the Fashion-MNIST dataset
- Understand how overfitting shows up in training vs. test accuracy
- Use Ludwig to configure and run a deep learning experiment with a YAML config file instead of model code

---

## File Dictionary

| File / Directory | Description |
|---|---|
| `regression_and_classification_tensorflow_ludwig.ipynb` | Main notebook - walks through regression (Part 1), image classification (Part 2), and Ludwig (Part 3) end to end |
| `homeworks/homework_regression_classification_tensorflow_ludwig.ipynb` | Practice exercises on tensors, gradients, and model building |
| `assets/homeworks/m410_homework_1_tensorflow.ipynb` | Archived homework on tensors and gradients (reference only) |
| `assets/content/images/` | Supporting images used in the notebooks |
| `requirements.txt` | Python dependencies for reproducing the environment |

---

## Workflow

```
Raw Data (Auto MPG / Fashion-MNIST)
        |
        v
  Load and Inspect
        |
        v
  Clean and Normalize
        |
        v
  Train / Test Split
        |
        v
  Build Sequential Model (Keras)
        |
        +--> Regression  (predict MPG, continuous output)
        |
        +--> Classification  (predict garment label, 10-class output)
        |
        v
  Train with EarlyStopping + TensorBoard
        |
        v
  Evaluate on Test Set
        |
        v
  Visualize Predictions and Error Distribution
```

---

## Step-by-Step Walkthrough

### Part 1: Linear Regression

**Why this dataset?** The Auto MPG dataset is a classic benchmark for regression. It has a mix of numeric and categorical features, a clear continuous target (fuel efficiency in miles per gallon), and is small enough to train quickly on a CPU.

**Why normalize?** The features span wildly different scales - `Weight` is in the thousands while `Europe` is 0 or 1. Gradient descent converges much faster when all inputs are on the same scale. We normalize by subtracting the mean and dividing by the standard deviation of the training set (using training statistics only - never the test set, to avoid data leakage).

**Why one-hot encode `Origin`?** Neural networks expect numeric input. The `Origin` column encodes country as an integer (1, 2, 3) which would falsely imply an ordering. Converting it to three binary columns removes that false assumption.

**Why EarlyStopping?** Training for a fixed 1000 epochs wastes time and risks overfitting. The `EarlyStopping` callback monitors validation loss and stops training once it stops improving, saving only the best weights.

**Why TensorBoard?** It gives you a live visual of training and validation loss curves, which makes it easy to spot overfitting (validation loss rising while training loss falls) without reading numbers from a log.

### Part 2: Image Classification

The Fashion-MNIST dataset contains 70,000 grayscale images of clothing items across 10 categories. Each image is 28x28 pixels. Unlike the regression task, the output here is a probability distribution over 10 classes.

**Why `Flatten` as the first layer?** The input is a 2D image (28x28). A `Dense` layer expects a 1D input. `Flatten` reshapes `(28, 28)` to `(784,)` without changing the values.

**Why `SparseCategoricalCrossentropy`?** Our labels are integers (0-9), not one-hot vectors. `SparseCategoricalCrossentropy` handles integer labels directly, which keeps the code clean.

**Why does test accuracy lag training accuracy?** This is textbook overfitting - the model has memorized patterns specific to the training examples and does not generalize perfectly to new ones. Dropout, data augmentation, and weight regularization are the standard remedies.

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/ehcastroh-teach/Ludwig_Regression_and_Classification.git
cd Ludwig_Regression_and_Classification

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook

# 5. Open regression_and_classification_tensorflow_ludwig.ipynb and run all cells top to bottom
```

To view TensorBoard logs after training:
```bash
tensorboard --logdir logs/fit
```

---

## Key Concepts Glossary

| Term | Definition |
|---|---|
| **Regression** | A supervised learning task where the output is a continuous numeric value |
| **Classification** | A supervised learning task where the output is one of a fixed set of categories |
| **Sequential model** | A Keras model where layers are stacked in a straight line, each with one input and one output |
| **Dense layer** | A fully connected layer where every neuron connects to every neuron in the previous layer |
| **ReLU** | Rectified Linear Unit - an activation function that outputs 0 for negative inputs and the input value for positive inputs |
| **Normalization** | Rescaling features so they have zero mean and unit variance, improving training stability |
| **Overfitting** | When a model performs well on training data but poorly on unseen data, because it has memorized training examples rather than learning general patterns |
| **EarlyStopping** | A training callback that halts training once a monitored metric stops improving |
| **TensorBoard** | TensorFlow's visualization toolkit for tracking metrics, model graphs, and histograms during training |
| **MAE** | Mean Absolute Error - average absolute difference between predictions and true values |
| **MSE** | Mean Squared Error - average squared difference between predictions and true values; penalizes large errors more heavily |
| **Ludwig** | A declarative deep learning framework built on TensorFlow that lets you define and run models via a YAML config file without writing model code |
| **One-hot encoding** | Representing a categorical variable as a binary vector with a single 1 at the index of the category |

---

## Further Reading

- TensorFlow Core Tutorials
- Keras Developer Guides
- Ludwig Documentation and Examples
- "Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow" (Geron)
- "Deep Learning with Python" (Chollet)

---

## Credits and Acknowledgements

- Auto MPG dataset: UCI Machine Learning Repository
- Fashion-MNIST dataset: Zalando Research
- TensorFlow and Keras documentation examples served as the basis for the regression and classification walkthroughs
- Ludwig framework: Ludwig AI (Uber Engineering)
- Original notebook content: Elias Castro Hernandez, Ikhlaq Sidhu, Debbie Yuen

---

## Contact

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <sub>ehcastroh</sub>

  <a href="https://github.com/ehcastroh">GitHub</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>
