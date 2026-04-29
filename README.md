# ⚽ Advanced In-Play Football Match Predictor

An advanced Machine Learning and Deep Learning architecture designed to predict English Premier League (EPL) match outcomes at the 45-minute (Half-Time) mark. 

Unlike standard prediction models that attempt to forecast games before kickoff (which mathematically ceiling around 60-64% accuracy), this "In-Play Engine" combines a team's historical form with live half-time match dynamics to achieve highly accurate, commercially viable predictions.

---

## 🚀 Project Overview

This project frames football prediction as a **Binary Classification** task (1 = Home Win, 0 = Draw/Away Win). By strictly isolating pre-match data from live half-time data, the architecture successfully avoids "Data Leakage" (e.g., using full-match stats like total shots) to simulate a real-world, live-betting algorithm environment.

### 🔑 Key Features
* **Data Leakage Prevention:** Strict chronological separation of historical vs. live match stats.
* **Complex Feature Engineering:** Custom metrics including `Attacking_Advantage`, `HT_Goal_Diff`, and non-linear interactions like `HT_Momentum`.
* **Mathematical Feature Expansion:** Utilizes `PolynomialFeatures` to cross-multiply inputs, uncovering hidden statistical correlations.
* **Advanced Ensembling:** Implements a Level-1 **Stacking Classifier** (Meta-Model: Gradient Boosting) to mathematically weigh the biases of base models (KNN, Random Forest, Logistic Regression).
* **God-Tier Deep Learning:** A deep, micro-batched Neural Network utilizing Google's `Swish` activation function and dynamic learning rate scheduling.

---

## 🛠️ Technology Stack

* **Language:** Python 3.x
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (Ensembles, Preprocessing, Metrics)
* **Deep Learning:** `TensorFlow` / `Keras`
* **Data Visualization:** `matplotlib`, `seaborn`

---

## 🧠 Model Architectures

### 1. The Stacking Ensemble
A multi-layered machine learning approach to reduce variance and bias.
* **Level-0 Base Estimators:** Random Forest (Bagging), Gradient Boosting (Boosting), K-Nearest Neighbors (Manifold Mapping), and Logistic Regression.
* **Level-1 Meta-Model:** A Gradient Boosting Classifier that learns when to trust specific base models based on their conditional confidence.

### 2. Deep Feed-Forward Neural Network (MLP)
A highly aggressive, 4-layer Artificial Neural Network designed for complex pattern recognition.
* **Architecture:** Input -> 256 -> 128 -> 64 -> 32 -> 1 (Output)
* **Activation:** `Swish` (Hidden Layers) -> `Sigmoid` (Output Layer)
* **Regularization:** `BatchNormalization` (Internal Covariate Shift mitigation) and heavy `Dropout` (0.2 to 0.4) to strictly prevent memorization.
* **Optimization:** `Adam` optimizer utilizing a `ReduceLROnPlateau` dynamic learning rate and `batch_size=8` (Micro-batching) to find deep global minimums.

---

## 📊 Evaluation & Visualization

Because football datasets are inherently imbalanced (Home teams win more often), standard accuracy is an insufficient metric. The models are rigorously evaluated using:
* **F1-Score (Weighted):** To ensure the model accurately predicts minority classes (Draws/Away Wins) without randomly guessing.
* **Precision & Recall**
* **Density Distribution Plots:** Visualizing the mathematical separation between actual wins (confidence clustered near 1.0) and actual losses (confidence clustered near 0.0).
* **ROC-AUC Curves**

---

## 💻 Installation & Setup

To run this project locally, follow these steps:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YourUsername/YourRepositoryName.git](https://github.com/YourUsername/YourRepositoryName.git)
   cd YourRepositoryName
