# 📱 Mobile Phone Price Prediction ML Project

An end-to-end Machine Learning project to predict smartphone prices based on hardware specifications, including brand, display characteristics, camera configurations, processor, battery capacity, RAM, and internal storage.

---

## 🚀 Overview

This repository provides a complete pipeline for smartphone price regression:
1. **Data Preprocessing & Cleaning**: Cleans raw specification data (e.g., stripping battery units, handling non-numeric capacity strings, and processing processor metadata).
2. **Feature Engineering**: Extracts brand categories, processor family identifiers, and applies one-hot encoding on categorical attributes.
3. **Model Evaluation & Tuning**: Compares baseline models and fine-tunes a **Random Forest Regressor** using `GridSearchCV`.
4. **Model Export**: Serializes the trained estimator to `money_predictor.pickle` for downstream deployment and inference.

---

## 📂 Project Structure

```text
├── Model building.ipynb                     # Jupyter notebook containing data preprocessing, EDA & model training
├── smartphone_specifications_and_prices.csv # Dataset of smartphone specs and pricing
├── money_predictor.pickle                  # Trained serialized model ready for inference
├── requirements.txt                         # Python dependencies
├── .gitignore                               # Ignored temporary and environment files
└── README.md                                # Project documentation
```

---

## 📊 Dataset Features

The dataset ([smartphone_specifications_and_prices.csv](smartphone_specifications_and_prices.csv)) contains 1,256 smartphone records with the following attributes:

- **brand_name**: Manufacturer name (Apple, Samsung, Xiaomi, Oppo, OnePlus, etc.)
- **model**: Specific phone model and variant
- **display**: Screen size and refresh rate
- **front_camera**: Front selfie camera megapixel rating
- **rare_camera**: Rear camera array configuration
- **processor**: Chipset name
- **battery_capacity**: Battery capacity in mAh
- **ram**: Memory in GB
- **internal_storage**: Storage in GB
- **price**: Target variable (phone price)

---

## ⚙️ Model & Performance

- **Algorithm**: `RandomForestRegressor`
- **Hyperparameter Optimization**: `GridSearchCV` exploring `n_estimators` `[10, 50, 100]` and `criterion` `['squared_error', 'absolute_error', 'poisson']`.
- **Best Estimator Configuration**:
  - `criterion`: `'absolute_error'`
  - `n_estimators`: `100`
- **Validation Score ($R^2$)**: `~0.75 - 0.88`

---

## 🛠️ Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Dhanith-Randula/Mobile-Phone-Price-Prediction-ML-Project.git
cd Mobile-Phone-Price-Prediction-ML-Project
```

### 2. Set Up Environment & Install Dependencies
Ensure you use Python 3.10 - 3.12:
```bash
pip install -r requirements.txt
```

> **Note**: `numpy<2.0.0` is required to ensure compatibility with `scikit-learn` and `scipy`.

### 3. Run the Notebook
Open and execute [Model building.ipynb](Model%20building.ipynb) in Jupyter Notebook or VS Code:
```bash
jupyter notebook "Model building.ipynb"
```

### 4. Load the Model for Inference
```python
import pickle
import pandas as pd

# Load serialized model
with open('money_predictor.pickle', 'rb') as file:
    model = pickle.load(file)

# Make predictions on formatted feature inputs
# predictions = model.predict(X_new)
```

---

## 👤 Author
- **Dhanith Randula** - [GitHub](https://github.com/Dhanith-Randula)
