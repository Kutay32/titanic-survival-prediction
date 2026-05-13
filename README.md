# 🚢 Titanic Survival Prediction

A machine learning solution for the classic [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/overview). This project predicts which passengers survived the Titanic shipwreck using a Random Forest classifier with engineered features, achieving **~83% cross-validation accuracy**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Model](#model)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

The sinking of the RMS Titanic is one of the most infamous shipwrecks in history. On April 15, 1912, the Titanic sank after colliding with an iceberg, killing 1502 out of 2224 passengers and crew.

This project builds a predictive model that answers the question: **"What sorts of people were more likely to survive?"** using passenger data such as name, age, gender, socio-economic class, etc.

---

## Dataset

The data comes from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data) and consists of two CSV files:

| File | Description | Rows |
|------|-------------|------|
| `train.csv` | Training set with survival labels | 891 |
| `test.csv` | Test set without survival labels | 418 |

### Raw Features

| Feature | Description | Type |
|---------|-------------|------|
| `PassengerId` | Unique ID for each passenger | Integer |
| `Survived` | Survival indicator (0 = No, 1 = Yes) | Binary |
| `Pclass` | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) | Categorical |
| `Name` | Full name of the passenger | String |
| `Sex` | Gender | Categorical |
| `Age` | Age in years | Continuous |
| `SibSp` | Number of siblings/spouses aboard | Integer |
| `Parch` | Number of parents/children aboard | Integer |
| `Ticket` | Ticket number | String |
| `Fare` | Passenger fare | Continuous |
| `Cabin` | Cabin number | String |
| `Embarked` | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) | Categorical |

---

## Feature Engineering

The preprocessing pipeline applies the following transformations:

### 1. Title Extraction
Titles are extracted from the `Name` field using regex. Rare titles are consolidated:

```
Mr, Mrs, Miss, Master  →  kept as-is
Mlle, Ms               →  Miss
Mme                    →  Mrs
All others (Dr, Rev…)  →  Rare
```

### 2. Family Size
Two new features are derived from `SibSp` and `Parch`:

- **`FamilySize`** = `SibSp` + `Parch` + 1
- **`IsAlone`** = 1 if `FamilySize` == 1, else 0

### 3. Missing Value Imputation

| Feature | Strategy | Value |
|---------|----------|-------|
| `Age` | Median | ~28 |
| `Fare` | Median | ~14.45 |
| `Embarked` | Mode | S (Southampton) |

### 4. Encoding
Categorical features (`Sex`, `Embarked`, `Title`) are label-encoded to numerical values.

### 5. Dropped Features
`PassengerId`, `Name`, `Ticket`, and `Cabin` are dropped as they are either identifiers or have too many missing values to be useful without further engineering.

---

## Model

| Parameter | Value |
|-----------|-------|
| Algorithm | `RandomForestClassifier` (scikit-learn) |
| Number of Estimators | 100 |
| Max Depth | 5 |
| Random State | 42 |
| Validation | 5-fold cross-validation |

---

## Results

| Metric | Score |
|--------|-------|
| **Cross-Validation Accuracy** | **83.05% (±3.16%)** |

The model generalises reasonably well across folds, with low variance between splits.

---

## Project Structure

```
.
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── titanic_model.py       # Main pipeline script (preprocessing + training + prediction)
├── train.csv              # Training data (891 rows)
├── test.csv               # Test data (418 rows)
├── submission.csv          # Generated Kaggle submission file
└── venv/                  # Python virtual environment (not committed)
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/titanic-survival-prediction.git
   cd titanic-survival-prediction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # macOS / Linux
   # venv\Scripts\activate       # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Run the full pipeline (preprocess → train → predict → save submission):

```bash
python titanic_model.py
```

**Expected output:**
```
Loading data...
Preprocessing data...
Training model...
Cross-Validation Accuracy: 0.8305 (+/- 0.0316)
Predicting on test set...
Submission saved to 'submission.csv'
```

The generated `submission.csv` can be uploaded directly to the [Kaggle Titanic competition page](https://www.kaggle.com/competitions/titanic/submit).

---

## Future Improvements

- 🔬 **Advanced feature engineering** — bin `Age`/`Fare`, extract deck from `Cabin`, parse ticket prefixes
- 🧪 **Model experimentation** — try Gradient Boosting, XGBoost, LightGBM, or stacking ensembles
- 📊 **Hyperparameter tuning** — use `GridSearchCV` or `Optuna` for systematic optimisation
- 📈 **Exploratory Data Analysis** — add Jupyter notebooks with visualisations
- 🧹 **Pipeline refactor** — use `sklearn.pipeline.Pipeline` for cleaner, reproducible workflows

---

## License

This project is open source and available under the [MIT License](LICENSE).
