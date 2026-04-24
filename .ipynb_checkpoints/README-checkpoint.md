# Titanic Survival Prediction — Assignment 2 (COMP 334)

## Overview
This project performs data cleaning, feature engineering, and feature selection on the Titanic dataset to build a foundation for survival prediction models.

## Project Structure
```
titanic_assignment/
├── data/
│   ├── train.csv                  # Raw dataset
│   ├── train_cleaned.csv          # After Part 1
│   ├── train_engineered.csv       # After Part 2
│   └── train_selected.csv         # After Part 3
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb
├── scripts/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   └── feature_selection.py
├── README.md
└── requirements.txt
```

## How to Run

### Option A — Jupyter Notebook (recommended for exploration)
```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook Titanic_Feature_Engineering.ipynb
```

### Option B — Scripts (modular pipeline)
```bash
pip install -r requirements.txt
python scripts/data_cleaning.py
python scripts/feature_engineering.py
python scripts/feature_selection.py
```

## Approach

### Part 1: Data Cleaning
| Column | Missing % | Strategy |
|--------|-----------|----------|
| Age | 19.87% | Median imputation + `Age_Missing` indicator |
| Cabin | 77.10% | Extract Deck letter; mark rest as 'U' |
| Embarked | 0.22% | Mode imputation (2 rows) |

Outliers in `Fare` and `Age` were capped at the 99th percentile.

### Part 2: Feature Engineering
| Feature | Description |
|---------|-------------|
| `FamilySize` | SibSp + Parch + 1 |
| `IsAlone` | 1 if FamilySize == 1 |
| `Title` | Extracted from Name (Mr, Mrs, Miss, Master, Rare) |
| `Deck` | First letter of Cabin |
| `AgeGroup` | Child / Teen / Adult / Senior |
| `FarePerPerson` | Fare / FamilySize |
| `Fare_log` | log1p(Fare) — reduces right skew |
| `FarePerPerson_log` | log1p(FarePerPerson) |
| `Pclass_Fare` | Interaction: Pclass × FarePerPerson |

All nominal categoricals (Sex, Embarked, Title, Deck, AgeGroup) are one-hot encoded.

### Part 3: Feature Selection
- Random Forest (200 trees) used to rank feature importances
- RFE (Recursive Feature Elimination) used for secondary selection
- Final set: union of RF top-20 and RFE selections
- Irrelevant columns dropped: PassengerId, Name, Ticket, Cabin

## Key Findings
- **Sex** is the single strongest survival predictor (females ~74%, males ~19%)
- **Pclass** strongly separates outcomes (1st class 63% survival vs 3rd class 24%)
- **Age** matters — children were prioritized in evacuation
- **Title** efficiently encodes gender + class + age in one feature
- **Fare** is heavily right-skewed; log transformation improves model compatibility
- Travelling alone (`IsAlone`) correlates with lower survival probability

## Author
Gabriel — Egerton University, COMP 334
