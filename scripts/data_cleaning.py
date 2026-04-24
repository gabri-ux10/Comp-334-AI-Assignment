"""
data_cleaning.py
Part 1: Data Cleaning for Titanic Dataset
"""

import pandas as pd
import numpy as np

def load_data(path="data/train.csv"):
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def report_missing(df):
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({"Missing": missing, "Percent(%)": pct})
    print("\n--- Missing Values ---")
    print(report[report["Missing"] > 0])
    return report

def handle_missing_values(df):
    # Age: impute with median (skewed distribution, 177 missing ~20%)
    median_age = df["Age"].median()
    df["Age_Missing"] = df["Age"].isnull().astype(int)  # indicator column
    df["Age"] = df["Age"].fillna(median_age)
    print(f"Age: imputed {df['Age_Missing'].sum()} missing values with median ({median_age})")

    # Cabin: >77% missing — extract Deck or mark as Unknown
    df["Cabin"] = df["Cabin"].fillna("Unknown")

    # Embarked: only 2 missing — fill with mode
    mode_embarked = df["Embarked"].mode()[0]
    df["Embarked"] = df["Embarked"].fillna(mode_embarked)
    print(f"Embarked: filled 2 missing values with mode ('{mode_embarked}')")

    return df

def handle_outliers(df):
    # Cap Fare at 99th percentile
    fare_cap = df["Fare"].quantile(0.99)
    df["Fare"] = df["Fare"].clip(upper=fare_cap)
    print(f"Fare: capped at 99th percentile ({fare_cap:.2f})")

    # Age outliers: cap at 99th percentile (rare extreme ages)
    age_cap = df["Age"].quantile(0.99)
    df["Age"] = df["Age"].clip(upper=age_cap)
    print(f"Age: capped at 99th percentile ({age_cap:.2f})")

    return df

def check_consistency(df):
    # Normalize Sex column (should already be lowercase)
    df["Sex"] = df["Sex"].str.lower().str.strip()
    print(f"Sex unique values: {df['Sex'].unique()}")

    # Remove duplicates
    dups = df.duplicated().sum()
    print(f"Duplicate rows: {dups}")
    df = df.drop_duplicates()

    return df

def clean(path="data/train.csv", out_path="data/train_cleaned.csv"):
    df = load_data(path)
    report_missing(df)
    df = handle_missing_values(df)
    df = handle_outliers(df)
    df = check_consistency(df)
    df.to_csv(out_path, index=False)
    print(f"\nCleaned dataset saved to: {out_path}")
    return df

if __name__ == "__main__":
    clean()
