"""
feature_engineering.py
Part 2: Feature Engineering for Titanic Dataset
"""

import pandas as pd
import numpy as np
import re

def create_family_features(df):
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    print("Created: FamilySize, IsAlone")
    return df

def extract_title(df):
    df["Title"] = df["Name"].apply(lambda x: re.search(r",\s*([^\.]+)\.", x).group(1).strip())
    # Consolidate rare titles
    rare = ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
            "Major", "Rev", "Sir", "Jonkheer", "Dona"]
    df["Title"] = df["Title"].replace(rare, "Rare")
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    print(f"Title distribution:\n{df['Title'].value_counts()}")
    return df

def extract_deck(df):
    df["Deck"] = df["Cabin"].apply(
        lambda x: x[0] if (x != "Unknown" and pd.notna(x)) else "U"
    )
    print(f"Deck distribution:\n{df['Deck'].value_counts()}")
    return df

def create_age_groups(df):
    bins = [0, 12, 18, 60, 100]
    labels = ["Child", "Teen", "Adult", "Senior"]
    df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels)
    return df

def create_fare_per_person(df):
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    return df

def encode_categoricals(df):
    # One-hot encode nominal features
    df = pd.get_dummies(df, columns=["Sex", "Embarked", "Title", "Deck", "AgeGroup"], drop_first=False)
    # Pclass is already ordinal (1=high, 3=low) — keep as-is
    print("One-hot encoded: Sex, Embarked, Title, Deck, AgeGroup")
    return df

def create_interaction_features(df):
    # Pclass × Fare
    df["Pclass_Fare"] = df["Pclass"] * df["FarePerPerson"]
    print("Created interaction: Pclass_Fare")
    return df

def apply_transformations(df):
    # Log-transform skewed Fare and FarePerPerson
    df["Fare_log"] = np.log1p(df["Fare"])
    df["FarePerPerson_log"] = np.log1p(df["FarePerPerson"])
    print("Log-transformed: Fare, FarePerPerson")
    return df

def engineer(cleaned_path="data/train_cleaned.csv", out_path="data/train_engineered.csv"):
    df = pd.read_csv(cleaned_path)
    df = create_family_features(df)
    df = extract_title(df)
    df = extract_deck(df)
    df = create_age_groups(df)
    df = create_fare_per_person(df)
    df = apply_transformations(df)
    df = create_interaction_features(df)
    df = encode_categoricals(df)
    df.to_csv(out_path, index=False)
    print(f"\nEngineered dataset saved to: {out_path}")
    print(f"Shape: {df.shape}")
    return df

if __name__ == "__main__":
    engineer()
