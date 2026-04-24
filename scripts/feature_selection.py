"""
feature_selection.py
Part 3: Feature Selection for Titanic Dataset
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DROP_COLS = ["PassengerId", "Name", "Ticket", "Cabin"]

def drop_irrelevant(df):
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped: {cols_to_drop}")
    return df

def remove_high_correlation(df, target="Survived", threshold=0.95):
    # Only numeric columns
    num_df = df.select_dtypes(include=[np.number]).drop(columns=[target], errors="ignore")
    corr_matrix = num_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    print(f"High-correlation drop (threshold={threshold}): {to_drop}")
    df = df.drop(columns=to_drop, errors="ignore")
    return df

def feature_importance(df, target="Survived"):
    df_clean = df.dropna()
    X = df_clean.select_dtypes(include=[np.number]).drop(columns=[target], errors="ignore")
    y = df_clean[target]

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)

    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\n--- Feature Importances (Random Forest) ---")
    print(imp.head(20))

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    imp.head(20).plot(kind="barh", ax=ax, color="steelblue")
    ax.invert_yaxis()
    ax.set_title("Top 20 Feature Importances (Random Forest)")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig("data/feature_importance.png", dpi=100)
    print("Saved: data/feature_importance.png")

    return imp, X.columns.tolist()

def rfe_selection(df, target="Survived", n_features=15):
    df_clean = df.dropna()
    X = df_clean.select_dtypes(include=[np.number]).drop(columns=[target], errors="ignore")
    y = df_clean[target]

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rfe = RFE(estimator=rf, n_features_to_select=n_features)
    rfe.fit(X, y)

    selected = X.columns[rfe.support_].tolist()
    print(f"\nRFE selected {n_features} features: {selected}")
    return selected

def select(engineered_path="data/train_engineered.csv", out_path="data/train_selected.csv"):
    df = pd.read_csv(engineered_path)
    df = drop_irrelevant(df)
    df = remove_high_correlation(df)
    imp, all_features = feature_importance(df)
    rfe_feats = rfe_selection(df)

    # Keep features that appear in top-20 importance OR selected by RFE
    top20 = imp.head(20).index.tolist()
    final_features = list(set(top20 + rfe_feats + ["Survived"]))
    final_features = [f for f in final_features if f in df.columns]

    df_selected = df[final_features]
    df_selected.to_csv(out_path, index=False)
    print(f"\nFinal selected dataset saved to: {out_path}")
    print(f"Features kept: {[f for f in final_features if f != 'Survived']}")
    return df_selected

if __name__ == "__main__":
    select()
