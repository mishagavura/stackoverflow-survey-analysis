import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

plt.style.use("ggplot")
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["grid.color"] = "#e0e0e0"
FIGDIR = "5_prediction/figures"
CLEAN_PATH = "2_etl/survey_cleaned.csv"

BLUE = "#4472C4"


def explode_multiselect(df, col, top_n):
    all_vals = df[col].dropna().str.split(";").explode().str.strip()
    top = all_vals.value_counts().head(top_n).index.tolist()
    for val in top:
        df[f"{col}_{val}"] = df[col].fillna("").apply(lambda x: int(val in x.split(";")))
    return df, top


def build_features(df):
    print("Building features...")

    df, top_langs = explode_multiselect(df, "LanguageHaveWorkedWith", 15)
    print(f"  Top 15 languages: {top_langs}")

    if "WebframeHaveWorkedWith" in df.columns:
        df, top_fw = explode_multiselect(df, "WebframeHaveWorkedWith", 10)
        print(f"  Top 10 frameworks: {top_fw}")

    if "DatabaseHaveWorkedWith" in df.columns:
        df, top_db = explode_multiselect(df, "DatabaseHaveWorkedWith", 8)
        print(f"  Top 8 databases: {top_db}")

    cat_cols = ["EdLevel", "RemoteWork", "Country"]
    for col in cat_cols:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)

    feature_cols = [c for c in df.columns if any(c.startswith(p) for p in [
        "LanguageHaveWorkedWith_", "WebframeHaveWorkedWith_",
        "DatabaseHaveWorkedWith_", "EdLevel_", "RemoteWork_", "Country_"
    ])]
    if "WorkExp" in df.columns:
        feature_cols.append("WorkExp")
    if "YearsCode" in df.columns:
        feature_cols.append("YearsCode")

    print(f"  Total features: {len(feature_cols)}")
    return df, feature_cols


def plot_confusion(cm, labels, title, filename):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/{filename}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {filename}.png")


def plot_feature_importance(model, feature_names, top_n=20):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    names = [feature_names[i].replace("LanguageHaveWorkedWith_", "Lang: ")
             .replace("WebframeHaveWorkedWith_", "FW: ")
             .replace("DatabaseHaveWorkedWith_", "DB: ")
             .replace("EdLevel_", "Ed: ")
             .replace("RemoteWork_", "Remote: ")
             .replace("Country_", "Country: ")
             for i in indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(indices)), importances[indices], color=BLUE)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Features - Random Forest")
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/11_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 11_feature_importance.png")


if __name__ == "__main__":
    df = pd.read_csv(CLEAN_PATH)
    df = df.dropna(subset=["salary_bracket"])
    print(f"Dataset: {len(df)} rows\n")

    df, feature_cols = build_features(df)

    X = df[feature_cols].fillna(0)
    le = LabelEncoder()
    y = le.fit_transform(df["salary_bracket"])
    labels = le.classes_

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    # baseline: logistic regression
    print("\n=== Logistic Regression (Baseline) ===")
    lr = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    lr_f1 = f1_score(y_test, lr_pred, average="macro")
    print(f"Accuracy: {lr_acc:.4f}")
    print(f"Macro F1: {lr_f1:.4f}")
    print(classification_report(y_test, lr_pred, target_names=labels))
    cm_lr = confusion_matrix(y_test, lr_pred)
    plot_confusion(cm_lr, labels, "Logistic Regression — Confusion Matrix", "10a_cm_logistic")

    # improved: random forest
    print("\n=== Random Forest ===")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred, average="macro")
    print(f"Accuracy: {rf_acc:.4f}")
    print(f"Macro F1: {rf_f1:.4f}")
    print(classification_report(y_test, rf_pred, target_names=labels))
    cm_rf = confusion_matrix(y_test, rf_pred)
    plot_confusion(cm_rf, labels, "Random Forest — Confusion Matrix", "10b_cm_random_forest")
    plot_feature_importance(rf, feature_cols)

    # comparison
    print("\n=== Model Comparison ===")
    comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Accuracy": [lr_acc, rf_acc],
        "Macro F1": [lr_f1, rf_f1]
    })
    print(comparison.to_string(index=False))
    print("\nPrediction complete. Figures saved to 5_prediction/figures/")
