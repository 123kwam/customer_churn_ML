"""
Customer Churn Prediction
Introduction to Machine Learning - Assignment

Team: Kwame Sakyi, Paa Kwadwo, Abdul

This script predicts which telecom customers will churn (leave the company).
We use the Iranian Churn dataset. The steps are:
1. Load the data
2. Explore the data (charts + numbers)
3. Clean / preprocess the data
4. Build and train a Random Forest model
5. Test the model with an experiment and look at the results

We picked ONE model (Random Forest) because that is what we are allowed to use.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

# Settings we use everywhere
DATA_FILE = "13 Customer Churn.csv"
FIGURES_DIR = "figures"
TARGET = "Churn"
RANDOM_STATE = 42  # fixed so we get the same results every time we run it

# Make a folder to save the charts in
os.makedirs(FIGURES_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def save_figure(name):
    """Save the current chart into the figures folder and close it."""
    path = os.path.join(FIGURES_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved figure:", path)


def load_data(path):
    """Step 1 - read the CSV file into a pandas DataFrame."""
    df = pd.read_csv(path)
    # The column names have double spaces, so we clean them up a little
    df.columns = [c.strip().replace("  ", " ") for c in df.columns]
    print("Data loaded.")
    print("Shape (rows, columns):", df.shape)
    print("\nColumn names:")
    print(list(df.columns))
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    return df


def explore_data(df):
    """Step 2 - explore the data with numbers and charts."""
    print("\n--- DATA EXPLORATION ---")

    # Basic statistics for all the number columns
    print("\nBasic statistics:")
    print(df.describe())

    # How many customers churned vs stayed
    churn_counts = df[TARGET].value_counts()
    print("\nChurn counts (0 = stayed, 1 = left):")
    print(churn_counts)
    print("Churn rate: %.1f%%" % (100 * df[TARGET].mean()))

    # Chart 1: how many people churned (shows the data is imbalanced)
    plt.figure(figsize=(5, 4))
    sns.countplot(x=TARGET, data=df)
    plt.title("How many customers churned (0 = stayed, 1 = left)")
    plt.xlabel("Churn")
    plt.ylabel("Number of customers")
    save_figure("01_churn_balance.png")

    # Chart 2: correlation heatmap (which columns move together)
    plt.figure(figsize=(11, 9))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True,
                cbar_kws={"shrink": 0.7})
    plt.title("Correlation heatmap of all columns")
    save_figure("02_correlation_heatmap.png")

    # Chart 3: churn rate for customers who complained vs did not
    plt.figure(figsize=(5, 4))
    sns.barplot(x="Complains", y=TARGET, data=df)
    plt.title("Churn rate by complaints")
    plt.xlabel("Complained? (0 = no, 1 = yes)")
    plt.ylabel("Churn rate")
    save_figure("03_churn_by_complains.png")

    # Chart 4: how much customers use the service, split by churn
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=TARGET, y="Seconds of Use", data=df)
    plt.title("Seconds of use, by churn")
    plt.xlabel("Churn (0 = stayed, 1 = left)")
    plt.ylabel("Seconds of use")
    save_figure("04_usage_by_churn.png")

    # Print a couple of the most interesting findings
    print("\nChurn rate by complaints:")
    print(df.groupby("Complains")[TARGET].mean())
    print("\nCorrelation of each column with churn:")
    print(df.corr()[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False))


def clean_data(df):
    """Steps 3-4 - clean and preprocess the data. Each step is explained."""
    print("\n--- DATA CLEANING / PREPROCESSING ---")
    rows_before = len(df)

    # 1) Drop duplicate rows.
    #    Reason: the same row repeated can bias the model and leak between
    #    the training and test sets, so we remove them.
    df = df.drop_duplicates()
    print("Dropped %d duplicate rows (%d -> %d)." %
          (rows_before - len(df), rows_before, len(df)))

    # 2) Drop the 'Age Group' column.
    #    Reason: 'Age' and 'Age Group' carry the exact same information
    #    (Age Group is just Age put into bins), so keeping both is pointless.
    if "Age Group" in df.columns:
        df = df.drop(columns=["Age Group"])
        print("Dropped 'Age Group' column (same info as 'Age').")

    # 3) We do NOT scale the numbers.
    #    Reason: Random Forest splits columns at thresholds, so the size of
    #    the numbers does not matter to it. Scaling would not change anything.
    print("No scaling done - Random Forest does not need it.")

    # 4) No encoding needed - every column is already a number.
    print("No encoding needed - all columns are already numeric.")

    return df


def make_X_y(df):
    """Split the data into features (X) and the target (y)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def train_and_evaluate(X, y):
    """Steps 5-8 - build the model, run the experiment, show the results."""
    print("\n--- MODEL TRAINING AND EVALUATION ---")

    # Step 6: split into training and test data.
    # We use stratify=y so both sets keep the same 15.7% churn rate.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    print("Training rows:", len(X_train), " Test rows:", len(X_test))

    # Step 5 + 7: build and train the Random Forest model.
    # class_weight='balanced' tells the model to pay more attention to the
    # rare customers who churn, because they are the minority.
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    # First we check the model with cross-validation on the training data.
    # This is our experiment: 5-fold stratified cross-validation.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print("\nCross-validation on training data (5 folds):")
    print("  F1 score:  mean %.3f  (each fold: %s)" %
          (cv_f1.mean(), np.round(cv_f1, 3)))
    print("  ROC-AUC:   mean %.3f  (each fold: %s)" %
          (cv_auc.mean(), np.round(cv_auc, 3)))

    # Now train on all the training data and test on the held-out test set.
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Step 8: the scores on the test set.
    # We look at several metrics because accuracy alone is misleading when
    # the data is imbalanced.
    print("\nScores on the test set:")
    print("  Accuracy:  %.3f" % accuracy_score(y_test, y_pred))
    print("  Precision: %.3f" % precision_score(y_test, y_pred))
    print("  Recall:    %.3f" % recall_score(y_test, y_pred))
    print("  F1 score:  %.3f" % f1_score(y_test, y_pred))
    print("  ROC-AUC:   %.3f" % roc_auc_score(y_test, y_proba))
    print("\nFull classification report:")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Left"]))

    # Chart 5: confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Left"],
                yticklabels=["Stayed", "Left"])
    plt.title("Confusion matrix (test set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_figure("05_confusion_matrix.png")

    # Chart 6: ROC curve
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("ROC curve")
    save_figure("06_roc_curve.png")

    # Chart 7: Precision-Recall curve (better for imbalanced data)
    PrecisionRecallDisplay.from_predictions(y_test, y_proba)
    plt.title("Precision-Recall curve")
    save_figure("07_precision_recall_curve.png")

    # Chart 8: feature importance (which columns matter most)
    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh")
    plt.title("Which features matter most (Random Forest)")
    plt.xlabel("Importance")
    save_figure("08_feature_importance.png")

    print("\nFeature importance (most important first):")
    print(importances.sort_values(ascending=False))

    return model


def main():
    """Run all the steps in order."""
    df = load_data(DATA_FILE)
    explore_data(df)
    df = clean_data(df)
    X, y = make_X_y(df)
    train_and_evaluate(X, y)
    print("\nDone. All charts are in the '%s' folder." % FIGURES_DIR)


if __name__ == "__main__":
    main()
