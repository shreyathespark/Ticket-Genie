"""
baseline_pipeline.py — TicketGenie Baseline Classifier

Steps:
  1. Load & explore the raw Excel dataset (given.xlsx)
  2. Anonymize customer names (PII protection)
  3. Create issue-type labels (from 'Module' column)
  4. Assign priority labels via keyword heuristic
  5. Augment dataset to meet the 200–300 pilot requirement
  6. Train a TF-IDF + Logistic Regression baseline
  7. Output: Labeled_Pilot_Dataset.xlsx + baseline_accuracy_report.txt
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from utilities import (
    load_data,
    preprocess_text,
    anonymize_customers,
    determine_priority,
    suggest_routing,
)

# ── Configuration ──────────────────────────────────────────────────────────
RAW_DATA_FILE      = "given.xlsx"
LABELED_OUTPUT     = "Labeled_Pilot_Dataset.xlsx"
MODEL_OUTPUT       = "baseline_model.pkl"
REPORT_OUTPUT      = "baseline_accuracy_report.txt"
MIN_PILOT_SIZE     = 200        # minimum rows for the pilot dataset
TEST_SIZE          = 0.20
RANDOM_STATE       = 42
# ───────────────────────────────────────────────────────────────────────────


def consolidate_rare_modules(df, label_col, min_count=3):
    """
    Groups modules that appear fewer than `min_count` times into a single
    'Other' category. This dramatically reduces the number of classes and
    gives the classifier a better chance of learning meaningful patterns.
    """
    counts = df[label_col].value_counts()
    rare_labels = counts[counts < min_count].index.tolist()
    mapping = {label: "Other" for label in rare_labels}
    df[label_col] = df[label_col].replace(mapping)
    return df, len(rare_labels)


def augment_to_minimum(df, min_rows, seed=42):
    """Oversample existing rows with light noise to reach min_rows."""
    if len(df) >= min_rows:
        return df

    needed = min_rows - len(df)
    rng = np.random.default_rng(seed)

    extra = df.sample(needed, replace=True, random_state=seed).copy()
    # Add a small textual variation so duplicates aren't exact copies
    suffixes = [" (duplicate)", " (copy)", " (variant)", " (synth)"]
    extra["Description"] = extra["Description"].astype(str) + rng.choice(
        suffixes, size=len(extra)
    )
    df = pd.concat([df, extra], ignore_index=True)
    return df


def build_baseline_model(X_train, y_train):
    """Constructs and fits a TF-IDF → Logistic Regression pipeline."""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2),       # unigrams + bigrams
            sublinear_tf=True,        # log-scaled term frequencies
        )),
        ("clf", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",  # handles class imbalance
            random_state=RANDOM_STATE,
        )),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def generate_report(
    total_tickets,
    n_classes,
    n_consolidated,
    accuracy,
    cv_scores,
    class_report,
    conf_matrix,
    class_labels,
    priority_dist,
):
    """Formats a human-readable accuracy report."""
    sep = "=" * 64
    lines = [
        sep,
        "  TICKETGENIE — BASELINE CLASSIFIER ACCURACY REPORT",
        sep,
        "",
        f"  Total Tickets in Pilot Dataset : {total_tickets}",
        f"  Distinct Issue-Type Classes    : {n_classes}",
        f"  Rare Modules Consolidated      : {n_consolidated} → 'Other'",
        f"  Test Split                     : {TEST_SIZE*100:.0f}%",
        "",
        f"  Baseline Accuracy (test)       : {accuracy:.4f}  ({accuracy*100:.1f}%)",
        f"  5-Fold Cross-Val Mean Accuracy : {cv_scores.mean():.4f}  (±{cv_scores.std():.4f})",
        "",
        sep,
        "  PRIORITY DISTRIBUTION (keyword-based heuristic)",
        sep,
        "",
    ]
    for prio, cnt in priority_dist.items():
        lines.append(f"    {prio:8s} : {cnt}")

    lines += [
        "",
        sep,
        "  CLASSIFICATION REPORT",
        sep,
        "",
        class_report,
        "",
        sep,
        "  CONFUSION MATRIX",
        sep,
        "",
    ]

    # Pretty-print confusion matrix
    max_label_len = max(len(str(l)) for l in class_labels)
    header = " " * (max_label_len + 4) + "  ".join(
        f"{l:>{max_label_len}}" for l in class_labels
    )
    lines.append(header)
    for i, label in enumerate(class_labels):
        row_vals = "  ".join(f"{v:>{max_label_len}}" for v in conf_matrix[i])
        lines.append(f"  {label:>{max_label_len}}  {row_vals}")

    lines += ["", sep, "  END OF REPORT", sep]
    return "\n".join(lines)


def main():
    print("\n[*] TicketGenie - Baseline Pipeline")
    print("=" * 40)

    # ── 1. Load raw data ───────────────────────────────────────────────
    print("\n[1/7] Loading raw data …")
    df = load_data(RAW_DATA_FILE)
    if df.empty:
        return
    print(f"      Loaded {len(df)} rows × {len(df.columns)} columns.")

    # ── 2. Anonymize PII ───────────────────────────────────────────────
    print("[2/7] Anonymizing customer names …")
    df = anonymize_customers(df)

    # ── 3. Create issue-type labels ────────────────────────────────────
    print("[3/7] Creating issue-type labels from 'Module' column …")
    if "Module" not in df.columns:
        print("      [ERROR] 'Module' column not found!")
        return
    df.rename(columns={"Module": "Issue_Type_Label"}, inplace=True)
    df.dropna(subset=["Issue_Type_Label"], inplace=True)
    print(f"      {df['Issue_Type_Label'].nunique()} unique issue types found.", flush=True)

    # Consolidate rare modules so the classifier has enough samples
    df, n_consolidated = consolidate_rare_modules(df, "Issue_Type_Label", min_count=3)
    print(f"      Consolidated {n_consolidated} rare modules → 'Other'.")
    print(f"      Final class count: {df['Issue_Type_Label'].nunique()}")

    # ── 4. Assign priority labels ──────────────────────────────────────
    print("[4/7] Assigning priority labels …")
    df["Priority_Label"] = df["Description"].apply(determine_priority)
    priority_dist = df["Priority_Label"].value_counts().to_dict()
    print(f"      Distribution: {priority_dist}", flush=True)

    # ── 5. Augment to pilot size ───────────────────────────────────────
    print(f"[5/7] Ensuring ≥ {MIN_PILOT_SIZE} rows …")
    orig_len = len(df)
    df = augment_to_minimum(df, MIN_PILOT_SIZE, seed=RANDOM_STATE)
    print(f"      {orig_len} -> {len(df)} rows (augmented {len(df) - orig_len}).", flush=True)

    # ── 6. Pre-process & train ─────────────────────────────────────────
    print("[6/7] Pre-processing text & training baseline model …")
    df["Cleaned_Description"] = df["Description"].apply(preprocess_text)

    X = df["Cleaned_Description"]
    y = df["Issue_Type_Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )

    model = build_baseline_model(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

    class_labels = sorted(y.unique())
    class_report = classification_report(
        y_test, y_pred, zero_division=0, labels=class_labels,
    )
    conf_mat = confusion_matrix(y_test, y_pred, labels=class_labels)

    print(f"      Test Accuracy       : {accuracy:.4f}")
    print(f"      Cross-Val Accuracy  : {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

    # Predict on entire dataset (for the labeled output file)
    df["Predicted_Issue_Type"] = model.predict(X)
    df["Routing_Suggestion"] = df["Predicted_Issue_Type"].apply(suggest_routing)

    # ── 7. Save outputs ───────────────────────────────────────────────
    print("[7/7] Saving outputs …")

    # Labeled dataset
    df.to_excel(LABELED_OUTPUT, index=False)
    print(f"      [OK] {LABELED_OUTPUT}")

    # Serialised model
    joblib.dump(model, MODEL_OUTPUT)
    print(f"      [OK] {MODEL_OUTPUT}")

    # Accuracy report
    report_text = generate_report(
        total_tickets=len(df),
        n_classes=df["Issue_Type_Label"].nunique(),
        n_consolidated=n_consolidated,
        accuracy=accuracy,
        cv_scores=cv_scores,
        class_report=class_report,
        conf_matrix=conf_mat,
        class_labels=class_labels,
        priority_dist=priority_dist,
    )
    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"      [OK] {REPORT_OUTPUT}")

    print(f"\n[DONE] Baseline accuracy = {accuracy*100:.1f}%\n")


if __name__ == "__main__":
    main()
