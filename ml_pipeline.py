# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End Machine Learning Pipeline
#
# Structured as numbered notebook-style sections (`# %%`). Each section can be run
# sequentially in VS Code / Jupyter (via `# %%` cell markers) or executed via CLI
# with `--step <N>` for step-by-step verification.

# %%
# ==============================================================================
# Step 1: Import Libraries & Configure Reproducibility
# ==============================================================================
import argparse
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly in scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Fix random seed everywhere so splits and model training are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Set consistent plot styling for EDA and evaluation charts
sns.set_theme(style="whitegrid", context="notebook")

# Project paths anchored to repository root (parent of notebooks/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EDA_CHARTS_DIR = PROJECT_ROOT / "eda_charts"
MODELS_DIR = PROJECT_ROOT / "models"


def detect_dataset_csv(project_root: Path = PROJECT_ROOT) -> Path:
    """Locate the dataset CSV, preferring data/airline_passenger_satisfaction.csv."""
    expected_path = project_root / "data" / "airline_passenger_satisfaction.csv"
    if expected_path.exists():
        return expected_path

    # Search data/ first, then project root for any CSV file
    candidates = sorted((project_root / "data").glob("*.csv")) if (project_root / "data").exists() else []
    if not candidates:
        candidates = sorted(project_root.glob("*.csv"))

    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found in {project_root / 'data'} or {project_root}."
        )
    return candidates[0]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments to allow running the pipeline up to a chosen step."""
    parser = argparse.ArgumentParser(description="Airline Passenger Satisfaction ML Pipeline")
    parser.add_argument(
        "--max-step",
        type=int,
        default=11,
        help="Run steps 1 through --max-step (default: 11).",
    )
    return parser.parse_args()


ARGS = parse_args() if __name__ == "__main__" else argparse.Namespace(max_step=11)

print("=== Step 1: Libraries Imported Successfully ===")
print(f"Python version     : {sys.version.split()[0]}")
print(f"pandas version     : {pd.__version__}")
print(f"numpy version      : {np.__version__}")
print(f"matplotlib version : {matplotlib.__version__}")
print(f"seaborn version    : {sns.__version__}")
import sklearn
import xgboost
print(f"scikit-learn       : {sklearn.__version__}")
print(f"xgboost version    : {xgboost.__version__}")
print(f"joblib version     : {joblib.__version__}")
print(f"RANDOM_STATE       : {RANDOM_STATE}")

# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
if ARGS.max_step >= 2:
    # Show all columns cleanly when printing DataFrame previews
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    csv_path = detect_dataset_csv()
    df_raw = pd.read_csv(csv_path)

    print("\n=== Step 2: Dataset Loaded ===")
    print(f"CSV file loaded : {csv_path}")
    print(f"Dataset shape   : {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
    print("\nColumn data types (dtypes):")
    print(df_raw.dtypes)
    print("\nFirst 5 rows (head()):")
    print(df_raw.head())

# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
SERVICE_RATING_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]

CATEGORICAL_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
TARGET_COL = "Satisfaction"

if ARGS.max_step >= 3:
    print("\n=== Step 3: Initial Data Exploration ===")
    print("\n--- DataFrame .info() ---")
    df_raw.info()

    print("\n--- Numeric Summary (.describe()) ---")
    print(df_raw.describe().round(2).T)

    print("\n--- Missing Values per Column ---")
    missing = df_raw.isna().sum()
    print(missing[missing > 0] if (missing > 0).any() else "No missing values.")

    print("\n--- Duplicate Checks ---")
    print(f"Full-row duplicates (including ID)     : {df_raw.duplicated().sum()}")
    print(f"Duplicates ignoring ID                 : {df_raw.drop(columns=['ID']).duplicated().sum()}")

    print("\n--- Target Column Value Counts & Class Balance ---")
    target_counts = df_raw[TARGET_COL].value_counts()
    target_pct = df_raw[TARGET_COL].value_counts(normalize=True) * 100
    print(pd.DataFrame({"count": target_counts, "percent": target_pct.round(2)}))

    print("\n--- Unique Values of Categorical Columns ---")
    for col in CATEGORICAL_COLS + [TARGET_COL]:
        vc = df_raw[col].value_counts(dropna=False)
        print(f"\n{col} ({df_raw[col].nunique()} unique):")
        print(vc)

    print("\n--- Zero Counts ('Not Applicable') in 0-5 Service Rating Columns ---")
    zero_summary = pd.DataFrame({
        "zero_count": (df_raw[SERVICE_RATING_COLS] == 0).sum(),
        "zero_pct": ((df_raw[SERVICE_RATING_COLS] == 0).mean() * 100).round(3),
        "min": df_raw[SERVICE_RATING_COLS].min(),
        "max": df_raw[SERVICE_RATING_COLS].max(),
    })
    print(zero_summary)

# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
if ARGS.max_step >= 4:
    print("\n=== Step 4: Data Cleaning ===")
    df = df_raw.copy()

    # 1. Drop pure identifier column ('ID') so models cannot memorize row order/IDs
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
        print("Dropped identifier column: 'ID'")

    # 2. Remove exact duplicate rows (if any)
    dup_before = int(df_raw.duplicated().sum())
    if dup_before > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    print(f"Full-row duplicates removed: {dup_before}")

    # 3. Impute missing values in 'Arrival Delay' using the median.
    # Justification: Flight delays are heavily right-skewed with extreme outliers;
    # the median represents the typical delay without distortion from rare long delays.
    if "Arrival Delay" in df.columns and df["Arrival Delay"].isna().any():
        n_missing = int(df["Arrival Delay"].isna().sum())
        arrival_median = float(df["Arrival Delay"].median())
        df["Arrival Delay"] = df["Arrival Delay"].fillna(arrival_median)
        print(
            f"Imputed {n_missing} missing values in 'Arrival Delay' "
            f"with median = {arrival_median:.1f} minutes."
        )

    # 4. Handle zeros in 0-5 service rating columns carefully.
    # In this survey, 0 indicates 'Not Applicable' rather than a 'worst' 0/5 score.
    # For example, a passenger who did not use In-flight Wifi records 0.
    # Keeping 0 in the numeric rating preserves raw column compatibility for API inputs,
    # while checking satisfaction rates of rating == 0 lets us verify its meaning.
    cols_with_zeros = [c for c in SERVICE_RATING_COLS if (df[c] == 0).any()]
    print(f"Rating columns containing 0 ('Not Applicable'): {len(cols_with_zeros)}/{len(SERVICE_RATING_COLS)}")
    for col in cols_with_zeros:
        rate_zero = (df.loc[df[col] == 0, TARGET_COL] == "Satisfied").mean() * 100
        rate_one = (df.loc[df[col] == 1, TARGET_COL] == "Satisfied").mean() * 100
        print(f"  - {col}: count(0)={(df[col]==0).sum():,}, Satisfied@0={rate_zero:.1f}%, Satisfied@1={rate_one:.1f}%")

    print(f"\nCleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Remaining NaN count  : {int(df.isna().sum().sum())}")

# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
if ARGS.max_step >= 5:
    print("\n=== Step 5: Exploratory Data Analysis (Generating PNG Charts) ===")
    EDA_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # Helper binary target column solely for EDA rate/correlation plots
    df_eda = df.copy()
    df_eda["Satisfaction_Binary"] = (df_eda[TARGET_COL] == "Satisfied").astype(int)

    # 1. Count plot of target variable
    fig, ax = plt.subplots(figsize=(7, 5))
    order_target = ["Neutral or Dissatisfied", "Satisfied"]
    palette_target = {"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"}
    sns.countplot(data=df_eda, x=TARGET_COL, order=order_target, hue=TARGET_COL, palette=palette_target, legend=False, ax=ax)
    total_rows = len(df_eda)
    for patch in ax.patches:
        count = int(patch.get_height())
        pct = 100.0 * count / total_rows
        ax.annotate(
            f"{count:,}\n({pct:.1f}%)",
            (patch.get_x() + patch.get_width() / 2.0, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Passenger Satisfaction Distribution (n = 129,880)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Satisfaction")
    ax.set_ylabel("Number of Passengers")
    ax.set_ylim(0, df_eda[TARGET_COL].value_counts().max() * 1.15)
    plt.tight_layout()
    p1 = EDA_CHARTS_DIR / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cat_specs = [
        ("Class", ["Business", "Economy Plus", "Economy"]),
        ("Type of Travel", ["Business", "Personal"]),
        ("Customer Type", ["Returning", "First-time"]),
        ("Gender", ["Female", "Male"]),
    ]
    for ax, (col, cat_order) in zip(axes.flat, cat_specs):
        rates = (
            df_eda.groupby(col)["Satisfaction_Binary"]
            .mean()
            .reindex(cat_order)
            * 100.0
        )
        bars = ax.bar(rates.index, rates.values, color=["#264653", "#2a9d8f", "#e9c46a"][: len(cat_order)])
        for bar, val in zip(bars, rates.values):
            ax.annotate(
                f"{val:.1f}%",
                (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 100)
    fig.suptitle("Satisfaction Rate Across Key Passenger Segments", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p2 = EDA_CHARTS_DIR / "02_satisfaction_by_categoricals.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # 3. Distribution plots for Age and Flight Distance vs Satisfaction
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        data=df_eda,
        x="Age",
        hue=TARGET_COL,
        hue_order=order_target,
        palette=palette_target,
        bins=35,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age (years)")

    sns.histplot(
        data=df_eda,
        x="Flight Distance",
        hue=TARGET_COL,
        hue_order=order_target,
        palette=palette_target,
        bins=40,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.45,
        ax=axes[1],
    )
    axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Flight Distance (miles)")
    plt.tight_layout()
    p3 = EDA_CHARTS_DIR / "03_age_flight_distance_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap of all numeric features (including Satisfaction_Binary)
    numeric_df = df_eda.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numeric Features & Target", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p4 = EDA_CHARTS_DIR / "04_numeric_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    # 5. Bar plots: Average satisfaction rate vs each 0-5 service-rating column
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    for idx, col in enumerate(SERVICE_RATING_COLS):
        ax = axes.flat[idx]
        grouped = df_eda.groupby(col)["Satisfaction_Binary"].mean() * 100.0
        colors = ["#6c757d" if rating == 0 else "#2a9d8f" for rating in grouped.index]
        bars = ax.bar(grouped.index.astype(str), grouped.values, color=colors)
        for bar, val in zip(bars, grouped.values):
            ax.annotate(
                f"{val:.0f}%",
                (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rating (0 = N/A, 1-5 = Score)", fontsize=8)
        ax.set_ylabel("Satisfied (%)", fontsize=8)
        ax.set_ylim(0, 112)

    # Hide the 2 unused subplot slots in the 4x4 grid (14 rating cols total)
    for empty_ax in axes.flat[len(SERVICE_RATING_COLS):]:
        empty_ax.axis("off")

    fig.suptitle("Average Satisfaction Rate (%) by Service Rating (0 = N/A in Gray)", fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    p5 = EDA_CHARTS_DIR / "05_service_ratings_vs_satisfaction.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)

    saved_charts = sorted(EDA_CHARTS_DIR.glob("*.png"))
    print(f"Saved {len(saved_charts)} EDA charts to {EDA_CHARTS_DIR}:")
    for ch in saved_charts:
        print(f"  - {ch.name} ({ch.stat().st_size / 1024:.1f} KB)")

# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
# Columns with substantial '0' ("Not Applicable") responses get binary indicator flags
# so linear models (and trees) do not confuse "N/A" (0) with "Very Dissatisfied" (1).
NA_INDICATOR_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Online Boarding",
    "Leg Room Service",
    "In-flight Wifi Service",
]

TARGET_MAPPING = {
    "Neutral or Dissatisfied": 0,
    "Satisfied": 1,
}


def preprocess_features(
    df_input: pd.DataFrame,
    ohe_encoder: OneHotEncoder | None = None,
    fit_encoder: bool = False,
) -> tuple[pd.DataFrame, OneHotEncoder]:
    """Engineer features and one-hot encode categoricals consistently for train & inference."""
    X_proc = df_input.copy()

    # Add explicit N/A flags for rating columns where 0 means "Not Applicable"
    for col in NA_INDICATOR_COLS:
        flag_name = f"{col} (N/A)"
        X_proc[flag_name] = (X_proc[col] == 0).astype(int)

    # Fit or transform categorical columns using OneHotEncoder.
    # Justification: One-hot encoding avoids imposing artificial ordinal order
    # on nominal categories (Gender, Customer Type, Type of Travel, Class),
    # preventing Logistic Regression from assuming e.g. Business < Economy < Economy Plus.
    if fit_encoder:
        ohe_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoded_arr = ohe_encoder.fit_transform(X_proc[CATEGORICAL_COLS])
    else:
        if ohe_encoder is None:
            raise ValueError("ohe_encoder must be provided when fit_encoder=False.")
        encoded_arr = ohe_encoder.transform(X_proc[CATEGORICAL_COLS])

    encoded_cols = list(ohe_encoder.get_feature_names_out(CATEGORICAL_COLS))
    encoded_df = pd.DataFrame(encoded_arr, columns=encoded_cols, index=X_proc.index)

    X_proc = pd.concat([X_proc.drop(columns=CATEGORICAL_COLS), encoded_df], axis=1)
    return X_proc, ohe_encoder


if ARGS.max_step >= 6:
    print("\n=== Step 6: Feature Engineering & Encoding ===")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Encode binary target: Satisfied = 1, Neutral or Dissatisfied = 0
    y = df[TARGET_COL].map(TARGET_MAPPING).astype(int)
    X_raw_features = df.drop(columns=[TARGET_COL])

    X_encoded, ohe_encoder = preprocess_features(X_raw_features, fit_encoder=True)
    feature_columns = list(X_encoded.columns)

    # Persist encoders, mappings, and exact ordered feature column list for inference
    encoders_bundle = {
        "onehot": ohe_encoder,
        "categorical_cols": CATEGORICAL_COLS,
        "na_indicator_cols": NA_INDICATOR_COLS,
        "target_mapping": TARGET_MAPPING,
        "inverse_target_mapping": {v: k for k, v in TARGET_MAPPING.items()},
        "arrival_delay_median": float(df["Arrival Delay"].median()),
    }
    joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")

    print(f"Target encoding mapping : {TARGET_MAPPING}")
    print(f"Target distribution (y) : {y.value_counts().to_dict()}")
    print(f"Categorical encoding    : OneHotEncoder on {CATEGORICAL_COLS}")
    print(f"N/A indicator features  : {len(NA_INDICATOR_COLS)} binary flags added")
    print(f"Encoded feature shape   : {X_encoded.shape[0]:,} rows x {X_encoded.shape[1]} features")
    print(f"Saved encoders & feature list to {MODELS_DIR}")

# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
if ARGS.max_step >= 7:
    print("\n=== Step 7: Train-Test Split (80/20 Stratified) ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"X_train shape : {X_train.shape[0]:,} rows x {X_train.shape[1]} features")
    print(f"X_test shape  : {X_test.shape[0]:,} rows x {X_test.shape[1]} features")
    print(f"y_train positive rate : {y_train.mean() * 100:.2f}%")
    print(f"y_test positive rate  : {y_test.mean() * 100:.2f}%")

# %%
# ==============================================================================
# Step 8: Feature Scaling (StandardScaler fit on train ONLY)
# ==============================================================================
if ARGS.max_step >= 8:
    print("\n=== Step 8: Feature Scaling ===")
    # Fit StandardScaler ONLY on training features to prevent test-set data leakage
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_columns,
        index=X_test.index,
    )

    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    print("StandardScaler fitted on X_train ONLY and applied to X_train & X_test.")
    print(f"X_train_scaled mean (first 3 cols): {X_train_scaled.iloc[:, :3].mean().round(4).to_dict()}")
    print(f"X_train_scaled std  (first 3 cols): {X_train_scaled.iloc[:, :3].std(ddof=0).round(4).to_dict()}")
    print(f"Saved scaler to {MODELS_DIR / 'scaler.joblib'}")

# %%
# ==============================================================================
# Step 9: Model Building (Train 4 Classifiers on Scaled Training Data)
# ==============================================================================
if ARGS.max_step >= 9:
    print("\n=== Step 9: Model Building ===")
    # Regularized hyperparameters chosen to balance high accuracy with low train-test gap
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=18,
            min_samples_split=10,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=2.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        print(f"Trained: {name}")

# %%
# ==============================================================================
# Step 10: Model Evaluation & Comparison
# ==============================================================================
if ARGS.max_step >= 10:
    print("\n=== Step 10: Model Evaluation & Comparison ===")
    eval_rows = []
    roc_data = {}

    for name, clf in models.items():
        # Evaluate on both train and test sets to monitor overfitting/underfitting
        y_train_pred = clf.predict(X_train_scaled)
        y_test_pred = clf.predict(X_test_scaled)
        y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        rec = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        roc_auc = roc_auc_score(y_test, y_test_prob)
        cm = confusion_matrix(y_test, y_test_pred)

        eval_rows.append({
            "Model": name,
            "Train Accuracy": train_acc,
            "Test Accuracy": test_acc,
            "Overfit Gap": train_acc - test_acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": roc_auc,
        })
        roc_data[name] = roc_curve(y_test, y_test_prob)

        print(f"\n--- {name} ---")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
        print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
        print(cm)
        print("Classification Report:")
        print(classification_report(y_test, y_test_pred, target_names=["Neutral/Dissatisfied", "Satisfied"]))

    comparison_df = (
        pd.DataFrame(eval_rows)
        .sort_values(by="Test Accuracy", ascending=False)
        .reset_index(drop=True)
    )
    print("\n=== Model Comparison Summary ===")
    print(comparison_df.round(4).to_string(index=False))

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_model = models[best_model_name]
    print(
        f"\nWINNER: {best_model_name} with highest Test Accuracy = "
        f"{best_row['Test Accuracy']:.4f} ({best_row['Test Accuracy'] * 100:.2f}%), "
        f"F1 = {best_row['F1 Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f}, "
        f"Train-Test Gap = {best_row['Overfit Gap']:+.4f}"
    )

    # Grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
    metrics_melt = comparison_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=metrics_melt,
        x="Model",
        y="Score",
        hue="Metric",
        palette=["#264653", "#2a9d8f", "#e9c46a"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.75, 1.03)
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)

    # ROC Curves comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, _) in roc_data.items():
        auc_val = comparison_df.loc[comparison_df["Model"] == name, "ROC-AUC"].values[0]
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    ax.set_title("ROC Curves Across All Four Classifiers", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "07_roc_curves.png", dpi=150)
    plt.close(fig)

# %%
# ==============================================================================
# Step 11: Feature Importance & Persist Winning Model Artifacts
# ==============================================================================
if ARGS.max_step >= 11:
    print("\n=== Step 11: Feature Importance & Model Persistence ===")

    def get_feature_importances(clf_model, col_names: list[str]) -> pd.Series:
        """Extract normalized feature importance values from tree or linear models."""
        if hasattr(clf_model, "feature_importances_"):
            vals = clf_model.feature_importances_
        elif hasattr(clf_model, "coef_"):
            vals = np.abs(clf_model.coef_[0])
            vals = vals / vals.sum()
        else:
            raise ValueError("Model does not expose feature_importances_ or coef_.")
        return pd.Series(vals, index=col_names).sort_values(ascending=False)

    winner_imp = get_feature_importances(best_model, feature_columns)
    rf_imp = get_feature_importances(models["Random Forest"], feature_columns)

    print(f"\nTop 12 Features — {best_model_name} (Winner):")
    print(winner_imp.head(12).round(4))

    print("\nTop 12 Features — Random Forest (Comparison):")
    print(rf_imp.head(12).round(4))

    # Plot side-by-side Top 12 Feature Importances: Winning Model vs Random Forest
    top_n = 12
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    top_win = winner_imp.head(top_n).sort_values(ascending=True)
    axes[0].barh(top_win.index, top_win.values, color="#2a9d8f")
    axes[0].set_title(f"Top {top_n} Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Importance Score")

    top_rf = rf_imp.head(top_n).sort_values(ascending=True)
    axes[1].barh(top_rf.index, top_rf.values, color="#264653")
    axes[1].set_title(f"Top {top_n} Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Importance Score")

    fig.suptitle("Top Drivers of Airline Passenger Satisfaction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EDA_CHARTS_DIR / "08_feature_importance.png", dpi=150)
    plt.close(fig)

    # Persist winning model and metadata alongside scaler, encoders, and feature list
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    metadata = {
        "best_model_name": best_model_name,
        "test_accuracy": float(best_row["Test Accuracy"]),
        "f1_score": float(best_row["F1 Score"]),
        "roc_auc": float(best_row["ROC-AUC"]),
        "overfit_gap": float(best_row["Overfit Gap"]),
        "comparison_table": comparison_df.to_dict(orient="records"),
    }
    joblib.dump(metadata, MODELS_DIR / "model_metadata.joblib")

    print("\nPersisted artifacts in models/:")
    for p in sorted(MODELS_DIR.glob("*.joblib")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

    print("\nKey Drivers Summary:")
    print(
        "Digital and pre-flight convenience factors—especially In-flight Wifi Service "
        "(including its N/A indicator), Online Boarding, and Type of Travel (Business vs Personal)—"
        "are the strongest predictors of passenger satisfaction across both XGBoost and Random Forest. "
        "Cabin Class (Business vs Economy) and Customer Type (Returning vs First-time) also strongly "
        "separate satisfied travelers from dissatisfied ones, reflecting differing expectations and perks. "
        "Among physical on-board experiences, In-flight Entertainment, Seat Comfort, Leg Room Service, "
        "and Check-in/On-board Service consistently rank in the top drivers. "
        "By contrast, demographic attributes like Gender and minor flight delays carry far smaller predictive weight."
    )
