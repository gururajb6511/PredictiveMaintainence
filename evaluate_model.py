import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# --------------------------------------------------
# 1. Define file paths
# --------------------------------------------------

DATA_PATH = Path("data/ai4i2020.csv")
MODEL_PATH = Path("models/predictive_maintenance_model.pkl")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset and trained model
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

print("Dataset and trained model loaded successfully.")

# --------------------------------------------------
# 3. Select the same features used during training
# --------------------------------------------------

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

X = df[features]
y = df["Machine failure"]

# --------------------------------------------------
# 4. Recreate the original test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# --------------------------------------------------
# 5. Generate predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Failure", "Failure"],
        zero_division=0,
    )
)

# --------------------------------------------------
# 6. Plot and save the confusion matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Failure", "Failure"],
)

display.plot(values_format="d")

plt.title("Machine Failure Prediction - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close()

print("\nConfusion matrix saved.")

# --------------------------------------------------
# 7. Calculate feature importance
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importances = classifier.feature_importances_

importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importances,
    }
)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False,
)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

# --------------------------------------------------
# 8. Plot and save feature importance
# --------------------------------------------------

top_features = importance_df.head(10).sort_values(
    by="Importance",
    ascending=True,
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature",
)

plt.title("Top Features Influencing Random Forest Predictions")
plt.xlabel("Feature Importance")
plt.ylabel("Input Feature")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close()

print("\nFeature importance graph saved.")
print("Evaluation completed successfully.")
