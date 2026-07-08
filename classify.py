"""
Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit | Batch 2026

Pipeline (IPO Model):
  INPUT   → Iris dataset + Feature Scaling
  PROCESS → Train/Test Split (80/20) + KNN Algorithm (k=5)
  OUTPUT  → Confusion Matrix + F1 Score

Run:
    python classify.py
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    classification_report,
    accuracy_score,
)


# ── PHASE 1: INPUT — Load & understand the dataset ────────────────────────────
print("=" * 55)
print("  PROJECT 2: Data Classification Using AI")
print("  DecodeLabs | KNN on Iris Dataset")
print("=" * 55)

iris = load_iris()
X = iris.data    # features: sepal length, sepal width, petal length, petal width
y = iris.target  # labels:   0=Setosa, 1=Versicolor, 2=Virginica

print(f"\n[INPUT] Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"[INPUT] Classes: {list(iris.target_names)}")


# ── PHASE 1b: Feature Scaling (The Gatekeeper Rule) ───────────────────────────
# KNN is distance-based — without scaling, larger values dominate
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("[INPUT] Features scaled using StandardScaler (mean=0, variance=1)")


# ── PHASE 2: PROCESS — Train/Test Split + KNN ─────────────────────────────────
# Shuffle + 80% train, 20% test. random_state=42 ensures reproducible results.
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, shuffle=True
)
print(f"\n[PROCESS] Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# Instantiate → Fit → Predict  (the 3-step scikit-learn workflow)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("[PROCESS] KNN model trained with k=5")


# ── PHASE 3: OUTPUT — Evaluate with Confusion Matrix + F1 Score ──────────────
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")
cm = confusion_matrix(y_test, predictions)

print("\n[OUTPUT] ── Results ──────────────────────────────────")
print(f"  Accuracy : {accuracy * 100:.2f}%")
print(f"  F1 Score : {f1:.4f}  (weighted average)")

print("\n[OUTPUT] ── Confusion Matrix ─────────────────────────")
print(f"  Rows = Actual Class | Cols = Predicted Class")
print(f"  Classes: {list(iris.target_names)}\n")
print(f"  {cm}")

print("\n[OUTPUT] ── Full Classification Report ───────────────")
print(classification_report(y_test, predictions, target_names=iris.target_names))


# ── BONUS: Predict a single new flower ────────────────────────────────────────
print("[BONUS] Predicting a new flower sample...")
# sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
sample = scaler.transform([[5.1, 3.5, 1.4, 0.2]])
result = model.predict(sample)
print(f"  Input:     sepal=5.1cm x 3.5cm | petal=1.4cm x 0.2cm")
print(f"  Predicted: {iris.target_names[result[0]].upper()}")
print("\n" + "=" * 55)
print("  Pipeline complete. Project 2 done.")
print("=" * 55)
