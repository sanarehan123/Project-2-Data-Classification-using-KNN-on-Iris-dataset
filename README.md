# Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit | Batch 2026

## What this does
Trains a K-Nearest Neighbors (KNN) classifier on the Iris dataset
and evaluates it using a Confusion Matrix and F1 Score.

## Run it
```bash
pip install -r requirements.txt
python classify.py
```
or on Windows:
```bash
py -m pip install -r requirements.txt
py classify.py
```

## The Pipeline (IPO Model)
| Phase   | What happens                              |
|---------|-------------------------------------------|
| INPUT   | Load Iris dataset → StandardScaler        |
| PROCESS | 80/20 train-test split → KNN (k=5) fit   |
| OUTPUT  | Confusion Matrix + F1 Score + Report      |

## Key concepts covered
- **Supervised Learning**: machine learns from labelled data
- **Feature Scaling**: StandardScaler makes KNN distance-fair
- **Train/Test Split**: 80% train, 20% held-out test
- **KNN Algorithm**: classifies by majority vote of 5 nearest neighbours
- **F1 Score**: better metric than accuracy for balanced evaluation
- **Confusion Matrix**: TP/FP/FN/TN breakdown per class
