"""
train_model.py  ─  Run this ONCE to train and save the model.
────────────────────────────────────────────────────────────────
Usage:
    python train_model.py

After training, the model is saved to models/spam_model.pkl
and the Flask app will load it automatically on startup.
"""

from ml_engine import SpamDetector

if __name__ == "__main__":
    print("=" * 60)
    print("  SPAM DETECTOR — MODEL TRAINING")
    print("=" * 60)

    detector = SpamDetector()
    metrics  = detector.train_and_save("models/spam_model.pkl")

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Accuracy   : {metrics['accuracy']}%")
    print(f"  Precision  : {metrics['precision']}%")
    print(f"  Recall     : {metrics['recall']}%")
    print(f"  F1 Score   : {metrics['f1_score']}%")
    print(f"  ROC-AUC    : {metrics['roc_auc']}%")
    print("=" * 60)
    print("\n  Model saved to: models/spam_model.pkl")
    print("  Now run:  python app.py")
    print("  Then open: http://localhost:5000")
