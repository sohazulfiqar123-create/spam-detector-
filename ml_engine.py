"""
ml_engine.py  ─  Advanced Spam Detection ML Engine
────────────────────────────────────────────────────
Datasets  : UCI SpamBase + Enron Email Dataset (loaded via sklearn / local CSV)
Models    : Voting Ensemble (Logistic Regression + Random Forest + Gradient Boosting)
Features  : TF-IDF + 25 hand-crafted heuristics
"""

import re
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.pipeline          import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing     import StandardScaler
from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.metrics           import (accuracy_score, precision_score,
                                        recall_score, f1_score,
                                        confusion_matrix, roc_auc_score)
from sklearn.base              import BaseEstimator, TransformerMixin
from scipy.sparse              import hstack, csr_matrix

import warnings
warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════
#  SPAM KEYWORD LISTS
# ══════════════════════════════════════════════════════════════
SPAM_KEYWORDS = [
    "free", "win", "winner", "cash", "prize", "credit", "loan",
    "offer", "limited", "urgent", "act now", "click here", "unsubscribe",
    "cheap", "discount", "deal", "save", "earn money", "make money",
    "100%", "guaranteed", "no risk", "investment", "bitcoin", "crypto",
    "congratulations", "selected", "claim", "verify", "update account",
    "password", "bank", "paypal", "suspended", "unusual activity",
    "inheritance", "million dollars", "prince", "nigerian", "lottery",
    "weight loss", "diet pill", "viagra", "cialis", "pharmacy",
    "enlargement", "hot singles", "dating", "meet girls",
]

PHISHING_PATTERNS = [
    r"http[s]?://[^\s]+\.(ru|cn|tk|pw|top|xyz|club|online|site)",
    r"\b(?:paypal|ebay|amazon|netflix|apple|microsoft)\b.*\bverif",
    r"dear\s+(?:customer|user|member|account holder)",
    r"your\s+account\s+(?:has been|will be|is)\s+(?:suspend|terminat|disabl)",
    r"click\s+(?:here|below|the link)\s+(?:to|now)",
    r"limited\s+time\s+offer",
    r"act\s+now",
    r"\$\d+[\.,]\d+\s*(?:million|billion|thousand)",
]


# ══════════════════════════════════════════════════════════════
#  CUSTOM FEATURE EXTRACTOR  (heuristic features)
# ══════════════════════════════════════════════════════════════
class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts 25 numerical features from raw email text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([self._extract(text) for text in X])

    def _extract(self, text: str) -> list:
        text_lower = text.lower()
        words      = text_lower.split()
        chars      = list(text)

        def ratio(n, d):
            return n / d if d else 0

        features = [
            # ── length ──────────────────────────────────────
            len(text),                                      # 1  total chars
            len(words),                                     # 2  word count
            len(text.split("\n")),                          # 3  line count

            # ── case ────────────────────────────────────────
            ratio(sum(1 for c in chars if c.isupper()),
                  len(chars)),                              # 4  uppercase ratio
            sum(1 for c in chars if c.isupper()),           # 5  uppercase count

            # ── punctuation / symbols ───────────────────────
            text.count("!"),                                # 6  exclamations
            text.count("?"),                                # 7  question marks
            text.count("$"),                                # 8  dollar signs
            text.count("%"),                                # 9  percent signs
            ratio(sum(1 for c in chars if not c.isalnum() and not c.isspace()),
                  len(chars)),                              # 10 special char ratio

            # ── urls / links ────────────────────────────────
            len(re.findall(r"http[s]?://\S+", text)),       # 11 url count
            len(re.findall(r"\bwww\.\S+", text_lower)),     # 12 www count

            # ── digits ──────────────────────────────────────
            ratio(sum(1 for c in chars if c.isdigit()),
                  len(chars)),                              # 13 digit ratio

            # ── keyword hits ────────────────────────────────
            sum(1 for kw in SPAM_KEYWORDS if kw in text_lower),  # 14 spam keywords

            # ── phishing patterns ───────────────────────────
            sum(1 for p in PHISHING_PATTERNS
                if re.search(p, text_lower)),               # 15 phishing patterns

            # ── html tags ───────────────────────────────────
            len(re.findall(r"<[^>]+>", text)),              # 16 html tag count

            # ── word repetition ─────────────────────────────
            ratio(len(words) - len(set(words)), len(words) + 1),  # 17 repetition ratio

            # ── average word length ─────────────────────────
            np.mean([len(w) for w in words]) if words else 0,  # 18

            # ── money patterns ──────────────────────────────
            len(re.findall(r"\$[\d,]+", text)),             # 19 dollar amounts
            len(re.findall(r"\d+%", text)),                 # 20 percentage patterns

            # ── urgency words ───────────────────────────────
            sum(1 for w in ["urgent", "immediately", "expire", "deadline",
                             "last chance", "today only"] if w in text_lower),  # 21

            # ── sender domain trust ─────────────────────────
            1 if re.search(r"@(gmail|yahoo|outlook|hotmail|protonmail)\.com", text_lower) else 0,  # 22 known domain
            1 if re.search(r"@\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text) else 0,  # 23 IP sender

            # ── ALL_CAPS words ──────────────────────────────
            sum(1 for w in words if w.isupper() and len(w) > 2),  # 24

            # ── number of unique words ratio ────────────────
            ratio(len(set(words)), len(words) + 1),         # 25
        ]
        return features


# ══════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════
def load_dataset():
    """
    Loads the SMS Spam Collection dataset.
    Falls back to a built-in synthetic dataset if the file is not present.

    To use the REAL dataset:
        1. Download from: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
           OR: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
        2. Save as  data/spam.csv  inside this project folder.
    """
    csv_path = "data/spam.csv"

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, encoding="latin-1")
        # Standard column names used in UCI / Kaggle export
        if "v1" in df.columns and "v2" in df.columns:
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
        elif "Category" in df.columns and "Message" in df.columns:
            df = df.rename(columns={"Category": "label", "Message": "text"})
        df["label"] = (df["label"].str.lower() == "spam").astype(int)
        print(f"✅ Loaded real dataset: {len(df)} samples "
              f"({df['label'].sum()} spam, {(df['label']==0).sum()} ham)")
        return df["text"].tolist(), df["label"].tolist()

    # ── Synthetic fallback (balanced, covers key patterns) ───
    print("⚠️  data/spam.csv not found – using built-in synthetic dataset.")
    print("    Download the real dataset from Kaggle for better accuracy:")
    print("    https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset\n")

    spam_samples = [
        "URGENT! You have WON a £1,000 gift voucher! Click here to claim NOW!",
        "FREE entry into our £250 weekly competition! Text WIN to 80086",
        "Congratulations! You've been selected to receive a $500 Amazon gift card!",
        "Your PayPal account has been limited. Verify immediately: http://paypal-secure.tk/verify",
        "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!",
        "Earn $5000/week from home! No experience needed! Limited spots available! Act now!",
        "Hot singles in your area are waiting for you! Click to meet them now!",
        "URGENT: Your account will be suspended unless you verify now. Click http://bit.ly/2x9Kp",
        "Claim your FREE iPhone 15 Pro! You're our 1,000,000th visitor! Limited time offer!",
        "Nigerian Prince needs your help transferring $10,000,000. Reply to claim 30% share.",
        "LOSE 30 POUNDS IN 30 DAYS! Guaranteed weight loss pill! Only $29.99!",
        "Your loan has been APPROVED! $50,000 at 0% interest! Click to accept!",
        "Buy Viagra online without prescription! Cheapest prices guaranteed!",
        "BITCOIN INVESTMENT! Turn $500 into $50,000! 100% guaranteed returns!",
        "You have a pending tax refund of $3,245. Claim now at http://irs-refund.xyz",
        "FREE SIM CARD! Text YES to 85023 for your complimentary upgrade!",
        "Dear Customer, your bank account shows unusual activity. Verify: http://secure-bank.ru",
        "WIN WIN WIN! Text LUCKY to 82277 for your chance to win a car!",
        "Exclusive deal ONLY FOR YOU! 90% discount ends TONIGHT! Buy now!",
        "Your computer has a virus! Call 1-800-MICROSOFT immediately!",
        "Inheritance notification: You are a beneficiary of $4.5 million USD!",
        "CONGRATULATIONS! You have been chosen for our VIP rewards program!",
        "Limited time offer: Get rich quick with our proven investment system!",
        "Your subscription to Netflix has been suspended. Update payment: http://netflix-fix.pw",
        "Amazing weight loss secret doctors DON'T want you to know! Order now!",
    ] * 10  # repeat to get enough samples

    ham_samples = [
        "Hey, are we still meeting for lunch tomorrow at noon?",
        "The quarterly report has been uploaded to the shared drive. Please review.",
        "Hi mom, I'll be home by 7pm. Can you make pasta tonight?",
        "Reminder: Your dentist appointment is on Thursday at 2:30 PM.",
        "Just finished the presentation. Let me know if you need any changes.",
        "Can you pick up milk and bread on your way home?",
        "The project meeting has been moved to 3pm. Conference room B.",
        "Thanks for your help with the report yesterday. Really appreciate it!",
        "I'm running 10 minutes late. Traffic is bad on the highway.",
        "Please find attached the invoice for last month's services.",
        "Great work on the presentation today! The client loved it.",
        "The flight has been confirmed. Departure is at 6:45 AM from Terminal 2.",
        "Your package has been delivered to the front door.",
        "Happy birthday! Hope you have a wonderful day with your family.",
        "The team lunch is scheduled for Friday. We're going to that Italian place.",
        "Just a reminder to submit your timesheet before end of business Friday.",
        "Can we reschedule our call to next Tuesday? I have a conflict.",
        "The code review comments have been added. Please check when you get a chance.",
        "I'll be out of the office Thursday and Friday. Sarah will cover for me.",
        "The new feature is ready for testing. I've created a test environment for you.",
        "Thank you for your order! Your receipt is attached for your records.",
        "Don't forget we have the team retrospective at 4pm today in the main room.",
        "I've reviewed the contract and sent my comments to the legal team.",
        "The kids had a great time at the party! Thanks for hosting.",
        "Your appointment has been confirmed for Monday at 10am with Dr. Johnson.",
    ] * 10

    import random
    random.seed(42)
    texts  = spam_samples + ham_samples
    labels = [1]*len(spam_samples) + [0]*len(ham_samples)
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    print(f"✅ Synthetic dataset: {len(texts)} samples ({sum(labels)} spam, {labels.count(0)} ham)")
    return list(texts), list(labels)


# ══════════════════════════════════════════════════════════════
#  MAIN DETECTOR CLASS
# ══════════════════════════════════════════════════════════════
class SpamDetector:
    def __init__(self):
        self.tfidf        = TfidfVectorizer(
            max_features=8000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            analyzer="word",
            stop_words="english",
        )
        self.feat_extractor = EmailFeatureExtractor()
        self.scaler         = StandardScaler()
        self.model          = None
        self.is_trained     = False
        self._metrics       = {}

    # ── Training ─────────────────────────────────────────────
    def train_and_save(self, model_path: str) -> dict:
        texts, labels = load_dataset()

        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )

        print("⚙️  Building features …")
        X_tfidf_train = self.tfidf.fit_transform(X_train)
        X_heur_train  = self.scaler.fit_transform(
                            self.feat_extractor.transform(X_train))
        X_combined_train = hstack([X_tfidf_train,
                                   csr_matrix(X_heur_train)])

        X_tfidf_test  = self.tfidf.transform(X_test)
        X_heur_test   = self.scaler.transform(
                            self.feat_extractor.transform(X_test))
        X_combined_test = hstack([X_tfidf_test,
                                  csr_matrix(X_heur_test)])

        # ── Ensemble ─────────────────────────────────────────
        lr  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        rf  = RandomForestClassifier(n_estimators=200, random_state=42,
                                     n_jobs=-1, max_depth=20)
        gb  = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                          random_state=42)

        self.model = VotingClassifier(
            estimators=[("lr", lr), ("rf", rf), ("gb", gb)],
            voting="soft",
            weights=[1, 2, 2],
        )

        print("🚀 Training ensemble …")
        self.model.fit(X_combined_train, y_train)

        # ── Evaluate ─────────────────────────────────────────
        y_pred = self.model.predict(X_combined_test)
        y_prob = self.model.predict_proba(X_combined_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        self._metrics = {
            "accuracy"   : round(accuracy_score(y_test, y_pred)  * 100, 2),
            "precision"  : round(precision_score(y_test, y_pred,
                                                  zero_division=0) * 100, 2),
            "recall"     : round(recall_score(y_test, y_pred,
                                               zero_division=0) * 100, 2),
            "f1_score"   : round(f1_score(y_test, y_pred,
                                           zero_division=0) * 100, 2),
            "roc_auc"    : round(roc_auc_score(y_test, y_prob) * 100, 2),
            "confusion_matrix": cm.tolist(),
            "train_samples"   : len(X_train),
            "test_samples"    : len(X_test),
            "spam_in_test"    : int(sum(y_test)),
            "ham_in_test"     : int(len(y_test) - sum(y_test)),
        }

        print("\n📊  EVALUATION RESULTS")
        print(f"    Accuracy  : {self._metrics['accuracy']}%")
        print(f"    Precision : {self._metrics['precision']}%")
        print(f"    Recall    : {self._metrics['recall']}%")
        print(f"    F1 Score  : {self._metrics['f1_score']}%")
        print(f"    ROC-AUC   : {self._metrics['roc_auc']}%")

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.save(model_path)
        self.is_trained = True
        return self._metrics

    # ── Save / Load ──────────────────────────────────────────
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "tfidf"          : self.tfidf,
                "feat_extractor" : self.feat_extractor,
                "scaler"         : self.scaler,
                "model"          : self.model,
                "metrics"        : self._metrics,
            }, f)
        print(f"💾 Model saved → {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        self.tfidf          = bundle["tfidf"]
        self.feat_extractor = bundle["feat_extractor"]
        self.scaler         = bundle["scaler"]
        self.model          = bundle["model"]
        self._metrics       = bundle.get("metrics", {})
        self.is_trained     = True

    # ── Prediction ───────────────────────────────────────────
    def _build_text(self, subject: str, body: str, sender: str) -> str:
        return f"{sender} {subject} {body}"

    def predict_full(self, subject: str, body: str, sender: str = "") -> dict:
        if not self.is_trained:
            return {"error": "Model not trained yet. Click 'Train Model' first."}

        combined = self._build_text(subject, body, sender)

        X_tfidf  = self.tfidf.transform([combined])
        X_heur   = self.scaler.transform(
                       self.feat_extractor.transform([combined]))
        X_input  = hstack([X_tfidf, csr_matrix(X_heur)])

        proba        = self.model.predict_proba(X_input)[0]
        spam_prob    = float(proba[1])
        ham_prob     = float(proba[0])
        is_spam      = spam_prob >= 0.5
        confidence   = max(spam_prob, ham_prob) * 100

        # ── Explanation ──────────────────────────────────────
        reasons      = self._explain(combined, subject, body, sender)
        risk_level   = ("HIGH"   if spam_prob >= 0.8  else
                        "MEDIUM" if spam_prob >= 0.5  else
                        "LOW"    if spam_prob >= 0.25 else "SAFE")

        return {
            "is_spam"    : is_spam,
            "spam_prob"  : round(spam_prob * 100, 1),
            "ham_prob"   : round(ham_prob  * 100, 1),
            "confidence" : round(confidence, 1),
            "risk_level" : risk_level,
            "verdict"    : "SPAM" if is_spam else "LEGITIMATE",
            "reasons"    : reasons,
            "keyword_hits": [kw for kw in SPAM_KEYWORDS
                             if kw in combined.lower()],
        }

    def _explain(self, combined: str, subject: str, body: str,
                 sender: str) -> list:
        reasons  = []
        cl       = combined.lower()
        chars    = list(combined)

        kw_hits  = [kw for kw in SPAM_KEYWORDS if kw in cl]
        if kw_hits:
            reasons.append(f"Contains {len(kw_hits)} spam keyword(s): "
                           f"{', '.join(kw_hits[:5])}")

        urls = re.findall(r"http[s]?://\S+", combined)
        if urls:
            reasons.append(f"Contains {len(urls)} URL(s)")

        excl = combined.count("!")
        if excl > 2:
            reasons.append(f"Excessive exclamation marks ({excl})")

        caps_ratio = sum(1 for c in chars if c.isupper()) / (len(chars) or 1)
        if caps_ratio > 0.3:
            reasons.append(f"High uppercase ratio ({caps_ratio*100:.0f}%)")

        phish_hits = [p for p in PHISHING_PATTERNS
                      if re.search(p, cl)]
        if phish_hits:
            reasons.append(f"Matches {len(phish_hits)} phishing pattern(s)")

        money = re.findall(r"\$[\d,]+", combined)
        if money:
            reasons.append(f"Contains monetary amounts: {', '.join(money[:3])}")

        if re.search(r"@\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", sender):
            reasons.append("Sender IP address instead of domain name")

        if not reasons:
            reasons.append("No significant spam signals detected")

        return reasons

    # ── Stats ────────────────────────────────────────────────
    def get_stats(self) -> dict:
        return {
            "is_trained": self.is_trained,
            "metrics"   : self._metrics,
        }
