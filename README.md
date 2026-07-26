# 🛡️ SpamShield — Advanced AI Spam Email Detector

A production-grade spam detection system using an **ML Ensemble** (Logistic Regression + Random Forest + Gradient Boosting) with TF-IDF and 25 hand-crafted heuristic features, served through a sleek Flask web UI.

---

## 📁 Project Structure

```
spam_detector/
├── app.py              ← Flask web server (main entry point)
├── ml_engine.py        ← ML model: training, prediction, features
├── train_model.py      ← Run once to train and save the model
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Professional dark-theme web UI
├── models/             ← Auto-created; stores spam_model.pkl
└── data/
    └── spam.csv        ← ⬅ Place your dataset here (see below)
```

---

## 🗃️ Getting the Real Dataset

### Option A — Kaggle (Recommended)
1. Visit: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
2. Download `spam.csv`
3. Place it inside the `data/` folder of this project

### Option B — UCI Repository
1. Visit: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
2. Download and rename the file to `spam.csv`
3. Place it inside `data/`

> **No dataset?** The app includes a built-in synthetic dataset as fallback.
> It works fine for demos but a real dataset gives ~97%+ accuracy.

---

## ⚙️ Step-by-Step Setup in PyCharm

### Step 1 — Open Project
1. Launch **PyCharm**
2. Go to `File → Open`
3. Select the `spam_detector/` folder
4. Click **OK / Trust Project**

### Step 2 — Create Virtual Environment
1. Go to `File → Settings` (Windows/Linux) or `PyCharm → Preferences` (Mac)
2. Navigate to `Project: spam_detector → Python Interpreter`
3. Click the **gear icon ⚙** → `Add Interpreter → Add Local Interpreter`
4. Choose **Virtualenv Environment** → `New environment`
5. Click **OK**

### Step 3 — Install Dependencies
Open the **Terminal** tab at the bottom of PyCharm and run:

```bash
pip install -r requirements.txt
```

Wait for all packages to install (~1-2 minutes).

### Step 4 — (Optional) Add Real Dataset
Place `spam.csv` into the `data/` folder.

### Step 5 — Train the Model
In PyCharm Terminal, run:

```bash
python train_model.py
```

You should see output like:
```
✅ Loaded real dataset: 5572 samples (747 spam, 4825 ham)
⚙️  Building features …
🚀 Training ensemble …

📊  EVALUATION RESULTS
    Accuracy  : 97.85%
    Precision : 96.43%
    Recall    : 94.12%
    F1 Score  : 95.26%
    ROC-AUC   : 99.11%
💾 Model saved → models/spam_model.pkl
```

### Step 6 — Run the Flask App
In PyCharm Terminal, run:

```bash
python app.py
```

You should see:
```
✅ Model loaded from disk.
 * Running on http://127.0.0.1:5000
```

### Step 7 — Open the UI
Open your browser and go to:

```
http://localhost:5000
```

---

## 🎯 How to Use the App

1. **Paste an email** into the Subject and Body fields
2. Optionally enter the **sender email**
3. Click **🔍 Analyze Email**
4. View the verdict: **SPAM** or **LEGITIMATE**

The result shows:
- ✅ Spam/Ham probability gauges
- 🔴 Risk level (SAFE / LOW / MEDIUM / HIGH)
- 📋 Explanation: what triggered the detection
- 🔑 Detected spam keywords
- 📊 Model accuracy metrics

### Quick Samples
Use the **Quick Samples** panel to test with pre-loaded spam and legitimate emails.

---

## 🤖 How the ML Works

### Features
| Feature Type | Count | Description |
|---|---|---|
| TF-IDF tokens | 8,000 | Bag-of-bigrams with sublinear TF scaling |
| Heuristic | 25 | Uppercase ratio, URL count, $ signs, phishing patterns, etc. |

### Ensemble
| Model | Weight | Strength |
|---|---|---|
| Logistic Regression | 1x | Fast, linear boundary |
| Random Forest | 2x | Non-linear, robust to noise |
| Gradient Boosting | 2x | High accuracy on tabular features |

Combined with **soft voting** for probability calibration.

---

## 🔧 PyCharm Run Configuration (Alternative to Terminal)

1. Open `train_model.py`
2. Right-click → `Run 'train_model'`
3. After training, open `app.py`
4. Right-click → `Run 'app'`
5. Click the link in the Run output or open `http://localhost:5000`

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| flask | Web server & API |
| scikit-learn | ML models & TF-IDF |
| numpy | Numerical computing |
| pandas | Dataset loading |
| scipy | Sparse matrix operations |

---

## 🚀 Tips

- **More data = better accuracy**: The Enron email dataset (500k emails) gives even better results
- **Re-train anytime**: Click `Train Model Now` button in the UI or re-run `train_model.py`
- **Production deployment**: Replace `app.run(debug=True)` with gunicorn for production
