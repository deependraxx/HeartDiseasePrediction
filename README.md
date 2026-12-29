# Heart Disease Prediction

Interactive **Heart Disease Risk Prediction Dashboard** and leak-free **scikit-learn Logistic Regression** pipeline trained on `heart.csv` (`302` deduplicated clinical records, `13` features).

> **Educational Demo Notice:** This project is for machine learning education and portfolio demonstration only. It is **not** a medical device or diagnostic tool.

## What Was Improved

- **Interactive web dashboard** (`index.html`, `styles.css`, `app.js`) — Zero-backend client-side ML running **standardized L2 Logistic Regression** directly in the browser with light/dark mode.
  - Real-time **Patient Risk Calculator** with plain-English clinical inputs and **per-patient feature contribution bars** (log-odds impact).
  - Live **Decision Threshold slider (`0.15–0.85`)** that updates the risk classification, **ROC Curve operating point**, **Confusion Matrix**, Accuracy, Precision, Recall (Sensitivity), and F1 simultaneously.
  - **Global Standardized Feature Weights** chart showing how each feature influences the model's log-odds.
  - Searchable **Cohort Explorer** table backed by the real dataset.
- **Data hygiene & leak-free ML**
  - Handles the UTF-8 BOM in `heart.csv` (`encoding="utf-8-sig"`).
  - Deduplicates the exact duplicate row (`303` → `302` unique patients) before stratified train/test splitting.
  - Wraps `StandardScaler` + `LogisticRegression` inside a scikit-learn `Pipeline` so feature scaling is fit strictly on training data.
  - Evaluates with **5-fold Stratified Cross-Validation**, **ROC-AUC**, **Precision**, **Recall (Sensitivity)**, **F1**, **Confusion Matrix**, and **predicted probabilities** instead of plain accuracy alone.
- **Standalone Python script** (`HeartDiseasePrediction/heart_disease_prediction.py`) and a cleaned, warning-free Jupyter notebook (`HeartDiseasePrediction/Heart Disease Prediction.ipynb`).

## Open the Dashboard

Open `index.html` directly in any browser (offline fallback bundled in `data/heart_data.js`), or serve locally:

```bash
git clone https://github.com/deependraxx/HeartDiseasePrediction.git
cd HeartDiseasePrediction
python3 -m http.server 8000
# Visit http://localhost:8000
```

Deploy directly to **GitHub Pages** (`Settings → Pages → Deploy from branch: main / root`) for a live shareable demo.

## Run the Python Pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python HeartDiseasePrediction/heart_disease_prediction.py --threshold 0.50
```

Or open the notebook:

```bash
jupyter notebook "HeartDiseasePrediction/Heart Disease Prediction.ipynb"
```

## Dataset Columns (`heart.csv`)

| Column | Description | Range / Values in Dataset |
|---|---|---|
| `age` | Age in years | `29–77` |
| `sex` | Sex (`1` = male, `0` = female) | `0, 1` |
| `cp` | Chest pain type | `0, 1, 2, 3` |
| `trestbps` | Resting blood pressure (mm Hg) | `94–200` |
| `chol` | Serum cholesterol (mg/dl) | `126–564` |
| `fbs` | Fasting blood sugar > 120 mg/dl | `0, 1` |
| `restecg` | Resting ECG results | `0, 1, 2` |
| `thalach` | Maximum heart rate achieved | `71–202` |
| `exang` | Exercise-induced angina | `0, 1` |
| `oldpeak` | ST depression induced by exercise | `0.0–6.2` |
| `slope` | Slope of peak exercise ST segment | `0, 1, 2` |
| `ca` | Major vessels colored by fluoroscopy | `0–4` |
| `thal` | Thalassemia indicator | `0–3` |
| `target` | Dataset label (`1` = positive, `0` = negative) | `0, 1` |

## Project Structure

```text
HeartDiseasePrediction/
├── index.html                                    # Interactive dashboard UI
├── styles.css                                    # Minimalist light/dark styles
├── app.js                                        # Standardized Logistic Regression + SVG charts
├── data/heart_data.js                            # Deduplicated dataset fallback
├── HeartDiseasePrediction/
│   ├── heart.csv                                 # Source dataset (303 rows)
│   ├── heart_disease_prediction.py               # Leak-free scikit-learn CLI script
│   └── Heart Disease Prediction.ipynb            # Rebuilt, warning-free notebook
├── requirements.txt
└── README.md
```

## License

MIT — see [LICENSE](LICENSE).
