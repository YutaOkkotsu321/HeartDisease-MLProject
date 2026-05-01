# Heart Disease Prediction (Cleveland Dataset)

A machine learning project for binary classification of heart disease using the Cleveland dataset. Covers full pipeline: exploratory data analysis, preprocessing, feature engineering, and model comparison.

---

## Project Structure

```
├── main.ipynb   # Main notebook (EDA + Modelling)
└── README.md
```

---

## Dataset

**Source:** Heart Disease Cleveland dataset (UCI)  
**Size:** 303 rows × 14 columns  
**Target:** `target` — binary label (0 = no heart disease, 1 = heart disease present)  
**Class balance:** approximately equal — no resampling needed

### Features

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (0 = female, 1 = male) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels (0–3) coloured by fluoroscopy |
| `thal` | Thalassemia (1–3) |

---

## Pipeline

### Week 2 — EDA & Preprocessing

1. **Dataset overview** — shape, dtypes, missing values, class distribution
2. **Visualisations** (6+):
   - Correlation heatmap
   - Target countplot
   - Age distribution histogram
   - `thalach` boxplot by target
   - Age × Sex scatterplot coloured by target
   - KDE plots for most informative features
   - Pairplot for weaker features (`chol`, `fbs`, `trestbps`)
3. **Feature engineering** — `risk_zone`: binary indicator combining age and sex thresholds (women ≥ 55, men ≥ 40)
4. **Preprocessing** — `StandardScaler` fitted on train only (no data leakage); scaled features: `age`, `trestbps`, `chol`, `thalach`, `oldpeak`
5. **Train/test split** — 80/20, stratified, `random_state=42`

### Week 3 — Modelling

Three classifiers trained and evaluated:

| Model | Accuracy | Precision | Recall | F1 | CV Accuracy (5-fold) |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.8689** | **0.8571** | **0.9286** | **0.8913** | **0.8263** |
| KNN (k=5) | ~0.80 | ~0.80 | ~0.85 | 0.8197 | — |
| Decision Tree (depth=5) | 0.7869 | ~0.77 | ~0.79 | 0.7797 | 0.7270 |

**Best model: Logistic Regression** — highest scores across all metrics, and test accuracy closely matches CV accuracy, indicating good generalisation.

**Key finding:** Recall is the most important metric in this domain (missing a sick patient is a costly error). Logistic Regression achieves the highest recall (0.9286), meaning it misses the fewest positive cases.

---

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Usage

Open and run the notebook cell by cell:

```bash
jupyter notebook DataScientists_Week3_Modelling.ipynb
```

Make sure `Heart_disease_cleveland_new.csv` is in the same directory as the notebook.

---

## Known Limitations

- Small dataset (303 rows, 61 in test set) — metrics are sensitive to the random split
- Hyperparameters were mostly left at default values
- Decision Tree shows mild overfitting (gap between test and CV accuracy)

---

## Next Steps (Week 4)

- Error analysis for Logistic Regression — identify and analyse misclassified patients
- Hyperparameter tuning
- Exploration of ensemble methods (Random Forest, Gradient Boosting)
