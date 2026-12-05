# Customer Reviews Analysis – NLP, Time Series and Neural Networks

Summative lab for an analytics firm's clients. One dataset of Amazon customer reviews is analysed three ways, following the **CRISP-DM** workflow (business understanding → data understanding → data preparation → modelling → evaluation; deployment is out of scope):

| Model | Business question | Main techniques |
|---|---|---|
| **1 · NLP** | What do customers say, and what separates happy from unhappy reviews? | Cleaning, tokenisation, lemmatisation, word / bigram / trigram frequencies, log-odds by sentiment |
| **2 · Time series** | Is review volume growing, is satisfaction improving, what should we plan for? | Monthly resampling, rolling averages, ADF/KPSS, decomposition, ACF/PACF, AR/MA/ARMA/ARIMA |
| **3 · Neural network** | Can the 1–5★ rating be predicted from the review text? | TF-IDF features, Keras MLP, tuning, scikit-learn comparison, error analysis |

---

## Repository contents

| File | Description |
|---|---|
| `Customer_Reviews_Analysis.ipynb` | **Main deliverable.** Executed notebook with code, explanations, outputs, and technical + business conclusions for each part |
| `Project_Documentation.md` | Narrative documentation exported from the notebook (code hidden; outputs and figures kept) |
| `Project_Documentation_files/` | Figures referenced by `Project_Documentation.md` |
| `Project_Documentation_with_figures.zip` | The two items above bundled together |
| `Customer_Reviews_CRISP-DM.pptx` | 9-slide summary presentation organised by CRISP-DM phase |
| `amazon_reviews_lab.csv` | Input data (997 reviews × 9 columns) |
| `README.md` | This file |

---

## Dataset

`amazon_reviews_lab.csv` – 997 reviews of 40 products, May 2000 – Jul 2014, no missing values or duplicate texts.

| Column | Meaning |
|---|---|
| `product_id` | Product identifier |
| `rating` | 1–5 stars (**target** in Part 3) |
| `review_text`, `review_summary` | Full review and its headline |
| `review_time_raw`, `unix_review_time`, `timestamp` | Review date in three formats |
| `sentiment_label` | negative / neutral / positive – **a recode of `rating`**, so it is never used as a predictor (target leakage) |
| `review_length_words` | Word count |

Key facts: 5★ = 58 % of reviews (imbalanced); 97 % of reviews fall in Jan 2010 – Jun 2014; the products are mostly Nook / Kindle e-readers, TV mounts, HDMI cables and SD cards.

---

## How to run

### Requirements
* Python **3.9 – 3.12** (TensorFlow requirement; 3.13 needs TensorFlow ≥ 2.20)
* Packages: `numpy pandas matplotlib seaborn scipy nltk scikit-learn statsmodels tensorflow`
* PyTorch is **optional** (only for one comparison cell)
* Internet access for the first run (NLTK data download, and package install if needed)

### Steps
1. Put `Customer_Reviews_Analysis.ipynb` and `amazon_reviews_lab.csv` in the same folder.
2. Open the notebook in Jupyter / JupyterLab / VS Code / Colab.
3. **Run all cells.** Cell **0.0** checks the required packages and installs any that are missing. After a large install (TensorFlow) you may need to **restart the kernel** and run all cells again.
4. Full run takes a few minutes on a CPU (the 10-model tuning loop is the longest step).

If automatic installation fails, run this in a terminal and restart the kernel:

```bash
pip install numpy pandas matplotlib seaborn scipy nltk scikit-learn statsmodels tensorflow
```

Optional PyTorch comparison (cell 3.6): `pip install torch`, then re-run that cell. Without it the cell prints a skip message and the rest of the notebook is unaffected.

---

## Notebook structure

| Section | Content |
|---|---|
| **Intro** | Business understanding, data understanding and a CRISP-DM map for all three models |
| **Part 0 – Setup** | 0.0 package check · 0.1 all imports in one cell (grouped Shared / NLP / Time series / Neural networks) · 0.2 seeds, style, NLTK data · 0.3 load + schema validation |
| **Part 1 – NLP** | 1.1 exploration and text-quality audit · 1.2 preprocessing pipeline (`preprocess_text`), stage-by-stage view, stemming vs lemmatisation · 1.3 words, bigrams, trigrams, sentiment and product comparison · 1.4 does preprocessing help a classifier? · 1.5 reflection, technical conclusion, business recommendations |
| **Part 2 – Time series** | 2.1 overview, monthly resampling, analysis window, full-history sensitivity check, rolling averages · 2.2 stationarity (ADF + KPSS), log and differencing · 2.3 decomposition · 2.4 ACF/PACF and AR/MA/ARMA/ARIMA search · 2.5 hold-out forecast vs baselines, residual diagnostics · 2.6 12-month forecast · 2.7 reflection, conclusions |
| **Part 3 – Neural network** | 3.1 split, TF-IDF feature-count test, one-hot targets, class weights · 3.2 baselines · 3.3 MLP architecture and training · 3.4 evaluation · 3.5 hyper-parameter tuning · 3.6 framework comparison (Keras / scikit-learn / PyTorch) · 3.7 adding `review_summary` · 3.8 error analysis · 3.9 reflection, conclusions |
| **Overall conclusion** | Combined findings and recommendations |
| **Appendix** | Checklist mapping every ask of the lab brief and skeleton to the section that answers it |

Every code cell is followed by four short bullets: **What · Why/relevance · Output → interpretation · Action**.

---

## Key results

### NLP
* Preprocessing removed **50 %** of tokens and **27 %** of the vocabulary (7,532 → 5,509 lemmas) with no empty reviews; negations (*not, no, nor*) are deliberately kept.
* Complaints cluster on **customer service, returns/billing (credit card), "not work", battery life**; praise on **"work great / work well"**.
* E-readers average **3.8–3.95★**; TV mounts and cables **4.5–4.7★**.
* Cross-validated macro-F1 with preprocessing: 0.344 → 0.370 (small gain, within noise).

### Time series
* Analysis window: **Jan 2010 – Jun 2014 (54 months)**; the earlier history is 60 % empty months.
* Volume grew from about **11 to 25 reviews/month** with a step after Nov 2012; average rating rose **3.9 → 4.3**; 5★ share 49 % → 65 %.
* Volume is stationary after one difference → **ARIMA(1,1,1) on log(count)**. Residuals are white noise (Ljung-Box p = 0.58), but hold-out RMSE (≈ 8 reviews/month) is **no better than a naïve forecast**.
* 12-month forecast ≈ 18–20 reviews/month with a very wide 95 % band.

### Neural network
| Model (test set, 200 reviews) | Accuracy | Macro-F1 |
|---|---|---|
| Majority class (always 5★) | 0.580 | 0.147 |
| Logistic regression | 0.575 | **0.369** |
| Keras MLP | 0.525 | 0.298 |
| Keras MLP (tuned) | 0.535 | 0.312 |
| scikit-learn MLP | 0.535 | 0.256 |

* 5★ and 1★ are predicted reasonably; 2★ and 3★ are essentially not (very few examples).
* **76.5 %** of predictions are correct as negative / neutral / positive; **80 %** are within ±1 star.
* The network over-fits (train 0.92 vs validation 0.55); tuning and a second framework do not change that. Adding `review_summary` helps slightly.

---

## Business recommendations (summary)
1. **Complaints:** build a taxonomy (support, returns, billing, reliability, battery) and fix e-reader issues first.
2. **Planning:** expect ~15–25 reviews/month with surge capacity of 40+ (Dec–Feb); report rolling averages rather than single months.
3. **Automation:** use automatic scoring for coarse triage (negative vs positive), start with logistic regression, route mixed or low-confidence reviews to people, and collect more 2–3★ examples.

---

## Method notes and limitations
* **Reproducibility:** seed 42 everywhere; the delivered notebook was executed end to end with no errors.
* **No leakage:** `sentiment_label` is excluded from models; TF-IDF is fitted on the training split only; tuning uses a validation set, and the test set is evaluated once per model.
* **Small data:** about 1,000 reviews, mixed products, a 54-month series, and only 10 2★ reviews in the test set – results are directional and should be re-validated on more data.
* **Seasonality** (Dec–Feb peak, October trough) rests on only 4.5 yearly cycles and is tentative.
* **PyTorch** code is included but was **not executed** (not installed in the build environment); Keras and scikit-learn runs are complete.
* **Deployment** (CRISP-DM) is out of scope for this lab.
* The presentation and `Project_Documentation.md` were generated before cell 0.0 (package check) was added to the notebook; the analysis and numbers are unchanged.
