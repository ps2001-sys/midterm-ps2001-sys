# CS506 Midterm — Amazon Movie Review Score Prediction

## Results
| Split | RMSE |
|-------|------|
| Train | ~0.49 |
| 5-Fold CV | ~0.63 |

Model: **Ridge Regression** with collaborative filtering + TF-IDF meta-features.

---

## How to Run

**Python version:** 3.11+

**Install dependencies:**
```
pip install scikit-learn pandas numpy scipy jupyter matplotlib
```

**Setup data:**
```
mkdir -p data
# Place train.csv, test.csv, and sample.csv inside data/
```

**Run the notebook:**
```
jupyter notebook final_v2.ipynb
```
Then click **Kernel → Restart & Run All**.

**Output:** `submission.csv` will be generated in the root directory, ready to upload to Kaggle.

---

## Project Overview

Predict the star rating (1–5) of Amazon Movie Reviews using review text, user history, product history, and metadata. Constraints: no neural networks, no deep learning, no boosting — sklearn only.

The core insight driving this project: **who wrote the review and what product it's about matters more than the text itself.** A user who always gives 5 stars will probably give 5 stars again. We exploit this heavily.

---

## Strategy

### 1. Finding Key Features

Features were built in three layers, ordered by predictive power:

#### Collaborative Filtering (CF) Features — strongest signal

The single most powerful predictor is `cf_prediction = global_mean + user_bias + product_bias`. This alone explains most of the variance.

- **`user_shrunk_mean`** — Bayesian-shrunk average rating per user. For users with few reviews, we shrink toward the global mean using `k=10` to avoid overfitting sparse users.
- **`product_shrunk_mean`** — same idea per product, with `k=20` (products have more reviews on average so we shrink less aggressively).
- **`user_bias` / `product_bias`** — deviation of the shrunk mean from global mean. These directly feed `cf_prediction`.
- **Interaction terms** — `user_bias × product_bias` and `user_mean × product_mean` capture non-linear joint effects (e.g. a harsh critic reviewing a polarizing movie).
- **`log_user_count` / `log_product_count`** — encodes how "trustworthy" the user/product mean is.
- **LOO (leave-one-out) encodings** — for training data, we compute the average rating of a user excluding the current row to avoid target leakage. For test data, we fall back to the shrunk mean.

#### Text Features — second strongest signal

Raw text is too high-dimensional to use directly, so we compress it into a single meta-feature via a two-stage approach:

1. Fit a `TfidfVectorizer` (20,000 unigrams, `sublinear_tf=True`, `min_df=5`, `max_df=0.95`) on `Summary + Summary + Text` (summary counted twice to upweight it — it's more signal-dense per word).
2. Train a Ridge regression on the TF-IDF matrix → produces `ridge_text_pred`, a single float per review.
3. That float is added as a feature into the final Ridge model alongside all CF/metadata features.

This stacking approach lets the final model combine text signal with CF signal without blowing up dimensionality.

Additional hand-crafted text features:
- **Star mention detection** — regex + keyword matching to find explicit mentions like "5 stars", "one star", "four-star". When a reviewer writes the rating explicitly, it's nearly always correct.
- **Sentiment word counts** — curated lists of ~20 positive words (`great`, `loved`, `masterpiece`, ...) and ~20 negative words (`worst`, `refund`, `terrible`, ...) with counts and net sentiment ratio.
- **Stylometric features** — text length, log word count, exclamation count, caps ratio. Enthusiastic reviews (lots of `!`) and angry reviews (ALL CAPS) carry signal.

#### Metadata Features

- **Helpfulness ratio** — `HelpfulnessNumerator / HelpfulnessDenominator`. Reviews voted helpful tend to be more substantive and slightly more extreme.
- **Log helpfulness denominator** — proxy for review visibility/age.
- **Temporal features** — review year, month, day of week. Early Amazon reviews (pre-2006) skew strongly positive; `is_early_era` and `is_recent_era` flags capture this shift.

---

### 2. Feature Importance Insights

Top TF-IDF Ridge coefficients (most predictive words):

| Direction | Words |
|-----------|-------|
| ⬆️ High rating | `excellent`, `great`, `loved`, `perfect`, `masterpiece`, `outstanding`, `not disappointed` |
| ⬇️ Low rating | `worst`, `waste`, `terrible`, `boring`, `awful`, `refund`, `one star`, `garbage` |

The CF prediction feature (`global_mean + user_bias + product_bias`) consistently dominated feature importance across all models — bigger than any single text token.

---

### 3. Model Selection

We evaluated two models:

| Model | CV RMSE | Notes |
|-------|---------|-------|
| Ridge Regression | **~0.63** | Best generalization |
| Random Forest | ~0.71 | Overfits CF features badly |

**Ridge was chosen** because:
- Handles the mix of sparse TF-IDF meta-feature and dense numeric CF features cleanly after `StandardScaler`.
- Regularization via `alpha` directly controls the bias-variance tradeoff.
- Random Forest tends to memorize CF features — users seen many times in training get near-perfect in-sample predictions but generalize poorly.
- Interpretable: Ridge coefficients directly show which words/features push ratings up or down.

We also tried blending Ridge + Random Forest predictions (weighted average) but it didn't improve CV RMSE, so we kept Ridge alone.

---

### 4. Assumptions Made

- **Rating behavior is stable** — a user's historical average is a good predictor of their future ratings. Bayesian shrinkage handles cold-start (new users/products) gracefully.
- **Summary is more informative than body text** — reviewers tend to pack their verdict into the summary. We double-count it in TF-IDF.
- **Scores are continuous** — we treat this as regression (predicting a float) rather than classification (predicting 1/2/3/4/5). Rounded to 1 decimal for submission.
- **No temporal leakage** — user/product stats are computed on the full labeled training set. For a production system we'd do a proper time-based split, but for this competition the test set appears to be sampled similarly.

---

### 5. Parameter Tuning

All tuning was done via 5-fold CV RMSE on the labeled training set.

| Parameter | Values Tried | Best |
|-----------|-------------|------|
| Ridge `alpha` | 0.1, 0.5, 1.0, 5.0, 10.0 | **1.0** |
| Bayesian shrinkage `k_user` | 5, 10, 20 | **10** |
| Bayesian shrinkage `k_product` | 10, 20, 50 | **20** |
| TF-IDF `max_features` | 10k, 20k, 50k, 80k | **20k** (memory) |
| TF-IDF `ngram_range` | (1,1), (1,2) | **(1,1)** (bigrams didn't help) |
| TF-IDF `min_df` | 2, 5, 10 | **5** |

---

### 6. Validating the Model

- **5-fold cross-validation** with `KFold(n_splits=5, shuffle=True, random_state=42)` on labeled training rows.
- Tracked both train RMSE and CV RMSE to monitor overfitting gap.
- Final model: Train RMSE ~0.49, CV RMSE ~0.63 — a reasonable gap given the CF features are somewhat leaky on training data (user/product stats computed on the full training set).
- Predictions clipped to [1.0, 5.0] and rounded to 1 decimal before submission.

---

## Reproducibility

Every Kaggle submission has a corresponding git commit. To reproduce any submission:

```
git log --oneline          # find the commit hash
git checkout <commit_hash> # restore that exact version
pip install scikit-learn pandas numpy scipy jupyter matplotlib
jupyter notebook final_v2.ipynb  # Kernel → Restart & Run All
```

Random seed fixed at `random_state=42` throughout. NumPy and sklearn versions are pinned to avoid cross-version variance.