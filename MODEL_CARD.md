# Sentiment Classifier

## Data
- `train.csv`: training set
- `dev.csv`: development set for evaluation
- `test.csv`: test set (labels hidden)

## Baseline
- **TF-IDF + Logistic Regression**
- Trained using scikit-learn
- Dev set accuracy: ~75% (example from experiments)

## Improvements
- Added `class_weight="balanced"` to handle imbalance.
- Stopword removal via TF-IDF.
- These changes improved F1 for the minority class.

## Error Analysis
1. Sarcasm is misclassified (“Yeah, wonderful…” predicted positive).
2. Very short texts like “bad.” sometimes fail.
3. Mixed reviews (positive + negative) confuse the model.

## Robustness Observations
- Emojis are ignored (not in TF-IDF vocab).
- Typos reduce recall.
- Case-insensitive: works regardless of capitalization.
