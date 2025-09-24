import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import os

TRAIN_PATH = "data/sentiment/train.csv"
DEV_PATH = "data/sentiment/dev.csv"
TEST_PATH = "data/sentiment/test.csv"
OUTPUT_PATH = "submissions/sentiment_test_predictions.csv"

def main():
    train_df = pd.read_csv(TRAIN_PATH)
    dev_df = pd.read_csv(DEV_PATH)
    test_df = pd.read_csv(TEST_PATH)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    pipeline.fit(train_df["text"], train_df["label"])
    preds = pipeline.predict(dev_df["text"])
    print(classification_report(dev_df["label"], preds))

    test_preds = pipeline.predict(test_df["text"])
    out = pd.DataFrame({"text": test_df["text"], "label": test_preds})

    os.makedirs("submissions", exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False)

if __name__ == "__main__":
    main()

