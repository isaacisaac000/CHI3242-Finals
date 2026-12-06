import json
import os
import re
from collections import Counter

import joblib
import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data-sets")
DATA_PATH = os.path.join(DATA_DIR, "douban.json")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def read_reviews_txt(filename):
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    reviews = []
    current = []
    started = False
    for line in lines:
        if re.fullmatch(r"\d+", line.strip()):
            if current:
                reviews.append({"text": "\n".join(current).strip()})
            current = []
            started = True
        elif started:
            current.append(line)
    if current:
        reviews.append({"text": "\n".join(current).strip()})
    return [r for r in reviews if r["text"]]


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    positive = [d for d in data if d["label"] in (5, 4)]
    negative = [d for d in data if d["label"] in (2, 1)]

    n = min(len(positive), len(negative))
    positive = positive[:n]
    negative = negative[:n]

    positive = [{"text": d["text"], "label": 1} for d in positive]
    negative = [{"text": d["text"], "label": 0} for d in negative]

    positive += [{"text": r["text"], "label": 1}
                 for r in read_reviews_txt("Positive Reviews.txt")]
    negative += [{"text": r["text"], "label": 0}
                 for r in read_reviews_txt("Negative Reviews.txt")]

    reviews = positive + negative

    labels = Counter(d["label"] for d in reviews)
    print(f"Total reviews kept: {len(reviews)}")
    print(f"Positive (4-5 stars, label 1): {labels[1]}")
    print(f"Negative (1-2 stars, label 0): {labels[0]}")

    for r in reviews:
        r["tokens"] = " ".join(jieba.cut(r["text"]))

    y = [r["label"] for r in reviews]
    train, test = train_test_split(
        reviews, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain: {len(train)}  Test: {len(test)}")

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(r["tokens"] for r in train)
    X_test = vectorizer.transform(r["tokens"] for r in test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, [r["label"] for r in train])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model},
                os.path.join(OUTPUT_DIR, "sentiment_model.joblib"))
    print(f"\nSaved model to outputs/sentiment_model.joblib")

    y_pred = model.predict(X_test)
    print("\n=== Evaluation on test set ===")
    print(f"Accuracy:  {accuracy_score([r['label'] for r in test], y_pred):.4f}")
    print(f"Precision: {precision_score([r['label'] for r in test], y_pred):.4f}")
    print(f"Recall:    {recall_score([r['label'] for r in test], y_pred):.4f}")
    print(f"F1:        {f1_score([r['label'] for r in test], y_pred):.4f}")
    cm = confusion_matrix([r["label"] for r in test], y_pred)
    print("Confusion matrix (rows = true 0/1, cols = predicted 0/1):")
    print(cm)

    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    mean_tfidf = np.asarray(X_train.mean(axis=0)).ravel()

    top_pos = np.argsort(coefs)[-20:][::-1]
    top_neg = np.argsort(coefs)[:20]

    print("\n=== 20 most positive-weight words ===")
    print(f"{'word':<12}{'coef':>10}{'mean tfidf':>12}")
    top_pos_words = []
    for i in top_pos:
        print(f"{feature_names[i]:<12}{coefs[i]:>10.4f}{mean_tfidf[i]:>12.6f}")
        top_pos_words.append({"word": feature_names[i],
                              "coef": float(coefs[i]),
                              "mean_tfidf": float(mean_tfidf[i])})

    print("\n=== 20 most negative-weight words ===")
    print(f"{'word':<12}{'coef':>10}{'mean tfidf':>12}")
    top_neg_words = []
    for i in top_neg:
        print(f"{feature_names[i]:<12}{coefs[i]:>10.4f}{mean_tfidf[i]:>12.6f}")
        top_neg_words.append({"word": feature_names[i],
                              "coef": float(coefs[i]),
                              "mean_tfidf": float(mean_tfidf[i])})

    pos_train = [r for r in train if r["label"] == 1]
    neg_train = [r for r in train if r["label"] == 0]
    pos_counts = Counter()
    neg_counts = Counter()
    for r in pos_train:
        pos_counts.update(r["tokens"].split())
    for r in neg_train:
        neg_counts.update(r["tokens"].split())
    n_pos_tokens = sum(pos_counts.values())
    n_neg_tokens = sum(neg_counts.values())

    common = [w for w, _ in (pos_counts + neg_counts).most_common(200)]

    def zscore(w):
        p1 = pos_counts[w] / n_pos_tokens
        p2 = neg_counts[w] / n_neg_tokens
        p = (pos_counts[w] + neg_counts[w]) / (n_pos_tokens + n_neg_tokens)
        se = np.sqrt(p * (1 - p) * (1 / n_pos_tokens + 1 / n_neg_tokens))
        return (p1 - p2) / se if se > 0 else 0.0

    common_words = []
    for rank, w in enumerate(common, 1):
        common_words.append({
            "rank": rank,
            "word": w,
            "pos_freq": pos_counts[w] / n_pos_tokens * 10000,
            "neg_freq": neg_counts[w] / n_neg_tokens * 10000,
            "z": float(zscore(w)),
        })

    metrics = {
        "n_total": len(reviews),
        "n_pos": labels[1],
        "n_neg": labels[0],
        "n_train": len(train),
        "n_test": len(test),
        "accuracy": float(accuracy_score([r["label"] for r in test], y_pred)),
        "precision": float(precision_score([r["label"] for r in test], y_pred)),
        "recall": float(recall_score([r["label"] for r in test], y_pred)),
        "f1": float(f1_score([r["label"] for r in test], y_pred)),
        "confusion_matrix": cm.tolist(),
        "top_pos_words": top_pos_words,
        "top_neg_words": top_neg_words,
        "common_words": common_words,
    }
    with open(os.path.join(OUTPUT_DIR, "eval_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("\nSaved: outputs/eval_metrics.json")

    print("\n=== 200 most common words: frequency and z-score ===")
    print(f"{'rank':<5}{'word':<12}{'pos/10k':>10}{'neg/10k':>10}{'z':>10}")
    for rank, w in enumerate(common, 1):
        pos_freq = pos_counts[w] / n_pos_tokens * 10000
        neg_freq = neg_counts[w] / n_neg_tokens * 10000
        print(f"{rank:<5}{w:<12}{pos_freq:>10.2f}{neg_freq:>10.2f}{zscore(w):>10.2f}")


if __name__ == "__main__":
    main()
