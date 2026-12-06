import argparse
import csv
import os
import re

import joblib
import jieba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import opencc

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
CORPORA_DIRS = ["Corpora 07-18", "Corpora 19-27", "Corpora 28-36"]
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SEPARATOR_RE = re.compile(r"-{12,13}")
SENTENCE_END_RE = re.compile(r"[。！？]\s*$")


def convert_to_simplified(text):
    cc = opencc.OpenCC("t2s")
    return cc.convert(text)


def read_passages(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = convert_to_simplified(text)
    chunks = SEPARATOR_RE.split(text)
    passages = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if re.fullmatch(r"鲁迅 Corpora \d+", chunk):
            continue
        if not SENTENCE_END_RE.search(chunk):
            sentences = re.findall(r"[^。！？]*[。！？]|[^。！？]+$", chunk)
            if sentences:
                chunk = "".join(sentences).strip()
        passages.append(chunk)
    return passages


def year_of(filename):
    m = re.search(r"(\d{4})", filename)
    return int(m.group(1)) if m else 0


def score_texts(texts, vectorizer, model):
    scores = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i + 64]
        tokens = [" ".join(jieba.cut(t)) for t in batch]
        X = vectorizer.transform(tokens)
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        pos = proba[:, classes.index(1)]
        neg = proba[:, classes.index(0)]
        scores.extend((pos - neg).tolist())
    return scores


def moving_average(scores, window=10):
    arr = np.asarray(scores, dtype=float)
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        if i - lo + 1 == window:
            out[i] = arr[lo:i + 1].mean()
    return out


def load_all_files(folders):
    entries = []
    for folder in folders:
        dir_path = os.path.join(BASE_DIR, folder)
        for f in os.listdir(dir_path):
            if f.endswith(".txt"):
                entries.append((folder, os.path.join(dir_path, f), year_of(f)))
    entries.sort(key=lambda e: e[2])
    return entries


def gather_passages(entries):
    texts = []
    for _, path, _ in entries:
        texts.extend(read_passages(path))
    return [t for t in texts if t.strip()]


def write_outputs(texts, scores, title, csv_name, png_name):
    csv_path = os.path.join(OUTPUT_DIR, csv_name)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["passage_number", "score", "text"])
        for n, (s, t) in enumerate(zip(scores, texts), 1):
            writer.writerow([n, f"{s:.4f}", t])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(1, len(scores) + 1), scores, linewidth=0.6,
            alpha=0.5, label="score")
    ma = moving_average(scores)
    ax.plot(range(1, len(scores) + 1), ma, linewidth=2, color="red",
            label="10-passage moving average")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("passage number")
    ax.set_ylabel("score (P(pos) - P(neg))")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    png_path = os.path.join(OUTPUT_DIR, png_name)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {csv_path}\nSaved: {png_path}")


def report(texts, scores):
    order = np.argsort(scores)
    print(f"Passages: {len(scores)}")
    print("Highest 3:")
    for i in order[::-1][:3]:
        print(f"  #{i+1}  score={scores[i]:+.4f}  {texts[i][:40]!r}")
    print("Lowest 3:")
    for i in order[:3]:
        print(f"  #{i+1}  score={scores[i]:+.4f}  {texts[i][:40]!r}")


def process_folder(folder, vectorizer, model):
    entries = load_all_files([folder])
    texts = gather_passages(entries)
    scores = score_texts(texts, vectorizer, model)

    stem = folder.replace(" ", "_").lower()
    write_outputs(texts, scores, folder,
                  f"sentiment_arc_{stem}.csv", f"sentiment_arc_{stem}.png")

    print(f"\n=== {folder} ===")
    print(f"Files: {', '.join(str(e[2]) for e in entries)}")
    report(texts, scores)


def process_all(folders, vectorizer, model):
    entries = load_all_files(folders)
    texts = gather_passages(entries)
    scores = score_texts(texts, vectorizer, model)

    write_outputs(texts, scores, "Lu Xun corpus (all periods, chronological)",
                  "sentiment_arc.csv", "sentiment_arc.png")

    print("\n=== Entire corpus (chronological) ===")
    print(f"Files: {', '.join(str(e[2]) for e in entries)}")
    report(texts, scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", choices=CORPORA_DIRS,
                        help="process a single corpora folder "
                             "(default: the entire corpus chronologically)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bundle = joblib.load(os.path.join(OUTPUT_DIR, "sentiment_model.joblib"))
    vectorizer, model = bundle["vectorizer"], bundle["model"]

    if args.folder:
        process_folder(args.folder, vectorizer, model)
    else:
        process_all(CORPORA_DIRS, vectorizer, model)


if __name__ == "__main__":
    main()
