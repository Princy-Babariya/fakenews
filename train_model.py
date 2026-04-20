import json
import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from fake_news_model import MODEL_PATH, FakeNewsDetector, convert_label


AMBIGUOUS_LABELS = {"half-true"}
USE_LIAR_DATA = False
MAX_SAMPLES_PER_CLASS = 12000


def normalize_article_text(text):
    text = str(text or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[A-Z][A-Z\s\.\-']{2,}\s*\([A-Za-z\s\.\-]+\)\s*-\s*", "", text)
    text = re.sub(r"Photo by [^.]+(?:\.)?", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"pic\.twitter\.com/\S+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def combine_title_and_text(df, title_col="title", text_col="text"):
    title = df[title_col].fillna("").astype(str).str.strip()
    body = df[text_col].fillna("").astype(str).str.strip()
    combined = (title + ". " + body).str.strip(". ").str.strip()
    return combined.apply(normalize_article_text)


def load_dataset():
    fake = pd.read_csv("Fake.csv")
    true = pd.read_csv("True.csv")

    fake["label"] = 0
    true["label"] = 1

    fake = fake.assign(text=combine_title_and_text(fake))
    true = true.assign(text=combine_title_and_text(true))

    fake = fake.drop_duplicates(subset=["text"]).copy()
    true = true.drop_duplicates(subset=["text"]).copy()

    base_df = pd.concat([fake[["text", "label"]], true[["text", "label"]]], axis=0)

    if USE_LIAR_DATA:
        liar = pd.read_excel("liar_data.xlsx")
        liar_df = liar[["Text", "Label"]].rename(columns={"Text": "text", "Label": "label"})
        liar_df["label"] = liar_df["label"].astype(str).str.strip().str.lower()
        liar_df = liar_df[~liar_df["label"].isin(AMBIGUOUS_LABELS)].copy()
        liar_df["label"] = liar_df["label"].apply(convert_label)
        liar_df["text"] = liar_df["text"].apply(normalize_article_text)
        liar_df = liar_df.drop_duplicates(subset=["text"]).copy()
        df = pd.concat([base_df, liar_df], axis=0, ignore_index=True)
    else:
        df = base_df.copy()

    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 40]
    df = df.drop_duplicates(subset=["text"]).copy()
    sampled_parts = []
    for label_value in sorted(df["label"].unique()):
        part = df[df["label"] == label_value].copy()
        sample_size = min(len(part), MAX_SAMPLES_PER_CLASS)
        sampled_parts.append(part.sample(sample_size, random_state=42))
    df = pd.concat(sampled_parts, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def print_metrics(title, metrics):
    print(f"\n{title}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


def main():
    df = load_dataset()
    print("Training rows:", len(df))
    print("Class balance:")
    print(df["label"].value_counts().to_string())

    X_temp, X_test, y_temp, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.15,
        random_state=42,
        stratify=df["label"],
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.1765,
        random_state=42,
        stratify=y_temp,
    )

    detector = FakeNewsDetector(top_k_ensemble=3)
    detector.fit(X_train.tolist(), y_train.tolist(), X_val.tolist(), y_val.tolist())
    evaluation = detector.evaluate(X_test.tolist(), y_test.tolist())
    detector.save(MODEL_PATH)

    print("Model comparison on validation set:")
    for model_name, metrics in detector.validation_metrics.items():
        print_metrics(model_name, metrics)

    print("\nSelected best single model:", detector.best_model_name)
    print("Selected ensemble:", ", ".join(detector.ensemble_model_names))
    print(f"Dynamic suspicious threshold: {detector.suspicious_threshold:.4f}")
    print(f"Dynamic real threshold: {detector.real_decision_threshold:.4f}")
    print(f"Dynamic fake threshold: {detector.fake_decision_threshold:.4f}")

    print_metrics("Best model test metrics", evaluation["best_model"])
    print_metrics("Ensemble test metrics", evaluation["ensemble"])

    results_payload = {
        "validation_metrics": detector.validation_metrics,
        "test_metrics": evaluation,
        "best_model": detector.best_model_name,
        "ensemble_models": detector.ensemble_model_names,
        "suspicious_threshold": detector.suspicious_threshold,
        "real_decision_threshold": detector.real_decision_threshold,
        "fake_decision_threshold": detector.fake_decision_threshold,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/model_metrics.json", "w", encoding="utf-8") as results_file:
        json.dump(results_payload, results_file, indent=2)

    print(f"\nSaved improved detector to {MODEL_PATH}")
    print("Saved evaluation summary to results/model_metrics.json")


if __name__ == "__main__":
    main()
