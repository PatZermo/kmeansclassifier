from pathlib import Path
import csv
import json

import joblib


NEW_TEXTS_PATH = Path(__file__).with_name("new_texts.csv")
OUTPUT_PATH = Path(__file__).with_name("clustered_texts.csv")
MODELS_DIR = Path(__file__).with_name("models")
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
CLUSTER_LABELS_PATH = MODELS_DIR / "cluster_labels.json"


# Loads new unlabeled texts from a CSV file.
def load_new_texts(path: Path) -> list[dict[str, str]]:
    """Read new texts that need a cluster assignment."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Loads the trained vectorizer and K-Means model from disk.
def load_artifacts():
    """Load saved model artifacts created by train.py."""
    if (
        not VECTORIZER_PATH.exists()
        or not MODEL_PATH.exists()
        or not CLUSTER_LABELS_PATH.exists()
    ):
        raise FileNotFoundError("Run python train.py before running predict.py.")

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    with CLUSTER_LABELS_PATH.open(encoding="utf-8") as file:
        cluster_labels = json.load(file)

    return vectorizer, model, cluster_labels


# Writes prediction results to a CSV file.
def save_predictions(rows: list[dict[str, str]], path: Path) -> None:
    """Save texts with their predicted cluster number and interpreted label."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["cluster", "predicted_label", "text"])
        writer.writeheader()
        writer.writerows(rows)


# Assigns clusters to new texts without training again.
def main() -> None:
    rows = load_new_texts(NEW_TEXTS_PATH)
    texts = [row["text"] for row in rows]

    vectorizer, model, cluster_labels = load_artifacts()
    matrix = vectorizer.transform(texts)
    clusters = model.predict(matrix)

    for row, cluster_id in zip(rows, clusters):
        row["cluster"] = str(cluster_id)
        # The label is the majority reference label saved for this cluster in train.py.
        row["predicted_label"] = cluster_labels[row["cluster"]]

    save_predictions(rows, OUTPUT_PATH)

    print("Predicted clusters for new texts\n")
    for row in rows:
        print(f"Cluster {row['cluster']} ({row['predicted_label']}) | {row['text']}")

    print(f"\nSaved predictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
