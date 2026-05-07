from pathlib import Path
import csv
import json
import os

# Limit the number of CPU cores used by joblib on macOS to avoid noisy warnings.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score


TRAINING_DATA_PATH = Path(__file__).with_name("training_texts.csv")
LABELED_TEST_DATA_PATH = Path(__file__).with_name("labeled_test_texts.csv")
MODELS_DIR = Path(__file__).with_name("models")
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
CLUSTER_LABELS_PATH = MODELS_DIR / "cluster_labels.json"
N_CLUSTERS = 3


# Loads rows from a CSV file.
def load_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file and return each row as a dictionary."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Checks that training and test files contain the same texts.
def validate_matching_texts(
    training_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
) -> None:
    """Make sure the labeled test file matches the training input file."""
    training_texts = [row["text"] for row in training_rows]
    test_texts = [row["text"] for row in test_rows]

    if training_texts != test_texts:
        raise ValueError(
            "training_texts.csv and labeled_test_texts.csv must contain the same texts in the same order."
        )


# Trains the vectorizer and K-Means model.
def train_model(texts: list[str]) -> tuple[TfidfVectorizer, KMeans]:
    """Convert texts to TF-IDF vectors and train K-Means."""
    # Unigrams and bigrams help the model use both single words and short phrases.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=500,
    )
    matrix = vectorizer.fit_transform(texts)

    # random_state makes the output reproducible every time the script runs.
    model = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)
    model.fit(matrix)
    return vectorizer, model


# Counts reference labels found inside one cluster.
def label_mix(rows: list[dict[str, str]]) -> dict[str, int]:
    """Count reference labels inside a cluster after the model has run."""
    # This does not decide the cluster name from the first text.
    # It counts every reference label in the cluster.
    # Example: {"news": 6} means the cluster is clean.
    # Example: {"news": 5, "poem": 1} means K-Means mixed one poem into news.
    labels = sorted({row["label"] for row in rows})
    return {
        label: sum(1 for row in rows if row["label"] == label)
        for label in labels
    }


# Chooses the most common reference label for each cluster.
def build_cluster_label_map(rows: list[dict[str, str]]) -> dict[str, str]:
    """Map each cluster number to its majority reference label."""
    cluster_labels = {}

    for cluster_id in sorted({row["cluster"] for row in rows}):
        group = [row for row in rows if row["cluster"] == cluster_id]
        counts = label_mix(group)
        majority_label = max(counts, key=counts.get)
        cluster_labels[cluster_id] = majority_label

    return cluster_labels


# Saves trained objects so prediction can run without retraining.
def save_artifacts(
    vectorizer: TfidfVectorizer,
    model: KMeans,
    cluster_labels: dict[str, str],
) -> None:
    """Save the vectorizer and model to the models directory."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)
    with CLUSTER_LABELS_PATH.open("w", encoding="utf-8") as file:
        json.dump(cluster_labels, file, indent=2)


# Runs the full training and evaluation workflow.
def main() -> None:
    training_rows = load_rows(TRAINING_DATA_PATH)
    test_rows = load_rows(LABELED_TEST_DATA_PATH)
    validate_matching_texts(training_rows, test_rows)

    # Only the unlabeled training texts are used to fit the model.
    texts = [row["text"] for row in training_rows]
    labels = [row["label"] for row in test_rows]

    vectorizer, model = train_model(texts)

    # K-Means returns one cluster number for each unlabeled training text.
    # Because labeled_test_texts.csv has the same texts in the same order, we can
    # copy those cluster numbers onto the labeled rows in memory.
    # This does not change labeled_test_texts.csv on disk.
    for row, cluster_id in zip(test_rows, model.labels_):
        row["cluster"] = str(cluster_id)

    # After the model assigns clusters, we use the labeled test file to create
    # a human-readable interpretation like {"0": "diary", "1": "poem"}.
    # This map is saved so predict.py can print labels for new texts.
    cluster_labels = build_cluster_label_map(test_rows)
    save_artifacts(vectorizer, model, cluster_labels)

    print("Training complete. Saved model artifacts:")
    print(f"- {VECTORIZER_PATH}")
    print(f"- {MODEL_PATH}")
    print(f"- {CLUSTER_LABELS_PATH}\n")

    print("Evaluation on labeled test data\n")
    # Go through each cluster ID and collect the rows assigned to that cluster.
    # The reference labels are shown only to inspect how clean each cluster is.
    # K-Means does not know that "cluster 0" means "diary", "news", or "poem".
    # We interpret a cluster by looking at all reference labels inside it.
    for cluster_id in sorted(set(model.labels_)):
        group = [row for row in test_rows if int(row["cluster"]) == cluster_id]
        print(f"Cluster {cluster_id} | reference label mix: {label_mix(group)}")
        for row in group:
            print(f"- [{row['label']}] {row['text']}")
        print()

    # This compares discovered clusters with the reference labels after training.
    # The score does not require cluster numbers to match category names.
    # It only checks whether texts from the same real category ended up together.
    score = adjusted_rand_score(labels, model.labels_)
    print(f"Adjusted Rand Index against reference labels: {score:.3f}")


if __name__ == "__main__":
    main()
