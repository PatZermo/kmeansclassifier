# Text Classifier MVP

Small MVP for unsupervised text clustering with K-Means.

The project separates training from prediction:

- `train.py` trains the TF-IDF vectorizer and K-Means model once, then saves them.
- `predict.py` loads the saved artifacts and assigns clusters plus interpreted labels to new texts without retraining.

## Files

- `training_texts.csv`: unlabeled texts used to create the clusters.
- `labeled_test_texts.csv`: the same training texts with reference labels, used only for evaluation.
- `new_texts.csv`: new unlabeled texts to assign to existing clusters.
- `train.py`: trains and saves the model artifacts.
- `predict.py`: loads the saved artifacts and writes predictions to `clustered_texts.csv`.
- `models/`: saved vectorizer, K-Means model, and cluster-to-label map.

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train and save the model:

```bash
python train.py
```

Assign clusters to new texts:

```bash
python predict.py
```

## Notes

K-Means is unsupervised, so cluster numbers do not automatically mean `news`, `diary`, or `poem`.
The labeled test file is used only after training to inspect and evaluate the discovered clusters.
After training, the project saves a cluster-to-label map based on the majority reference label inside each cluster. `predict.py` uses that map to print labels such as `news`, `diary`, or `poem` for new texts.
