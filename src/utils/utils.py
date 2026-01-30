import logging
import nltk
from sklearn.metrics import silhouette_score
from sklearn.metrics import confusion_matrix
from nltk.tokenize import sent_tokenize
import numpy as np
import faiss
import time


nltk.download('punkt_tab')
nltk.download('punkt')

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def calculate_silhouette_score(reduced_embeddings, labels):
    # Check for valid number of clusters
    if len(set(labels)) <= 1:  # Silhouette score is undefined for 1 or fewer clusters
        return -1  # Return -1 for invalid cases
    valid_indices = [i for i, label in enumerate(labels) if label != -1]
    filtered_embeddings = reduced_embeddings[valid_indices]
    filtered_labels = [labels[i] for i in valid_indices]

    return silhouette_score(filtered_embeddings, filtered_labels)


def calculate_false_class_metrics(ground_truth, predictions):

    # Convert to numpy arrays for easier processing
    ground_truth = np.array(ground_truth)
    predictions = np.array(predictions)

    # Identify invalid predictions (not 0 or 1)
    invalid_mask = ~np.isin(predictions, [0, 1])
    predictions[invalid_mask] = -1  # Assign a distinct incorrect label

    # Ensure alignment by replacing invalid predictions with incorrect class (assuming binary classification)
    corrected_predictions = np.where(invalid_mask, 1 - ground_truth, predictions)

    try:
        tn, fp, fn, tp = confusion_matrix(ground_truth, corrected_predictions, labels=[0, 1]).ravel()
    except ValueError as e:
        raise ValueError("Check your input data: Ensure ground truth and predictions are aligned.") from e

    precision = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return precision, recall, f1

