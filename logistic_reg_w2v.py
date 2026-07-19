# Imports
import argparse
import html
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import gensim.downloader as api

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

print("Loading pre-trained embeddings...")
# Load FastText (fasttext-wiki-news-subwords-300)
fasttext_model = api.load("fasttext-wiki-news-subwords-300")
# Google News Word2Vec (word2vec-google-news-300)
google_model = api.load("word2vec-google-news-300")
# Load the pretrained embeddings
# embedding_model = api.load("glove-wiki-gigaword-100")
print("Embeddings loaded.")

class EvaluationMetrics:
    # Counts true positives, true negatives, false positives and false negatives.
    def confusion_matrix(self, y_true, y_pred):
        tp = tn = fp = fn = 0

        for true, pred in zip(y_true, y_pred):

            if true == 1 and pred == 1:
                tp += 1

            elif true == 0 and pred == 0:
                tn += 1

            elif true == 0 and pred == 1:
                fp += 1

            elif true == 1 and pred == 0:
                fn += 1

        return tp, tn, fp, fn

    # Calculates the percentage of all predictions that were correct.
    def accuracy(self, y_true, y_pred):
        correct = 0

        for true_label, predicted_label in zip(y_true, y_pred):
            if true_label == predicted_label:
                correct += 1

        return correct / len(y_true)

    # Calculates how often a positive prediction was correct.
    def precision(self, y_true, y_pred):
        tp, tn, fp, fn = self.confusion_matrix(y_true, y_pred)

        if tp + fp == 0:
            return 0.0

        return tp / (tp + fp)

    # Calculates how many real positive reviews were identified.
    def recall(self, y_true, y_pred):
        tp, tn, fp, fn = self.confusion_matrix(y_true, y_pred)

        if tp + fn == 0:
            return 0.0

        return tp / (tp + fn)

    # Combines precision and recall into one score.
    def f1_score(self, y_true, y_pred):
        precision_value = self.precision(y_true, y_pred)
        recall_value = self.recall(y_true, y_pred)

        if precision_value + recall_value == 0:
            return 0.0

        return (
            2
            * precision_value
            * recall_value
            / (precision_value + recall_value)
        )

    # Prints the evaluation results for one dataset.
    def print_report(self, title, y_true, y_pred):
        tp, tn, fp, fn = self.confusion_matrix(y_true, y_pred)

        print()
        print(title)
        print("TP:", tp)
        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("Accuracy:", round(self.accuracy(y_true, y_pred), 4))
        print("Precision:", round(self.precision(y_true, y_pred), 4))
        print("Recall:", round(self.recall(y_true, y_pred), 4))
        print("F1 Score:", round(self.f1_score(y_true, y_pred), 4))


# Removes HTML tags and normalizes spaces.
def normalize_review(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
def load_review_dataset(filename, dataset_name):

    dataframe = pd.read_csv(filename)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            dataset_name +
            " must contain review and sentiment columns."
        )

    dataframe = dataframe[
        ["review", "sentiment"]
    ].dropna().copy()

    dataframe["review"] = dataframe["review"].apply(
        normalize_review
    )

    dataframe["sentiment"] = (
        dataframe["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    allowed = {"positive", "negative"}

    if not set(dataframe["sentiment"]).issubset(allowed):
        raise ValueError("Invalid sentiment labels.")

    # Convert labels to integers
    dataframe["sentiment"] = dataframe["sentiment"].map({
        "negative": 0,
        "positive": 1
    })

    return dataframe

# create model
def create_model():
    return LogisticRegression(
        solver="liblinear",
        C=4.0,
        max_iter=1000,
        random_state=42
    )

# def tokenize(text):
#     return re.findall(r"\b\w+\b", text.lower())

# Bigram
def tokenize(text):
    words = re.findall(r"\b\w+\b", text.lower())
    bigrams = [
        f"{words[i]}_{words[i+1]}"
        for i in range(len(words) - 1)
    ]
    return words, bigrams

# review -> embedding (glove)
# def review_embedding(review):

#     vectors = []

#     for word in tokenize(review):
#         if word in embedding_model:
#             vectors.append(
#                 embedding_model[word]
#             )

#     if len(vectors) == 0:
#         return np.zeros(
#             embedding_model.vector_size
#         )

#     return np.mean(vectors, axis=0)


# def review_embedding(review):

#     google_vectors = []
#     fast_vectors = []

#     for word in tokenize(review):

#         if word in google_model:
#             google_vectors.append(
#                 google_model[word]
#             )

#         if word in fasttext_model:
#             fast_vectors.append(
#                 fasttext_model[word]
#             )

#     if len(google_vectors) == 0:
#         google_embedding = np.zeros(
#             google_model.vector_size
#         )
#     else:
#         google_embedding = np.mean(
#             google_vectors,
#             axis=0
#         )

#     if len(fast_vectors) == 0:
#         fast_embedding = np.zeros(
#             fasttext_model.vector_size
#         )
#     else:
#         fast_embedding = np.mean(
#             fast_vectors,
#             axis=0
#         )

#     return np.concatenate(
#         [
#             google_embedding,
#             fast_embedding
#         ]
#     )

# for bigrams
def review_embedding(review):
    words, bigrams = tokenize(review)

    google_vectors = []
    fast_vectors = []

    for word in words:
        if word in google_model:
            google_vectors.append(google_model[word])
        if word in fasttext_model:
            fast_vectors.append(fasttext_model[word])

    # check bigrams in google_model (it has some phrase entries)
    for bigram in bigrams:
        if bigram in google_model:
            google_vectors.append(google_model[bigram])
        # fasttext typically won't have these, skip or check anyway
        if bigram in fasttext_model:
            fast_vectors.append(fasttext_model[bigram])

    google_embedding = (
        np.mean(google_vectors, axis=0)
        if google_vectors else np.zeros(google_model.vector_size)
    )
    fast_embedding = (
        np.mean(fast_vectors, axis=0)
        if fast_vectors else np.zeros(fasttext_model.vector_size)
    )

    return np.concatenate([google_embedding, fast_embedding])

def create_feature_matrix(reviews):

    features = []

    for review in reviews:
        features.append(
            review_embedding(review)
        )

    return np.array(features)

# uncomment for single embedding
# def missing_words(review): 
#     return ", ".join(
#         [
#             word
#             for word in tokenize(review)
#             if word not in embedding_model
#         ]
#     )

def missing_words(review):

    words, _ = tokenize(review)

    missing = []

    for word in words:
        if (
            word not in google_model
            and
            word not in fasttext_model
        ):
            missing.append(word)

    return ", ".join(missing)

def save_error_analysis(test_data, predictions):

    output = test_data.copy()
    output["predicted"] = predictions

    # Add missing embedding words for analysis
    wrong = output[
        output["sentiment"] != output["predicted"]
    ].copy()

    # False Positives (actual 0, predicted 1)
    false_positives = wrong[
        (wrong["sentiment"] == 0) &
        (wrong["predicted"] == 1)
    ].copy()

    # False Negatives (actual 1, predicted 0)
    false_negatives = wrong[
        (wrong["sentiment"] == 1) &
        (wrong["predicted"] == 0)
    ].copy()

    # Add missing embedding words
    wrong["missing_words"] = wrong["review"].apply(
        missing_words
    )

    false_positives["missing_words"] = false_positives[
        "review"
    ].apply(
        missing_words
    )

    false_negatives["missing_words"] = false_negatives[
        "review"
    ].apply(
        missing_words
    )

    # Lists of review texts
    fp_reviews = false_positives["review"].tolist()
    fn_reviews = false_negatives["review"].tolist()

    print(f"\nFalse Positives: {len(fp_reviews)}")
    print(f"False Negatives: {len(fn_reviews)}")

    Path("results").mkdir(exist_ok=True)

    output.to_csv(
        "results/rotten_tomatoes_predictions.csv",
        index=False
    )

    wrong.to_csv(
        "results/rotten_tomatoes_wrong_predictions.csv",
        index=False
    )

    false_positives.to_csv(
        "results/rotten_tomatoes_false_positives.csv",
        index=False
    )

    false_negatives.to_csv(
        "results/rotten_tomatoes_false_negatives.csv",
        index=False
    )

    return fp_reviews, fn_reviews

def predict_from_terminal(model):

    print()
    print("Enter a movie review.")
    print("Type quit to exit.")

    while True:

        review = input("\nReview: ").strip()

        if review.lower() == "quit":
            break

        if review == "":
            print("Please enter a review.")
            continue

        embedding = review_embedding(
            normalize_review(review)
        ).reshape(1, -1)

        prediction = model.predict(
            embedding
        )[0]

        if prediction == 1:
            print("Predicted sentiment: Positive")
        else:
            print("Predicted sentiment: Negative")

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--imdb",
        default="IMDB Dataset.csv"
    )

    parser.add_argument(
        "--rotten",
        default="rotten_tomatoes_cleaned.csv"
    )

    parser.add_argument(
        "--train1",
        default="train_1.csv"
    )

    parser.add_argument(
        "--train2",
        default="train_2.csv"
    )

    parser.add_argument(
        "--train3",
        default="train_3.csv"
    )

    parser.add_argument(
        "--test1",
        default="test_1.csv"
    )

    parser.add_argument(
        "--test2",
        default="test_2.csv"
    )

    parser.add_argument(
        "--test3",
        default="test_3.csv"
    )

    arguments = parser.parse_args()

    metrics = EvaluationMetrics()

    total_start = time.perf_counter()

    # -------------------------
    # Load training datasets
    # -------------------------

    imdb_data = load_review_dataset(
        arguments.imdb,
        "IMDb Dataset"
    )

    rotten_data = load_review_dataset(
        arguments.rotten,
        "Rotten Tomatoes Dataset"
    )

    train1_data = load_review_dataset(
        arguments.train1,
        "Train 1 Dataset"
    )

    train2_data = load_review_dataset(
        arguments.train2,
        "Train 2 Dataset"
    )

    train3_data = load_review_dataset(
        arguments.train3,
        "Train 3 Dataset"
    )

    # Combine training datasets

    train_reviews = pd.concat(
        [
            imdb_data["review"],
            rotten_data["review"],
            train1_data["review"],
            train2_data["review"],
            train3_data["review"]
        ],
        ignore_index=True
    )

    train_labels = pd.concat(
        [
            imdb_data["sentiment"],
            rotten_data["sentiment"],
            train1_data["sentiment"],
            train2_data["sentiment"],
            train3_data["sentiment"]
        ],
        ignore_index=True
    )

    print("Creating training embeddings...")

    X_train = create_feature_matrix(
        train_reviews
    )

    print("Training Logistic Regression...")

    model = create_model()

    model.fit(
        X_train,
        train_labels
    )

    # -------------------------
    # Load test datasets
    # -------------------------

    test1_data = load_review_dataset(
        arguments.test1,
        "Test 1 Dataset"
    )

    test2_data = load_review_dataset(
        arguments.test2,
        "Test 2 Dataset"
    )

    test3_data = load_review_dataset(
        arguments.test3,
        "Test 3 Dataset"
    )

    # Combine test datasets

    test_data = pd.concat(
        [
            test1_data,
            test2_data,
            test3_data
        ],
        ignore_index=True
    )

    print("Creating test embeddings...")

    X_test = create_feature_matrix(
        test_data["review"]
    )

    predictions = model.predict(
        X_test
    )

    metrics.print_report(
        "Combined Test Results",
        test_data["sentiment"].tolist(),
        predictions.tolist()
    )

    fp_reviews, fn_reviews = save_error_analysis(
        test_data,
        predictions
    )

    print()
    print("False Positives:", len(fp_reviews))
    print("False Negatives:", len(fn_reviews))

    print()
    print(
        "Total program time:",
        round(time.perf_counter() - total_start, 2),
        "seconds"
    )

    predict_from_terminal(model)

if __name__ == "__main__":
    main()