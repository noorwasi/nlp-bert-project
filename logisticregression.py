import argparse
import html
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


class EvaluationMetrics:
    # Counts true positives, true negatives, false positives and false negatives.
    def confusion_matrix(self, y_true, y_pred):
        tp = 0
        tn = 0
        fp = 0
        fn = 0

        for true_label, predicted_label in zip(y_true, y_pred):
            if true_label == "positive" and predicted_label == "positive":
                tp += 1
            elif true_label == "negative" and predicted_label == "negative":
                tn += 1
            elif true_label == "negative" and predicted_label == "positive":
                fp += 1
            elif true_label == "positive" and predicted_label == "negative":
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

    # Prints and returns the evaluation results for one dataset.
    def print_report(self, title, y_true, y_pred):
        tp, tn, fp, fn = self.confusion_matrix(y_true, y_pred)

        accuracy_value = self.accuracy(y_true, y_pred)
        precision_value = self.precision(y_true, y_pred)
        recall_value = self.recall(y_true, y_pred)
        f1_value = self.f1_score(y_true, y_pred)

        print()
        print(title)
        print("TP:", tp)
        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("Accuracy:", round(accuracy_value, 4))
        print("Precision:", round(precision_value, 4))
        print("Recall:", round(recall_value, 4))
        print("F1 Score:", round(f1_value, 4))

        return {
            "dataset": title,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": accuracy_value,
            "precision": precision_value,
            "recall": recall_value,
            "f1_score": f1_value
        }


# Removes HTML tags and normalizes spaces.
def normalize_review(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Loads a CSV file and checks that it has review and sentiment columns.
def load_review_dataset(filename, dataset_name):
    dataframe = pd.read_csv(filename)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            dataset_name
            + " must contain columns named review and sentiment."
        )

    dataframe = dataframe[["review", "sentiment"]].dropna().copy()

    dataframe["review"] = dataframe["review"].apply(
        normalize_review
    )

    dataframe["sentiment"] = (
        dataframe["sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    allowed_labels = {"positive", "negative"}
    actual_labels = set(dataframe["sentiment"].unique())

    if not actual_labels.issubset(allowed_labels):
        raise ValueError(
            dataset_name
            + " contains labels other than positive and negative."
        )

    return dataframe


# Combines several CSV files into one dataset.
def combine_datasets(file_names, dataset_type):
    dataframes = []

    for file_name in file_names:
        dataframes.append(
            load_review_dataset(
                file_name,
                dataset_type + " file: " + file_name
            )
        )

    combined_data = pd.concat(
        dataframes,
        ignore_index=True
    )

    combined_data = combined_data.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    return combined_data


# Creates TF-IDF unigram/bigram features and Logistic Regression.
def create_model():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=150000,
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    C=4.0,
                    max_iter=1000,
                    random_state=42
                )
            )
        ]
    )


# Saves predictions, wrong predictions, false positives and false negatives.
def save_error_analysis(test_data, predictions):
    Path("results").mkdir(exist_ok=True)

    output = test_data.copy()
    output["predicted"] = predictions

    wrong = output[
        output["sentiment"] != output["predicted"]
    ].copy()

    false_positives = wrong[
        (wrong["sentiment"] == "negative")
        & (wrong["predicted"] == "positive")
    ].copy()

    false_negatives = wrong[
        (wrong["sentiment"] == "positive")
        & (wrong["predicted"] == "negative")
    ].copy()

    wrong["manual_category"] = ""
    wrong["manual_explanation"] = ""

    false_positives["manual_category"] = ""
    false_positives["manual_explanation"] = ""

    false_negatives["manual_category"] = ""
    false_negatives["manual_explanation"] = ""

    output.to_csv(
        "results/test_predictions.csv",
        index=False
    )

    wrong.to_csv(
        "results/test_wrong_predictions.csv",
        index=False
    )

    false_positives.to_csv(
        "results/test_false_positives_all.csv",
        index=False
    )

    false_negatives.to_csv(
        "results/test_false_negatives_all.csv",
        index=False
    )

    false_positives.head(5).to_csv(
        "results/test_false_positives_sample.csv",
        index=False
    )

    false_negatives.head(5).to_csv(
        "results/test_false_negatives_sample.csv",
        index=False
    )

    print()
    print("Wrong predictions:", len(wrong))
    print("False positives:", len(false_positives))
    print("False negatives:", len(false_negatives))


# Saves final test metrics into a CSV file.
def save_metrics(metrics_row):
    Path("results").mkdir(exist_ok=True)

    pd.DataFrame([metrics_row]).to_csv(
        "results/test_metrics.csv",
        index=False
    )


# Accepts a review in the terminal and predicts positive or negative.
def predict_from_terminal(model):
    print()
    print("Enter a movie review. Type quit to stop.")

    while True:
        review = input("\nReview: ").strip()

        if review.lower() == "quit":
            break

        if not review:
            print("Please enter a review.")
            continue

        prediction = model.predict(
            [normalize_review(review)]
        )[0]

        print("Predicted sentiment:", prediction)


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

    training_files = [
        arguments.imdb,
        arguments.rotten,
        arguments.train1,
        arguments.train2,
        arguments.train3
    ]

    test_files = [
        arguments.test1,
        arguments.test2,
        arguments.test3
    ]

    training_data = combine_datasets(
        training_files,
        "Training"
    )

    test_data = combine_datasets(
        test_files,
        "Test"
    )

    (
        train_reviews,
        validation_reviews,
        train_labels,
        validation_labels
    ) = train_test_split(
        training_data["review"],
        training_data["sentiment"],
        test_size=0.20,
        random_state=42,
        stratify=training_data["sentiment"]
    )

    development_model = create_model()

    print("Training model...")
    development_model.fit(
        train_reviews,
        train_labels
    )

    validation_predictions = development_model.predict(
        validation_reviews
    ).tolist()

    metrics.print_report(
        "Training-data validation results",
        validation_labels.tolist(),
        validation_predictions
    )

    final_model = create_model()

    print()
    print("Training model on all training datasets...")
    final_model.fit(
        training_data["review"],
        training_data["sentiment"]
    )

    print()
    print("Testing model on all test datasets...")

    test_predictions = final_model.predict(
        test_data["review"]
    ).tolist()

    test_metrics = metrics.print_report(
        "Combined test results",
        test_data["sentiment"].tolist(),
        test_predictions
    )

    save_metrics(test_metrics)

    save_error_analysis(
        test_data,
        test_predictions
    )

    print()
    print(
        "Total program time:",
        round(time.perf_counter() - total_start, 2),
        "seconds"
    )

    predict_from_terminal(final_model)


if __name__ == "__main__":
    main()
