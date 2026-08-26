import csv
import re
import os
import numpy as np
import matplotlib.pyplot as plt

from naive_bayes import MultinomialNaiveBayes


# ==========================================
# TEXT PREPROCESSING
# ==========================================

STOP_WORDS = {
    "the", "a", "an", "and", "or", "but",
    "is", "are", "was", "were",
    "of", "to", "in", "on", "for",
    "with", "at", "by", "from",
    "this", "that", "it", "as",
    "be", "been", "has", "have",
    "will", "would", "can", "could"
}


def tokenize(text):
    """
    Convert text into lowercase alphabetic words.
    """

    text = text.lower()

    words = re.findall(r"[a-z]+", text)

    # Remove very short words
    words = [
        word for word in words
        if len(word) >= 3
    ]

    return words


def clean_tokens(text):
    """
    Tokenize text and remove common stop words.
    """

    words = tokenize(text)

    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    return words


# ==========================================
# DATA LOADING
# ==========================================

def load_data(filename):
    """
    Load labels, titles, and descriptions from a CSV file.
    """

    labels = []
    texts = []

    with open(filename, "r", encoding="utf-8") as file:

        reader = csv.reader(file)

        for row in reader:

            label = int(row[0])
            title = row[1]
            description = row[2]

            text = title + " " + description

            labels.append(label)
            texts.append(text)

    return np.array(labels), texts


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def build_vocabulary(texts, max_features=10000):
    """
    Build a vocabulary using the most frequent words.
    """

    word_counts = {}

    for text in texts:

        words = clean_tokens(text)

        for word in words:

            word_counts[word] = (
                word_counts.get(word, 0) + 1
            )

    sorted_words = sorted(
        word_counts,
        key=word_counts.get,
        reverse=True
    )

    vocabulary = sorted_words[:max_features]

    return vocabulary


def text_to_features(text, vocabulary):
    """
    Convert an article into a word-count feature vector.
    """

    words = clean_tokens(text)

    word_counts = {}

    for word in words:

        word_counts[word] = (
            word_counts.get(word, 0) + 1
        )

    features = np.zeros(
        len(vocabulary),
        dtype=np.int32
    )

    for i, word in enumerate(vocabulary):

        features[i] = word_counts.get(
            word,
            0
        )

    return features


# ==========================================
# EVALUATION
# ==========================================

def evaluate_model(y_true, y_pred):
    """
    Calculate and save accuracy, confusion matrix,
    precision, recall, and F1-score.
    """

    # Create results folder if it does not exist
    os.makedirs("results", exist_ok=True)

    # Accuracy
    correct = np.sum(y_pred == y_true)
    accuracy = correct / len(y_true)

    print("\nAccuracy:", accuracy)
    print("Accuracy (%):", accuracy * 100)

    # Confusion matrix
    classes = np.unique(y_true)

    confusion_matrix = np.zeros(
        (len(classes), len(classes)),
        dtype=int
    )

    for actual, predicted in zip(
        y_true,
        y_pred
    ):

        actual_index = np.where(
            classes == actual
        )[0][0]

        predicted_index = np.where(
            classes == predicted
        )[0][0]

        confusion_matrix[
            actual_index,
            predicted_index
        ] += 1

    print("\nConfusion Matrix:")
    print(confusion_matrix)

    # Save metrics to text file
    with open(
        "results/metrics.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "News Topic Classification using "
            "Multinomial Naive Bayes\n"
        )

        file.write(
            "=" * 60 + "\n\n"
        )

        file.write(
            f"Number of test articles: {len(y_true)}\n"
        )

        file.write(
            f"Vocabulary size: {len(vocabulary)}\n"
        )

        file.write(
            f"Accuracy: {accuracy:.6f}\n"
        )

        file.write(
            f"Accuracy (%): {accuracy * 100:.2f}%\n\n"
        )

        file.write("Confusion Matrix:\n")
        file.write(
            np.array2string(confusion_matrix)
        )
        file.write("\n\n")

        # Classification results
        for i, class_label in enumerate(classes):

            true_positive = confusion_matrix[
                i, i
            ]

            false_positive = (
                np.sum(confusion_matrix[:, i])
                - true_positive
            )

            false_negative = (
                np.sum(confusion_matrix[i, :])
                - true_positive
            )

            precision = (
                true_positive /
                (true_positive + false_positive)
                if true_positive + false_positive > 0
                else 0
            )

            recall = (
                true_positive /
                (true_positive + false_negative)
                if true_positive + false_negative > 0
                else 0
            )

            f1 = (
                2 * precision * recall /
                (precision + recall)
                if precision + recall > 0
                else 0
            )

            print(f"\nClass {class_label}:")
            print("Precision:", precision)
            print("Recall:", recall)
            print("F1-score:", f1)

            file.write(f"Class {class_label}:\n")
            file.write(
                f"Precision: {precision:.6f}\n"
            )
            file.write(
                f"Recall: {recall:.6f}\n"
            )
            file.write(
                f"F1-score: {f1:.6f}\n\n"
            )

    # Save confusion matrix as PNG
    plt.figure(figsize=(7, 6))

    plt.imshow(
        confusion_matrix,
        interpolation="nearest"
    )

    plt.title("Naive Bayes Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks(
        range(len(classes)),
        classes
    )

    plt.yticks(
        range(len(classes)),
        classes
    )

    # Add numbers to the matrix
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(
                j,
                i,
                confusion_matrix[i, j],
                ha="center",
                va="center"
            )

    plt.colorbar()
    plt.tight_layout()

    plt.savefig(
        "results/confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(
        "\nResults saved to the 'results' folder."
    )

# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    # ------------------------------
    # Load training data
    # ------------------------------

    labels, texts = load_data(
        "data/train.csv"
    )

    print(
        "Number of training articles:",
        len(texts)
    )

    print(
        "First 5 labels:",
        labels[:5]
    )

    # ------------------------------
    # Build vocabulary
    # ------------------------------

    vocabulary = build_vocabulary(
        texts,
        max_features=10000
    )

    print(
        "Vocabulary size:",
        len(vocabulary)
    )

    # ------------------------------
    # Create training features
    # ------------------------------

    X = np.zeros(
        (len(texts), len(vocabulary)),
        dtype=np.int32
    )

    for i, text in enumerate(texts):

        X[i] = text_to_features(
            text,
            vocabulary
        )

        if (i + 1) % 10000 == 0:

            print(
                f"Processed {i + 1} training articles"
            )

    y = labels

    print(
        "\nFeature matrix shape:",
        X.shape
    )

    print(
        "Target shape:",
        y.shape
    )

    print(
        "Classes:",
        np.unique(y)
    )

    # ------------------------------
    # Train model
    # ------------------------------

    print(
        "\nTraining Naive Bayes..."
    )

    model = MultinomialNaiveBayes(
        alpha=1.0
    )

    model.fit(X, y)

    print(
        "Training completed!"
    )

    print(
        "\nClasses:"
    )

    print(model.classes)

    # ------------------------------
    # Load test data
    # ------------------------------

    test_labels, test_texts = load_data(
        "data/test.csv"
    )

    print(
        "\nNumber of test articles:",
        len(test_texts)
    )

    # ------------------------------
    # Create test features
    # ------------------------------

    X_test = np.zeros(
        (len(test_texts), len(vocabulary)),
        dtype=np.int32
    )

    for i, text in enumerate(test_texts):

        X_test[i] = text_to_features(
            text,
            vocabulary
        )

        if (i + 1) % 10000 == 0:

            print(
                f"Processed {i + 1} test articles"
            )

    y_test = test_labels

    print(
        "\nTest feature matrix shape:",
        X_test.shape
    )

    # ------------------------------
    # Make predictions
    # ------------------------------

    test_predictions = model.predict(
        X_test
    )

    print(
        "\nFirst 20 predictions:"
    )

    print(
        test_predictions[:20]
    )

    print(
        "\nFirst 20 actual labels:"
    )

    print(
        y_test[:20]
    )

    # ------------------------------
    # Evaluate
    # ------------------------------

    evaluate_model(
        y_test,
        test_predictions
    )

# ==============================
# NAIVE BAYES DEMONSTRATION
# ==============================

example_text = test_texts[0]

example_words = clean_tokens(example_text)

example_features = text_to_features(
    example_text,
    vocabulary
)

model.explain_prediction(
    example_features.reshape(1, -1),
    vocabulary,
    example_words
)
