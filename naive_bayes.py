import numpy as np


class MultinomialNaiveBayes:

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = None
        self.class_log_prior = None
        self.feature_log_prob = None

    def fit(self, X, y):

        self.classes = np.unique(y)

        n_classes = len(self.classes)
        n_features = X.shape[1]

        feature_counts = np.zeros(
            (n_classes, n_features),
            dtype=np.float64
        )

        class_counts = np.zeros(
            n_classes,
            dtype=np.float64
        )

        for i, class_label in enumerate(self.classes):

            X_class = X[y == class_label]

            class_counts[i] = X_class.shape[0]

            feature_counts[i] = np.sum(
                X_class,
                axis=0
            )

        # Calculate prior probabilities
        class_prior = class_counts / len(y)

        self.class_log_prior = np.log(class_prior)

        # Laplace smoothing
        smoothed_counts = feature_counts + self.alpha

        total_words = np.sum(
            smoothed_counts,
            axis=1,
            keepdims=True
        )

        # Calculate conditional probabilities
        feature_prob = smoothed_counts / total_words

        self.feature_log_prob = np.log(feature_prob)

        return self

    def predict(self, X):

        # Calculate log probability scores
        log_scores = (
            X @ self.feature_log_prob.T
            + self.class_log_prior
        )

        # Select class with highest score
        predictions = self.classes[
            np.argmax(log_scores, axis=1)
        ]

        return predictions

    def explain_prediction(self, X, vocabulary, article_words):
        """
        Demonstrate the probability calculations
        for one article.
        """

        # Calculate log scores
        log_scores = (
            X @ self.feature_log_prob.T
            + self.class_log_prior
        )

        # Convert log scores into normalized posterior probabilities
        shifted_scores = log_scores - np.max(
            log_scores,
            axis=1,
            keepdims=True
        )

        exp_scores = np.exp(shifted_scores)

        posterior_probabilities = (
            exp_scores /
            np.sum(
                exp_scores,
                axis=1,
                keepdims=True
            )
        )

        prediction_index = np.argmax(log_scores[0])
        prediction = self.classes[prediction_index]

        print("\n===== Naive Bayes Probability Demonstration =====")

        # --------------------------------
        # PRIOR PROBABILITIES
        # --------------------------------

        print("\nPrior probabilities:")

        for i, class_label in enumerate(self.classes):

            prior = np.exp(self.class_log_prior[i])

            print(
                f"P(Class {class_label}) = {prior:.6f}"
            )

        # --------------------------------
        # CONDITIONAL PROBABILITIES
        # --------------------------------

        print("\nExample conditional probabilities:")

        vocabulary_index = {
            word: i
            for i, word in enumerate(vocabulary)
        }

        shown = 0

        for word in article_words:

            if word in vocabulary_index:

                word_index = vocabulary_index[word]

                print(
                    f"P({word} | Class {self.classes[0]}) = "
                    f"{np.exp(self.feature_log_prob[0, word_index]):.8f}"
                )

                shown += 1

                if shown == 5:
                    break

        # --------------------------------
        # LOG SCORES
        # --------------------------------

        print("\nLog probability scores:")

        for i, class_label in enumerate(self.classes):

            print(
                f"Class {class_label}: "
                f"{log_scores[0, i]:.6f}"
            )

        # --------------------------------
        # POSTERIOR PROBABILITIES
        # --------------------------------

        print("\nPosterior probabilities:")

        for i, class_label in enumerate(self.classes):

            probability = posterior_probabilities[0, i]

            print(
                f"P(Class {class_label} | article) = "
                f"{probability:.6f}"
            )

        print(
            "\nSum of posterior probabilities:",
            np.sum(posterior_probabilities[0])
        )

        # --------------------------------
        # FINAL PREDICTION
        # --------------------------------

        print("\nPredicted class:", prediction)

        return prediction