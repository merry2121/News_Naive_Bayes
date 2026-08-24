import numpy as np


class MultinomialNaiveBayes:
    """
    Multinomial Naive Bayes classifier implemented from scratch.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = None
        self.class_log_prior = None
        self.feature_log_prob = None

    def fit(self, X, y):
        """
        Train the Naive Bayes classifier.
        """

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

        # Count features for each class
        for i, class_label in enumerate(self.classes):

            X_class = X[y == class_label]

            class_counts[i] = X_class.shape[0]

            feature_counts[i] = np.sum(
                X_class,
                axis=0
            )

        # Calculate class prior probabilities
        class_prior = class_counts / len(y)

        # Use log probabilities for numerical stability
        self.class_log_prior = np.log(class_prior)

        # Laplace smoothing
        smoothed_counts = feature_counts + self.alpha

        total_words = np.sum(
            smoothed_counts,
            axis=1,
            keepdims=True
        )

        feature_prob = smoothed_counts / total_words

        # Store log likelihoods
        self.feature_log_prob = np.log(feature_prob)

        return self

    def predict(self, X):
        """
        Predict the class of each input article.
        """

        log_scores = (
            X @ self.feature_log_prob.T
            + self.class_log_prior
        )

        predictions = self.classes[
            np.argmax(log_scores, axis=1)
        ]

        return predictions