 News Topic Classification using Multinomial Naive Bayes

1. Project Overview

This project implements a "Multinomial Naive Bayes classifier from scratch using Python and NumPy" to classify news articles into four topics:

- Class 1: World
- Class 2: Sports
- Class 3: Business
- Class 4: Sci/Tech

The model learns which words are common in each topic and uses their probabilities to predict the topic of a new article. The classifier is implemented manually without using a ready-made Naive Bayes classifier such as `MultinomialNB` from scikit-learn.

2. Dataset

The project uses the "AG News dataset" containing news article titles and descriptions.

- Training articles: 120,000
- Test articles: 7,600
- Training articles per class: 30,000
- Classes: 4
- Vocabulary: 10,000 most frequent words

| Class | Topic |
|---|---|
| 1 | World |
| 2 | Sports |
| 3 | Business |
| 4 | Sci/Tech |

The training data is balanced because each class contains 30,000 articles.

```text
data/
├── train.csv
└── test.csv
3. Text Preprocessing and Features

Before training, the text is:
- Converted to lowercase.
- Split into alphabetic words.
- Short words and common stop words are removed.
- The 10,000 most frequent words are selected as the vocabulary.
- Each article is represented by a word-count vector.

This allows the model to use how often words appear when making predictions.

4. How the Model Works

The Multinomial Naive Bayes model calculates:
- Prior probability: how common each topic is.
- Word probability: how likely a word is to appear in a topic.
- Laplace smoothing: prevents unseen words from having zero probability.
- Log probabilities: make calculations more stable.

For each article, the model calculates a score for all four classes and selects the class with the highest score.

5. Implementation

The classifier was implemented from scratch using Python and NumPy without using scikit-learn's Naive Bayes implementation.

The project includes:
- Text preprocessing and tokenization.
- Vocabulary creation.
- Word-count feature extraction.
- Naive Bayes training and prediction.
- Accuracy, precision, recall, F1-score, and confusion matrix evaluation.
- A probability demonstration showing how one article is classified.

6. Results

The model was tested on 7,600 articles using 10,000 word features.

Accuracy: 89.18%

| Class | Topic | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| 1 | World | 89.94% | 88.95% | 89.44% |
| 2 | Sports | 94.20% | 97.47% | 95.81% |
| 3 | Business | 86.84% | 83.00% | 84.88% |
| 4 | Sci/Tech | 85.56% | 87.32% | 86.43% |

The model performed best on "Sports", with an F1-score of "95.81%".

The confusion matrix is available in:

`results/confusion_matrix.png`

Detailed metrics are available in:

`results/metrics.txt`

7. How to Run

Install the required packages:

```bash
pip install -r requirements.txt
=======
News Topic Classification using Multinomial Naive Bayes

1. Project Overview
This project implements a "Multinomial Naive Bayes classifier from scratch using Python and NumPy" to classify news articles into four topics:

Class 1: World
Class 2: Sports
Class 3: Business
Class 4: Sci/Tech
The model learns which words are common in each topic and uses their probabilities to predict the topic of a new article. The classifier is implemented manually without using a ready-made Naive Bayes classifier such as MultinomialNB from scikit-learn.

2. Dataset
The project uses the "AG News dataset" containing news article titles and descriptions.

Training articles: 120,000
Test articles: 7,600
Training articles per class: 30,000
Classes: 4
Vocabulary: 10,000 most frequent words
Class	Topic
1	World
2	Sports
3	Business
4	Sci/Tech
The training data is balanced because each class contains 30,000 articles.

data/
├── train.csv
└── test.csv
3. Text Preprocessing and Features

Before training, the text is:
- Converted to lowercase.
- Split into alphabetic words.
- Short words and common stop words are removed.
- The 10,000 most frequent words are selected as the vocabulary.
- Each article is represented by a word-count vector.

This allows the model to use how often words appear when making predictions.

4. How the Model Works

The Multinomial Naive Bayes model calculates:
- Prior probability: how common each topic is.
- Word probability: how likely a word is to appear in a topic.
- Laplace smoothing: prevents unseen words from having zero probability.
- Log probabilities: make calculations more stable.

For each article, the model calculates a score for all four classes and selects the class with the highest score.

5. Implementation

The classifier was implemented from scratch using Python and NumPy without using scikit-learn's Naive Bayes implementation.

The project includes:
- Text preprocessing and tokenization.
- Vocabulary creation.
- Word-count feature extraction.
- Naive Bayes training and prediction.
- Accuracy, precision, recall, F1-score, and confusion matrix evaluation.
- A probability demonstration showing how one article is classified.

6. Results

The model was tested on 7,600 articles using 10,000 word features.

Accuracy: 89.18%

| Class | Topic | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| 1 | World | 89.94% | 88.95% | 89.44% |
| 2 | Sports | 94.20% | 97.47% | 95.81% |
| 3 | Business | 86.84% | 83.00% | 84.88% |
| 4 | Sci/Tech | 85.56% | 87.32% | 86.43% |

The model performed best on "Sports", with an F1-score of "95.81%".

The confusion matrix is available in:

`results/confusion_matrix.png`

Detailed metrics are available in:

`results/metrics.txt`

7. How to Run

Install the required packages:

```bash
pip install -r requirements.txt
