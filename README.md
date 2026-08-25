# News Topic Classification using Multinomial Naive Bayes

## 1. Project Overview

This project implements a **Multinomial Naive Bayes classifier from scratch using Python and NumPy**.

The goal is to classify news articles into one of four different news topics based on the words contained in each article.

The Naive Bayes algorithm was implemented manually rather than using a ready-made Naive Bayes classifier from machine learning libraries such as scikit-learn.

---

## 2. Dataset

The project uses the **AG News dataset**.

The dataset contains:

- 120,000 training articles
- 7,600 test articles
- 4 news categories

Each record contains:

- **Label** — the numerical category assigned to the article
- **Title** — the title of the news article
- **Description** — the main text/description of the article

### News Categories

| Label | Category |
|------:|----------|
| 1 | World |
| 2 | Sports |
| 3 | Business |
| 4 | Sci/Tech |

The dataset is divided into training and test sets.

The **training set** is used to learn the probabilities needed by Naive Bayes, while the **test set** is used only to evaluate how well the trained model performs on unseen articles.

---

## 3. Features

The project uses **10,000 word features**.

A feature represents one word selected from the vocabulary.

For example:

```text
oil
market
company
football
computer
technology
government
...