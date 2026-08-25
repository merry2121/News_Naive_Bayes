# News Topic Classification Using Multinomial Naive Bayes

## 1. Project Overview

This project implements a **Multinomial Naive Bayes classifier from scratch using Python and NumPy**.

The goal is to classify news articles into one of four different news topics based on the words contained in the article.

The classifier was implemented without using a ready-made Naive Bayes implementation from libraries such as scikit-learn.

---

## 2. Problem Definition

The task is:

> Given the title and description of a news article, predict which topic the article belongs to.

The dataset contains four classes:

- **Class 1:** World
- **Class 2:** Sports
- **Class 3:** Business
- **Class 4:** Sci/Tech

For each article, the title and description are combined and used as the input.

---

## 3. Why I Chose News Classification

News classification is a suitable problem for Naive Bayes because the input is text.

Text classification usually produces a large number of features because each word can be a feature. Naive Bayes is well suited for this type of high-dimensional data.

It is also:

- Simple
- Fast
- Easy to understand
- Effective for text classification
- Suitable as a baseline classifier

---

## 4. Dataset

The project uses the **AG News dataset**.

The dataset contains:

- 120,000 training articles
- 7,600 test articles
- 4 news categories

Each record contains:

- Label
- Title
- Description

The title and description are combined into one text input.

The dataset files are not included in this GitHub repository because they are excluded using `.gitignore`.

---

## 5. Text Preprocessing

Before training the classifier, the text is cleaned and converted into numerical features.

The preprocessing steps are:

1. Convert text to lowercase.
2. Extract alphabetic words using regular expressions.
3. Remove words shorter than three characters.
4. Remove common stop words.
5. Count the frequency of each word.
6. Select the 10,000 most frequent words as the vocabulary.

---

## 6. Feature Representation

The project uses a **Bag-of-Words** representation.

Each selected word becomes a feature.

For example, suppose the vocabulary is:

```text
["football", "market", "oil", "computer"]
=======
# News Topic Classification Using Multinomial Naive Bayes

## 1. Project Overview

This project implements a **Multinomial Naive Bayes classifier from scratch using Python and NumPy**.

The goal is to classify news articles into one of four different news topics based on the words contained in the article.

The classifier was implemented without using a ready-made Naive Bayes implementation from libraries such as scikit-learn.

---

## 2. Problem Definition

The task is:

> Given the title and description of a news article, predict which topic the article belongs to.

The dataset contains four classes:

- **Class 1:** World
- **Class 2:** Sports
- **Class 3:** Business
- **Class 4:** Sci/Tech

For each article, the title and description are combined and used as the input.

---

## 3. Why I Chose News Classification

News classification is a suitable problem for Naive Bayes because the input is text.

Text classification usually produces a large number of features because each word can be a feature. Naive Bayes is well suited for this type of high-dimensional data.

It is also:

- Simple
- Fast
- Easy to understand
- Effective for text classification
- Suitable as a baseline classifier

---

## 4. Dataset

The project uses the **AG News dataset**.

The dataset contains:

- 120,000 training articles
- 7,600 test articles
- 4 news categories

Each record contains:

- Label
- Title
- Description

The title and description are combined into one text input.

The dataset files are not included in this GitHub repository because they are excluded using `.gitignore`.

---

## 5. Text Preprocessing

Before training the classifier, the text is cleaned and converted into numerical features.

The preprocessing steps are:

1. Convert text to lowercase.
2. Extract alphabetic words using regular expressions.
3. Remove words shorter than three characters.
4. Remove common stop words.
5. Count the frequency of each word.
6. Select the 10,000 most frequent words as the vocabulary.

---

## 6. Feature Representation

The project uses a **Bag-of-Words** representation.

Each selected word becomes a feature.

For example, suppose the vocabulary is:

```text
["football", "market", "oil", "computer"]
