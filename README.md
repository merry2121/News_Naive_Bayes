# News Topic Classification using Multinomial Naive Bayes

## 1. Project Overview

This project implements a **Multinomial Naive Bayes classifier from scratch using Python and NumPy**. The goal is to classify AG News articles into four topics: **World, Sports, Business, and Sci/Tech**.

The model learns from the training data by calculating class probabilities and word probabilities. For a new article, it calculates a score for each topic and predicts the topic with the highest score.

No ready-made Naive Bayes classifier from libraries such as scikit-learn is used.

---

## 2. How Naive Bayes Works in This Project

## 2.1 Probability and Prior

**Probability** describes how likely something is to happen.

In this project, the probability of a class is calculated from the training data. This is called the **prior probability** because it is calculated before looking at the words in a new article.

P(C)=\frac{\text{number of documents in class }C}
{\text{total number of training documents}}
P(C)= number of documents in class C / total number of training documents​

For example, if 30,000 of 120,000 training articles are Sports:

P(Sports)= 30000/120000 =0.25

---

## 2.2 Conditional Probability

Conditional probability means the probability of something **given that we already know something else**.

P(A∣B) = P(A∩B) / P(B)
	​
In this project:

P(word|class)

means:

> How likely is this word to appear when the article belongs to this class?

For example:

P(football|Sports)

is the probability of seeing **football** in a Sports article.

---

## 2.3 Joint Probability

Joint probability describes the probability of multiple events occurring together.

For example:

P(football,team|Sports)

means the probability of seeing both **football** and **team** in a Sports article.

Without the independence assumption:

P(football,team|Sports)
=
P(football|Sports)
P(team|football,Sports)

The second term considers the fact that the probability of `team` may depend on already seeing `football`.

---

## 2.4 Bayes' Theorem

Bayes' theorem allows us to update the probability of a class after observing the words in an article.

P(C|W)= ( P(W|C)P(C) )/P(W)

where:

* (P(C|W)) = **Posterior**: probability of the class after seeing the words
* (P(W|C)) = **Likelihood**: how likely the words are in that class
* (P(C)) = **Prior**: how common the class is before seeing the words
* (P(W)) = **Evidence**: how common the words are overall

For an article such as:

> `football team championship`

the model compares:

P(Sports|football,team,championship)

with the corresponding probabilities for World, Business, and Sci/Tech.

The class with the highest score is selected.

---

## 2.5 Naive Bayes and Conditional Independence

Naive Bayes makes a simplifying assumption:

> **The words are conditionally independent once the class is known.**

Naive Bayes makes a simplifying assumption:

Once we know the class, we treat the words as independent of each other.

For example, for the words football and team in a Sports article:

Without the independence assumption:

 P(football, team | Sports) 

With the Naive Bayes assumption:

 P(football, team|Sports) ≈ P(football|Sports) * P(team|Sports) 

For an article containing many words:

 P(w_1,w_2,...,w_n|C) ≈ P(w_1| C) * P(w_2|C) * ... * P(w_n|C) 

Therefore, for each class C, the model calculates:

 Score(C) = P(C) * P(w_1|C) * P(w_2|C) * ... * P(w_n|C) 

The model calculates this score for World, Sports, Business, and Sci/Tech and chooses the class with the highest score.

The assumption is called naive because words in real language are not always independent. However, this assumption makes the calculation much simpler and works well for text classification.

## 2.6 Why Multinomial Naive Bayes?

The model is **multinomial** because it works with **word frequencies/counts**.

For example:

| Word     | Count |
| -------- | ----: |
| team     |     2 |
| football |     1 |
| goal     |     1 |

The model learns how frequently words occur in each news category and uses these counts to calculate word probabilities.

---

## 2.7 Likelihood and Laplace Smoothing

The likelihood of a word \(w\) in class \(C\) is based on how often that word occurs in that class.

A zero count creates a problem:

count(w,C)=0

would give:

P(w|C)=0

Since Naive Bayes multiplies word probabilities, one zero would make the whole class score zero.

To prevent this, **Laplace smoothing** adds 1 to the word count:

P(w∣C)= ( count(w,C)+1 ) / ( total word count in C + V )​

where V is the vocabulary size.

The project uses **10,000 word features**, so the vocabulary size used in the smoothing calculation is:

V=10,000

Smoothing ensures that an unseen word receives a small probability instead of zero.

---

## 2.8 Log Probabilities

A document can contain many words, so multiplying many small probabilities can produce extremely small numbers.

Instead of multiplying:
P(C) ∏ Pi(w_i|C)

we use logarithms:
Score(C)=logP(C)+ ∑ log(P(w_i|C)), i= 1 upto n

This works because:
log(ab)=log(a)+log(b)

Therefore, multiplication becomes addition and the calculation is more numerically stable.

The class with the highest score becomes the prediction:

Prediction=class with the highest score

---

## 3. How the Classifier Is Implemented

The classifier is implemented **from scratch using NumPy**. The implementation manually handles the main steps of Naive Bayes instead of using a ready-made classifier.

### Training

The model:

1. Counts the documents belonging to each class.
2. Calculates the **prior probability** of each class.
3. Counts word occurrences for each class.
4. Uses the word counts to calculate **likelihoods**.
5. Applies **Laplace smoothing**.
6. Converts probabilities to **log probabilities**.

### Prediction

For each unseen test article, the model:

1. Uses its word features.
2. Calculates a score for each of the four classes.
3. Adds the log prior and the log likelihoods.
4. Compares the four class scores.
5. Selects the class with the highest score.

The complete prediction process is:

Article --> Word features --> Probabilities --> Class Scores --> Highest Score --> Predicted Topic

The code is organized into clear stages for **data processing, training, probability calculation, prediction, and evaluation**, with NumPy used for numerical operations.
