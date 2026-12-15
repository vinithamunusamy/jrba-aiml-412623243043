# JRBA AI/ML Developer Assessment – Final Project Report

## 1. Project Summary

This project demonstrates practical skills in data preprocessing, exploratory data analysis, machine learning, model evaluation, and Natural Language Processing (NLP). It includes customer churn analysis, churn prediction, support ticket classification, and debugging machine learning utility functions.

**Technologies Used:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, TF-IDF, Multinomial Naive Bayes, Git, GitHub, and Pytest.

## 2. Data Cleaning and EDA

**Objective:** Clean customer data and identify patterns related to customer churn.

- Loaded the dataset using Pandas.
- Removed duplicate customer IDs and invalid records.
- Cleaned spaces, plan names, area types, and monthly fees.
- Converted churn labels into binary values (Yes = 1, No = 0).
- Converted numerical columns into appropriate data types.
- Analyzed churn rates across payment modes and support calls.

**Key Results:**
- Original rows: 621
- Cleaned rows: 600
- Churned customers: 158
- Missing average speed values: 31

The cleaning process prepared reliable data for further machine learning analysis.

**EDA Chart:** ![EDA Chart](images/eda.png)

## 3. Churn Model and Fairness

**Objective:** Predict whether a customer will leave the service.

Developed and evaluated multiple models, including:
- Baseline model
- Logistic Regression
- Balanced Logistic Regression
- Decision Tree

Used accuracy, precision, recall, F1-score, confusion matrix, and cross-validation for evaluation.

**Key Results:**
- Logistic Regression accuracy: 0.800
- Logistic Regression F1-score: 0.500
- Cross-validation balanced F1-score: 0.527 ± 0.055

Performed fairness analysis by comparing Rural and Urban customer groups. Also conducted a data leakage experiment to understand how fitting a scaler on the complete dataset can produce misleading results.

The analysis highlighted the importance of class balancing, correct data splitting, and fairness evaluation.

## 4. Ticket Classifier

**Objective:** Automatically classify customer support tickets into four categories.

Categories:
- Billing
- Installation
- No Connection
- Slow Speed

Used text cleaning, TF-IDF vectorization with unigram and bigram features, and Multinomial Naive Bayes.

The dataset was split into 75% training and 25% testing data.

**Evaluation Results:**
- Accuracy: 0.967
- Macro F1-score: 0.963
- Test tickets: 60
- Correct predictions: 58
- Misclassified predictions: 2

Implemented a confidence threshold of 0.5. Tickets below this confidence are routed to `needs_human` for manual review.

Error analysis identified confusion between installation, billing, and connection-related words.

## 5. Bug Fix Summary

Identified and fixed six bugs in `ml_utils.py`. Wrote tests to identify the issues and verified each correction.

| # | Function | Bug and Fix |
|---|---|---|
| 1 | encode_labels | Normalized case and spaces using `strip()` and `lower()`. |
| 2 | split_and_scale | Split data before fitting the scaler to prevent data leakage. |
| 3 | apply_threshold | Used `>=` so threshold equality predicts churn. |
| 4 | confusion_counts | Corrected false-positive and false-negative calculations. |
| 5 | precision_recall | Added zero-denominator handling, returning 0.0. |
| 6 | f1 | Replaced arithmetic mean with the harmonic mean formula. |

The hardest bug was in split_and_scale. I identified data leakage because the scaler was fitted before splitting the dataset. I fixed it by splitting the data first and fitting the scaler only on training data. This ensures the test data does not influence model training.

Created `BUGS.md` to document all six bugs, their causes, fixes, and testing methods.

**Testing Results:** 15 tests passed using Pytest. GitHub Actions automatically executed the tests, and the latest workflow completed successfully.

**Evidence:** ![GitHub Actions Success](images/GitHub_Actions_Success.png)

## 6. Next Improvements

- Improve churn prediction using advanced machine learning algorithms.
- Collect more customer data to improve model generalization.
- Improve ticket classification using larger datasets and advanced NLP techniques.
- Add a user-friendly interface for predictions.
- Monitor model performance and handle changing data patterns.

## 7. AI Use Declaration

I used ChatGPT as an AI assistance tool for understanding concepts, debugging code, writing test cases, and improving documentation. I reviewed the suggested solutions, executed the code, checked the outputs, and verified the implementations using Pytest. I take responsibility for the submitted work and its results.