# JRBA AI/ML Developer Assessment – Final Project Report

## 1. Project Overview

This project demonstrates practical skills in data preprocessing, exploratory data analysis, machine learning model development, model evaluation, and text classification.

The assessment is divided into multiple tasks. Each task focuses on solving a real-world problem using Python and Machine Learning.

### Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Machine Learning
- Natural Language Processing (NLP)

---

## 2. Task 1 – Data Cleaning and Exploratory Data Analysis

### Objective
The objective of this task is to clean the customer dataset and perform Exploratory Data Analysis (EDA) to understand customer information and churn patterns.

### Data Preprocessing
- Loaded the customer dataset using Pandas.
- Cleaned and processed the customer data.
- Handled duplicate and missing values.
- Standardized the data for further analysis.

### Exploratory Data Analysis
- Analyzed customer churn information.
- Calculated the churn rate.
- Examined churn patterns across different customer groups.
- Identified missing values in the speed column.

### Key Results
- Original dataset: 621 rows.
- Cleaned dataset: 600 rows.
- Customers who churned: 158.
- Missing speed values: 31.

### Conclusion
Data cleaning and EDA helped identify important customer patterns and prepare reliable data for machine learning model development.

---

## 3. Task 2 – Customer Churn Prediction

### Objective
The objective of this task is to develop machine learning models to predict whether a customer will leave the service.

### Model Development
- Prepared the customer dataset for machine learning.
- Built a baseline model.
- Trained Logistic Regression and Decision Tree models.
- Used class balancing to handle imbalanced data.
- Evaluated model performance using accuracy, precision, recall, and F1-score.
- Performed cross-validation.

### Model Evaluation
- Compared multiple machine learning models.
- Evaluated the models using a confusion matrix.
- Checked class imbalance and model performance.
- Performed a data leakage experiment to understand its impact.

### Fairness Analysis
Compared churn prediction performance between Rural and Urban customer groups using recall and churn rates.

### Key Results
- Logistic Regression accuracy: 0.800.
- Logistic Regression F1-score: 0.500.
- Cross-validation balanced F1-score: 0.527 ± 0.055.

### Conclusion
Logistic Regression performed better than the other tested models based on overall accuracy. The evaluation also showed why class imbalance, data leakage, and fairness analysis are important in machine learning.

---

## 4. Task 3 – Customer Support Ticket Classification

### Objective
The objective of this task is to automatically classify customer support tickets into four categories using Natural Language Processing (NLP) and Machine Learning.

### Categories
- Billing
- Installation
- No Connection
- Slow Speed

### Text Preprocessing
- Converted text into lowercase.
- Removed special characters.
- Removed extra spaces.
- Used TF-IDF to convert text into numerical features.
- Used unigram and bigram features.

### Model Development
- Used TF-IDF Vectorizer.
- Implemented Multinomial Naive Bayes.
- Trained the model using 75% of the dataset.
- Tested the model using 25% of the dataset.

### Model Evaluation
- Accuracy: 0.967.
- Macro F1-score: 0.963.
- Test tickets: 60.
- Correct predictions: 58.
- Misclassified predictions: 2.

### Human Support Routing
Implemented a confidence threshold of 0.5. If the model confidence is below 50%, the ticket is assigned to `needs_human` for manual review.

### Error Analysis
Two installation tickets were incorrectly classified because their text contained words associated with billing and connection problems. This shows that keyword-based text patterns can sometimes confuse the model.

### Conclusion
The model successfully classified most customer support tickets. Human support routing helps handle unclear messages and improves reliability.