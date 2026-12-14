# 1. What the model does

This model predicts whether a telecom customer is likely to leave the service (churn). It uses customer information such as tenure, monthly fee, internet speed, outages, support calls, late payments, plan and payment mode. The goal is to help the company identify customers who may need retention support.

# 2. Data

The dataset contains 600 cleaned customer records after removing 21 invalid or duplicate records from the original 621 rows. The data was divided into 450 training records and 150 testing records. Numerical features were handled using median imputation and standard scaling. Categorical features such as plan and payment mode were converted using One-Hot Encoding. Customer ID, area and area type were excluded from model training to avoid location-based decisions. The final bill raised column was excluded because it can cause data leakage.

# 3. Results

The following table compares the performance of four models and one leakage experiment.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| Logistic Balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage | 0.993 | 1.000 | 0.975 | 0.987 |

The Logistic Balanced model detects 24 out of 40 customers who leave. Its recall is higher than the normal Logistic model. Since missing a customer costs ₹8,388 while a retention call costs ₹50, Logistic Balanced is a better choice for retention support.

The 5-fold cross-validation F1 score is 0.527 ± 0.055.

# 4. Fairness check

The model was evaluated separately for Rural and Urban customers. Rural customers had an actual churn rate of 26.5%, while Urban customers had an actual churn rate of 26.8%. However, the model recall was 0.500 for Rural customers and 0.682 for Urban customers.

This shows that the model identifies fewer leaving customers in rural areas. Even though area type was not used as a model feature, other customer details may indirectly affect predictions. MFN should investigate this difference, monitor model performance for both groups and ensure fair retention support.

# 5. Limitations and safe use

This model is trained using a limited customer dataset, so its predictions may not represent all real-world customers. The model may make incorrect predictions and should not be treated as completely accurate. The leakage experiment achieved very high accuracy because final_bill_raised contains information related to the customer's leaving process. This information may not be available before predicting churn, so it must not be used for real predictions.

The model should only support human decision-making. It must not automatically cancel services, reject customers or make decisions based only on predictions. MFN should monitor model performance regularly, check fairness between customer groups and allow employees to review retention decisions.